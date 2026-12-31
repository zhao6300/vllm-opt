# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host tables that independent engines on one node map from one file.

An engine holds the directory's lock while it builds its tables: tables whose
file exists are mapped, the others are filled into temporary files and renamed
to their keys once loaded. Engines that start meanwhile wait for the lock and
then map the renamed files instead of loading their own copies. A writer that
crashes releases the lock with its process, and the next writer removes its
temporary files.
"""

import ctypes
import fcntl
import glob
import hashlib
import json
import mmap
import os
import platform
import weakref
from typing import TYPE_CHECKING, Any, BinaryIO

import numpy as np
import torch

from vllm.config import get_current_vllm_config
from vllm.distributed.parallel_state import (
    GroupCoordinator,
    get_engram_dp_group,
    get_engram_dp_size,
)
from vllm.logger import init_logger
from vllm.utils.cpu_resource_utils import get_available_memory
from vllm.utils.host_memory import (
    host_error_text,
    register_host_range,
    unregister_host_range,
)

if TYPE_CHECKING:
    from vllm.config import ModelConfig

logger = init_logger(__name__)


def allow_any_numa_node(address: int, num_bytes: int) -> None:
    """Let a mapping's pages spill to any NUMA node despite --numa-bind.

    mbind(MPOL_LOCAL) overrides the task's membind for this range: pages still
    go to the faulting CPU's node first, then to any other node.
    """
    sys_mbind = {"aarch64": 235, "x86_64": 237}.get(platform.machine())
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    if sys_mbind is None or libc.syscall(
        ctypes.c_long(sys_mbind),
        ctypes.c_void_p(address),
        ctypes.c_ulong(num_bytes),
        ctypes.c_int(4),  # MPOL_LOCAL
        None,
        ctypes.c_ulong(0),
        ctypes.c_uint(0),
    ):
        logger.warning_once(
            "Engram mbind(MPOL_LOCAL) failed; /dev/shm tables follow the "
            "process memory policy: %s",
            os.strerror(ctypes.get_errno()),
        )


def checkpoint_fingerprint(model: str) -> list[tuple[str, int, int]]:
    """Name, size and mtime of each safetensors file of a local checkpoint.

    Empty for a Hub id, whose files are only identified by its revision.
    """
    if not os.path.isdir(model):
        return []
    return [
        (os.path.basename(path), (stat := os.stat(path)).st_size, stat.st_mtime_ns)
        for path in sorted(glob.glob(os.path.join(model, "*.safetensors")))
    ]


def host_table_key(prefix: str, model_config: "ModelConfig", **layout: Any) -> str:
    """Names one table of this checkpoint; `layout` tells its tables apart."""
    model = model_config.model_weights or model_config.model
    identity = {
        "model": model,
        "revision": model_config.revision,
        "files": checkpoint_fingerprint(model),
        **layout,
    }
    digest = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
    return f"{prefix}_{digest[:32]}"


def host_share_writer_group() -> GroupCoordinator | None:
    """This engine's ranks that map the same rows, whose rank 0 writes them.

    None without DP replicas. Raises unless the group holds every DP replica:
    two writers of one key would remove each other's files.
    """
    parallel = get_current_vllm_config().parallel_config
    if (
        get_engram_dp_size() != parallel.data_parallel_size
        or parallel.prefill_context_parallel_size > 1
    ):
        raise ValueError(
            "host_share_dir needs one writer per Engram TP shard: every DP "
            "replica on one node and no prefill context parallelism."
        )
    return get_engram_dp_group()


class HostShareLock:
    """An engine's hold on a host-share directory while its tables load.

    The engine's ranks enter and leave it together, and only rank 0 locks the
    directory. Per-rank locks would let two engines starting at once each
    hold some ranks' tables while their other ranks wait for each other in
    collectives.
    """

    _locks: dict[str, "HostShareLock"] = {}

    def __init__(self, directory: str, group: GroupCoordinator) -> None:
        self.directory = directory
        self.group = group
        self._file: BinaryIO | None = None
        self._num_layers = 0

    @classmethod
    def get(cls, directory: str, group: GroupCoordinator) -> "HostShareLock":
        lock = cls._locks.get(directory)
        if lock is None:
            lock = cls._locks[directory] = cls(directory, group)
        return lock

    def enter(self) -> None:
        """Hold the directory for one more layer; every rank calls it."""
        if self._num_layers == 0:
            if self.group.rank_in_group == 0:
                os.makedirs(self.directory, exist_ok=True)
                self._file = open(os.path.join(self.directory, ".lock"), "ab")  # noqa: SIM115
                # Blocks while another engine loads its tables.
                fcntl.flock(self._file, fcntl.LOCK_EX)
            torch.distributed.barrier(group=self.group.cpu_group)
        self._num_layers += 1

    def leave(self) -> None:
        """Release the directory once every layer published its tables."""
        self._num_layers -= 1
        if self._num_layers == 0:
            # Every rank's tables are published before another engine maps them.
            torch.distributed.barrier(group=self.group.cpu_group)
            if self._file is not None:
                self._file.close()
                self._file = None


def _unregister(mapping: mmap.mmap, pointer: int) -> None:
    # Holds the mapping until CUDA has released the registration.
    if (err := unregister_host_range(pointer)) != 0:
        logger.warning(
            "cudaHostUnregister of a shared n-gram table failed: %s",
            host_error_text(err),
        )


class SharedHostTable:
    """One registered host table, backed by a file of a host-share directory.

    Must be created while the engine holds the directory's `HostShareLock`.
    `published` tells whether another engine already filled it. Otherwise this
    engine fills `tensor` and calls `publish` once it is loaded. Other ranks of
    the engine holding the same rows `attach` to `file_path` instead.
    """

    def __init__(self, directory: str, key: str, num_bytes: int) -> None:
        self.path = os.path.join(directory, key)
        self._temp_path: str | None = None
        self.published = (
            os.path.isfile(self.path) and os.path.getsize(self.path) == num_bytes
        )
        try:
            if self.published:
                path, mode = self.path, "r+b"
            else:
                # Under the lock, no other writer of this key is alive.
                for stale in glob.glob(f"{glob.escape(self.path)}.*.tmp"):
                    os.unlink(stale)
                self._check_capacity(directory, num_bytes)
                path = self._temp_path = f"{self.path}.{os.getpid()}.tmp"
                mode = "w+b"
            self.file_path = path
            self.tensor = self._map(path, mode, num_bytes, truncate=not self.published)
        except BaseException:
            self._remove_temp()
            raise
        logger.info(
            "%s shared n-gram table %s (%.2f GiB)",
            "Mapped" if self.published else "Filling",
            self.path,
            num_bytes / 2**30,
        )

    @classmethod
    def attach(cls, path: str, num_bytes: int) -> torch.Tensor:
        """Map the `file_path` of a table another rank of this engine holds."""
        return cls._map(path, "r+b", num_bytes)

    @classmethod
    def _map(
        cls, path: str, mode: str, num_bytes: int, *, truncate: bool = False
    ) -> torch.Tensor:
        with open(path, mode) as file:
            if truncate:
                file.truncate(num_bytes)
            mapping = mmap.mmap(file.fileno(), num_bytes, flags=mmap.MAP_SHARED)
        return cls._register(mapping, num_bytes)

    @staticmethod
    def _check_capacity(directory: str, num_bytes: int) -> None:
        stat = os.statvfs(directory)
        free = stat.f_bavail * stat.f_frsize
        if num_bytes > free:
            raise OSError(
                f"{directory} has {free / 2**30:.1f} GiB free, "
                f"{num_bytes / 2**30:.1f} GiB needed"
            )
        # tmpfs pages beyond available host memory are faulted in by the OOM
        # killer.
        if num_bytes > (available := get_available_memory()):
            raise OSError(
                f"{num_bytes / 2**30:.1f} GiB exceeds the "
                f"{available / 2**30:.1f} GiB of available host memory"
            )

    @staticmethod
    def _register(mapping: mmap.mmap, num_bytes: int) -> torch.Tensor:
        owner = np.frombuffer(mapping, dtype=np.uint8)
        pointer = owner.ctypes.data
        # Registration faults the pages in: set their placement first.
        allow_any_numa_node(pointer, num_bytes)
        if (err := register_host_range(pointer, num_bytes)) != 0:
            raise RuntimeError(f"cudaHostRegister failed: {host_error_text(err)}")
        # Tensor views retain owner; its finalizer retains mapping until
        # unregister.
        finalizer = weakref.finalize(owner, _unregister, mapping, pointer)
        finalizer.atexit = False  # type: ignore[misc]
        tensor = torch.from_numpy(owner)
        # The UVA view would otherwise silently use a private pinned copy.
        if not tensor.is_pinned():
            raise RuntimeError("cudaHostRegister did not pin the shared n-gram table")
        return tensor

    def publish(self) -> None:
        """Name the filled table so other engines map it; no-op once published."""
        if self.published:
            return
        assert self._temp_path is not None
        # Engines still mapping a replaced file keep its inode.
        os.replace(self._temp_path, self.path)
        self._temp_path = None
        self.published = True

    def _remove_temp(self) -> None:
        if self._temp_path is not None:
            os.unlink(self._temp_path)
            self._temp_path = None
