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

import fcntl
import glob
import mmap
import os
import weakref
from typing import BinaryIO

import numpy as np
import torch

from vllm.distributed.parallel_state import GroupCoordinator
from vllm.logger import init_logger
from vllm.utils.cpu_resource_utils import get_available_memory
from vllm.utils.host_memory import (
    host_error_text,
    register_host_range,
    unregister_host_range,
)

logger = init_logger(__name__)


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
            "cudaHostUnregister of a shared PLE table failed: %s",
            host_error_text(err),
        )


class SharedHostTable:
    """One registered host table, backed by a file of a host-share directory.

    Must be created while the engine holds the directory's `HostShareLock`.
    `published` tells whether another engine already filled it. Otherwise this
    engine fills `tensor` and calls `publish` once it is loaded.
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
            with open(path, mode) as file:
                if not self.published:
                    file.truncate(num_bytes)
                mapping = mmap.mmap(file.fileno(), num_bytes, flags=mmap.MAP_SHARED)
            self.tensor = self._register(mapping, num_bytes)
        except BaseException:
            self._remove_temp()
            raise
        logger.info(
            "%s shared PLE table %s (%.2f GiB)",
            "Mapped" if self.published else "Filling",
            self.path,
            num_bytes / 2**30,
        )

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
        if (err := register_host_range(pointer, num_bytes)) != 0:
            raise RuntimeError(f"cudaHostRegister failed: {host_error_text(err)}")
        # Tensor views retain owner; its finalizer retains mapping until
        # unregister.
        finalizer = weakref.finalize(owner, _unregister, mapping, pointer)
        finalizer.atexit = False  # type: ignore[misc]
        tensor = torch.from_numpy(owner)
        # The UVA view would otherwise silently use a private pinned copy.
        if not tensor.is_pinned():
            raise RuntimeError("cudaHostRegister did not pin the shared PLE table")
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
