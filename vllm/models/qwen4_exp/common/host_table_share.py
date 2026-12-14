# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host tables that independent engines on one node map from one file.

The first engine to open a table fills a temporary file and renames it to the
table's key once loaded. It holds the key's lock until then, so engines that
start meanwhile wait and map the renamed file instead of loading their own
copy. A writer that crashes releases the lock with its process, and the next
writer removes its temporary file.
"""

import fcntl
import glob
import mmap
import os
import weakref
from typing import BinaryIO

import numpy as np
import torch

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


def _unregister(mapping: mmap.mmap, pointer: int) -> None:
    # Holds the mapping until CUDA has released the registration.
    if (err := unregister_host_range(pointer)) != 0:
        logger.warning(
            "cudaHostUnregister of a shared PLE table failed: %s",
            host_error_text(err),
        )


class SharedHostTable:
    """One registered host table, backed by a file of a host-share directory.

    `published` tells whether another engine already filled it. Otherwise this
    engine fills `tensor` and calls `publish` once it is loaded.
    """

    def __init__(self, directory: str, key: str, num_bytes: int) -> None:
        os.makedirs(directory, exist_ok=True)
        self.path = os.path.join(directory, key)
        self._lock: BinaryIO | None = open(f"{self.path}.lock", "ab")  # noqa: SIM115
        self._temp_path: str | None = None
        try:
            # Blocks while another engine fills the table.
            fcntl.flock(self._lock, fcntl.LOCK_EX)
            self.published = (
                os.path.isfile(self.path) and os.path.getsize(self.path) == num_bytes
            )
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
            if self.published:
                self._release()
            self.tensor = self._register(mapping, num_bytes)
        except BaseException:
            self._release()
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
        self._release()

    def _release(self) -> None:
        """Remove an unpublished file and release the lock."""
        if self._temp_path is not None:
            os.unlink(self._temp_path)
            self._temp_path = None
        if self._lock is not None:
            self._lock.close()
            self._lock = None
