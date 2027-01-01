# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashInfer PCIe IPC all-gather / reduce-scatter for SM12x TP groups.

Opt-in via `VLLM_FLASHINFER_DSV41_SM120_PCIE_IPC_SP=1`. Workspaces are
created lazily on the first eager call (they allocate shared IPC slabs and
tune collectively), keyed by `(dtype, hidden_size)` with a capacity of
`VLLM_FLASHINFER_DSV41_SM120_PCIE_IPC_SP_MAX_TOKENS` rows per rank.
Calls that do not fit, are not 16-byte packed, or arrive before the workspace
exists during graph capture return `None` so the caller falls back.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from vllm import envs
from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)

_SUPPORTED_WORLD_SIZES = (2, 4, 8)
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


class FlashInferPcieIpcCollectives:
    """Lazy wrapper around FlashInfer's PCIe IPC AG and RS workspaces."""

    def __init__(self, group: ProcessGroup, device: torch.device) -> None:
        self.disabled = True
        self.group = group
        self.device = torch.device(device)
        self.world_size = dist.get_world_size(group)
        self._workspaces: dict[tuple[torch.dtype, int], tuple[Any, Any]] = {}
        if not current_platform.is_cuda():
            return
        if self.world_size not in _SUPPORTED_WORLD_SIZES:
            return
        try:
            from flashinfer.comm import (
                PcieIpcAllGatherWorkspace,
                PcieIpcReduceScatterWorkspace,
            )
        except ImportError:
            return
        self._ag_cls = PcieIpcAllGatherWorkspace
        self._rs_cls = PcieIpcReduceScatterWorkspace
        self.disabled = False

    def _max_numel(self, hidden: int) -> int:
        max_tokens = max(1, envs.VLLM_FLASHINFER_DSV41_SM120_PCIE_IPC_SP_MAX_TOKENS)
        return max_tokens * hidden

    def _workspace(
        self, inp: torch.Tensor, *, shard_numel: int
    ) -> tuple[Any, Any] | None:
        if self.disabled or inp.dtype not in _SUPPORTED_DTYPES:
            return None
        if inp.dim() != 2 or not inp.is_contiguous() or inp.device != self.device:
            return None
        if inp.numel() * inp.element_size() % 16 != 0:
            return None
        hidden = int(inp.shape[1])
        max_numel = self._max_numel(hidden)
        if shard_numel > max_numel:
            return None
        key = (inp.dtype, hidden)
        pair = self._workspaces.get(key)
        if pair is None:
            if torch.cuda.is_current_stream_capturing():
                return None
            pack = 16 // inp.element_size()
            capacity = (max_numel + pack - 1) // pack * pack
            try:
                ag = self._ag_cls(group=self.group, max_numel=capacity, dtype=inp.dtype)
                rs = self._rs_cls(group=self.group, max_numel=capacity, dtype=inp.dtype)
                for workspace in (ag, rs):
                    try:
                        workspace.tune([hidden])
                    except Exception as err:  # noqa: BLE001 - seed still works
                        logger.warning_once(
                            "FlashInfer PCIe IPC %s tuning failed for hidden=%d: %s",
                            "all-gather" if workspace is ag else "reduce-scatter",
                            hidden,
                            err,
                        )
            except Exception as err:  # noqa: BLE001 - fall back to NCCL/b12x
                logger.warning_once(
                    "FlashInfer PCIe IPC collectives unavailable for hidden=%d: %s",
                    hidden,
                    err,
                )
                return None
            pair = (ag, rs)
            self._workspaces[key] = pair
            logger.info_once(
                "Initialized FlashInfer PCIe IPC all-gather/reduce-scatter for "
                "TP%d, hidden=%d, dtype=%s, max_tokens=%d.",
                self.world_size,
                hidden,
                inp.dtype,
                capacity // hidden,
            )
        return pair

    def all_gather(self, inp: torch.Tensor) -> torch.Tensor | None:
        pair = self._workspace(inp, shard_numel=inp.numel())
        if pair is None or not pair[0].supports(inp):
            return None
        return pair[0].all_gather(inp)

    def reduce_scatter(self, inp: torch.Tensor) -> torch.Tensor | None:
        if inp.dim() != 2 or inp.shape[0] % self.world_size != 0:
            return None
        pair = self._workspace(inp, shard_numel=inp.numel() // self.world_size)
        if pair is None or not pair[1].supports(inp):
            return None
        return pair[1].reduce_scatter(inp)

    @contextmanager
    def capture(self):
        """Rebind the single-stream workspaces around CUDA graph capture."""
        if not self._workspaces:
            yield
            return
        torch.accelerator.synchronize(self.device)
        for ag, rs in self._workspaces.values():
            ag.rebind_stream()
            rs.rebind_stream()
        try:
            yield
        finally:
            torch.accelerator.synchronize(self.device)
            for ag, rs in self._workspaces.values():
                ag.rebind_stream()
                rs.rebind_stream()

    def destroy(self) -> None:
        for ag, rs in self._workspaces.values():
            ag.destroy()
            rs.destroy()
        self._workspaces.clear()
