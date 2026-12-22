# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in b12x SM12x PCIe two-shot reduce-scatter for the AG/RS MoE combine.

`VLLM_FLASHINFER_DSV41_SM120_B12X_PCIE_RS=fp8|bf16` replaces the
`allgather_reducescatter` all2all backend's combine (`reduce_scatterv`) with
FlashInfer's embedded b12x PCIe two-shot reduce-scatter over CUDA-IPC peer
buffers, for boxes without NVLink:

- `fp8`: `TwoShotReduceScatter.reduce_scatter_fp8`. Each rank quantizes its
  partial sums per token to FP8 e4m3 once; the reduction runs in FP32. Lossy:
  every partial carries one FP8 rounding.
- `bf16`: `PCIeTwoShotBF16.reduce_scatter`. BF16 transport, FP32
  accumulation in a fixed rank order, one BF16 rounding.

The two-shot kernels need equal shards, so only steps where every rank has
the same token count (graph-padded steps; uneven eager steps keep NCCL) and at
most `VLLM_FLASHINFER_DSV41_SM120_B12X_PCIE_RS_MAX_TOKENS` tokens per rank
take it. Every decision here depends only on values all ranks of the group
share (the DP chunk sizes, the hidden size, capture state), because a rank
taking a different collective than its peers would hang them.
"""

from contextlib import nullcontext, suppress
from dataclasses import dataclass
from functools import cache
from typing import Any

import torch
import torch.distributed as dist

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)

_SUPPORTED_WORLD_SIZES = (2, 4, 8)
_THREADS = 512
_BLOCK_LIMIT = 64


@dataclass
class _Channel:
    runtime: Any
    plan: Any


# (id(cpu_group), row_elems) -> channel, or None after a failed setup.
_CHANNELS: dict[tuple[int, int], _Channel | None] = {}


def _mode() -> str:
    return envs.VLLM_FLASHINFER_DSV41_SM120_B12X_PCIE_RS.strip().lower()


@cache
def _b12x_pcie() -> Any | None:
    """The b12x `comm.pcie` module when the switch is on and it can run."""
    mode = _mode()
    if mode in ("", "0", "off"):
        return None
    if mode not in ("fp8", "bf16"):
        logger.warning_once(
            "VLLM_FLASHINFER_DSV41_SM120_B12X_PCIE_RS=%s is not one of fp8, "
            "bf16; keeping NCCL reduce-scatter.",
            mode,
        )
        return None
    if not current_platform.is_device_capability_family(120):
        logger.warning_once(
            "VLLM_FLASHINFER_DSV41_SM120_B12X_PCIE_RS is set but the device is "
            "not SM12x; keeping NCCL reduce-scatter."
        )
        return None
    try:
        from b12x.comm import pcie
    except Exception as e:  # noqa: BLE001 - optional dependency
        logger.warning_once(
            "VLLM_FLASHINFER_DSV41_SM120_B12X_PCIE_RS is set but b12x comm.pcie "
            "is unavailable (%s); keeping NCCL reduce-scatter.",
            e,
        )
        return None
    if not pcie.is_supported():
        logger.warning_once(
            "VLLM_FLASHINFER_DSV41_SM120_B12X_PCIE_RS is set but b12x comm.pcie "
            "reports unsupported; keeping NCCL reduce-scatter."
        )
        return None
    logger.info_once(
        "MoE AG/RS combine: using the b12x PCIe two-shot %s reduce-scatter for "
        "equal shards.",
        mode,
    )
    return pcie


def _max_tokens() -> int:
    return max(1, envs.VLLM_FLASHINFER_DSV41_SM120_B12X_PCIE_RS_MAX_TOKENS)


def _create_channel(
    pcie: Any, dist_group: Any, row_elems: int, device: torch.device
) -> _Channel | None:
    """Build the IPC runtime and its prepared plan, collectively."""
    from b12x.preparation import require_prepared

    cpu_group = dist_group.cpu_group
    world_size = dist_group.world_size
    max_rows = _max_tokens() * world_size
    fp8 = _mode() == "fp8"
    channel: _Channel | None = None
    error: Exception | None = None
    try:
        cls = pcie.TwoShotReduceScatter if fp8 else pcie.PCIeTwoShotBF16
        runtime = cls.from_exchange_group(
            exchange_group=cpu_group,
            device=device,
            max_rows=max_rows,
            row_elems=row_elems,
        )
        # One plan serves every row count: b12x 0.7.6 compiles the two-shot
        # launcher per (operation, world, rank, slot, threads, row_elems), and
        # reduce_scatter_fp8 / reduce_scatter take the row count at launch.
        payload = torch.empty(
            (max_rows, row_elems),
            dtype=torch.float8_e4m3fn if fp8 else torch.bfloat16,
            device=device,
        )
        call: dict[str, Any] = {
            "payload": payload,
            "threads": _THREADS,
            "block_limit": _BLOCK_LIMIT,
        }
        if fp8:
            call["scale"] = torch.empty(max_rows, dtype=torch.float32, device=device)
        surface = (
            "TwoShotReduceScatter.reduce_scatter_fp8"
            if fp8
            else "PCIeTwoShotBF16.reduce_scatter"
        )
        plan = pcie.plan(
            pcie.query_from_runtime(runtime, surface=surface, call=call),
            runtime=runtime,
        )
        require_prepared(plan, "comm.pcie")
        channel = _Channel(runtime=runtime, plan=plan)
    except Exception as e:  # noqa: BLE001 - agree below, then fall back
        error = e
    # Every rank must take the same path from here on.
    ok = torch.tensor([0 if channel is None else 1], dtype=torch.int32)
    dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=cpu_group)
    if int(ok.item()) == 1:
        logger.info(
            "b12x PCIe %s reduce-scatter ready (world=%d, row_elems=%d, max_rows=%d).",
            _mode(),
            world_size,
            row_elems,
            max_rows,
        )
        return channel
    logger.warning(
        "b12x PCIe reduce-scatter setup failed on %s; keeping NCCL reduce-scatter: %s",
        "this rank" if error is not None else "a peer rank",
        error,
    )
    if channel is not None:
        with suppress(Exception):
            channel.runtime.close()
    return None


def _aligned(t: torch.Tensor) -> torch.Tensor:
    t = t.contiguous()
    return t if t.data_ptr() % 16 == 0 else t.clone()


def b12x_pcie_reduce_scatter(
    dist_group: Any,
    hidden_states: torch.Tensor,
    sizes: list[int],
    output: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Reduce-scatter `hidden_states` rows over `dist_group` on b12x, into
    `output` when given, or None to keep NCCL. Equal shards only."""
    pcie = _b12x_pcie()
    if pcie is None:
        return None
    world_size = int(dist_group.world_size)
    shard = int(sizes[0]) if sizes else 0
    if (
        world_size not in _SUPPORTED_WORLD_SIZES
        or (_mode() == "bf16" and world_size != 4)
        or len(sizes) != world_size
        or not 0 < shard <= _max_tokens()
        or any(int(size) != shard for size in sizes)
        or hidden_states.dim() != 2
        or hidden_states.shape[0] != shard * world_size
        or hidden_states.dtype != torch.bfloat16
        or hidden_states.shape[1] % 16
        or not isinstance(dist_group.cpu_group, dist.ProcessGroup)
    ):
        return None
    row_elems = int(hidden_states.shape[1])
    key = (id(dist_group.cpu_group), row_elems)
    if key not in _CHANNELS:
        if torch.cuda.is_current_stream_capturing():
            # Setup allocates and exchanges IPC handles; every rank captures
            # the same sizes, so all of them skip it here alike.
            return None
        _CHANNELS[key] = _create_channel(
            pcie, dist_group, row_elems, hidden_states.device
        )
    channel = _CHANNELS[key]
    if channel is None:
        return None

    out = torch.empty(
        (shard, row_elems), dtype=torch.bfloat16, device=hidden_states.device
    )
    capture = (
        channel.runtime.capture(plan=channel.plan)
        if torch.cuda.is_current_stream_capturing()
        else nullcontext()
    )
    with capture:
        if _mode() == "fp8":
            from vllm import _custom_ops as ops

            payload, scale = ops.scaled_fp8_quant(
                hidden_states.contiguous(), use_per_token_if_dynamic=True
            )
            channel.runtime.reduce_scatter_fp8(
                payload,
                scale.view(-1),
                out,
                plan=channel.plan,
                threads=_THREADS,
                block_limit=_BLOCK_LIMIT,
            )
        else:
            channel.runtime.reduce_scatter(
                _aligned(hidden_states),
                out,
                plan=channel.plan,
                threads=_THREADS,
                block_limit=_BLOCK_LIMIT,
            )
    if output is None:
        return out
    return output.copy_(out)
