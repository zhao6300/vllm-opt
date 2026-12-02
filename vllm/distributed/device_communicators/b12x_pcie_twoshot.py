# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""b12x PCIe two-shot all-gather / reduce-scatter channels for SM12x boxes.

Two opt-in users share these channels:

- `VLLM_FLASHINFER_DSV41_SM120_B12X_PCIE_SP=bf16|fp8`: the TP group's
  `custom_all_gather` / `custom_reduce_scatter`, i.e. sequence parallelism's
  `sp_all_gather` / `sp_reduce_scatter`.
- `VLLM_FLASHINFER_DSV41_SM120_B12X_PCIE_AG=1`: the `allgather_reducescatter`
  MoE dispatch all-gather (`all2all._gather_rows`).

Kinds:

- `bf16` (`PCIeTwoShotBF16`, TP4 only): the all-gather is a raw 16-byte
  word copy, so it carries any dtype bit-exactly as long as a row is a
  multiple of 16 bytes; the reduce-scatter sums BF16 in FP32 in a fixed rank
  order with one rounding.
- `fp8` (`TwoShotReduceScatter`, 2/4/8 ranks): per-token FP8 e4m3 transport
  for BF16 rows (lossy); other tensors keep the next backend.

Both need equal shards (every rank the same row count) and at most
`max_rows_per_rank` rows per rank, which sizes the IPC staging. One channel
is built per (group, kind, row width) on its first eager call, with plans for
both collectives; b12x compiles the launchers independently of the row count.
Every decision depends only on what all ranks share (shapes, dtypes, sizes,
capture state, agreed setup results), so ranks never split between b12x and
NCCL.
"""

from contextlib import nullcontext, suppress
from dataclasses import dataclass
from functools import cache
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)

_WORLD_SIZES = {"bf16": (4,), "fp8": (2, 4, 8)}
_ROW_ALIGN = {"bf16": 8, "fp8": 16}
_THREADS = 512
_BLOCK_LIMIT = 64
# Each channel owns an IPC slab; cap them per group and kind.
_MAX_CHANNELS = 8


@dataclass
class _Channel:
    runtime: Any
    plans: dict[str, Any]


_CHANNELS: dict[tuple, _Channel | None] = {}


@cache
def _b12x_pcie() -> Any | None:
    if not current_platform.is_device_capability_family(120):
        logger.warning_once(
            "b12x PCIe two-shot collectives were requested but the device is "
            "not SM12x; keeping NCCL."
        )
        return None
    try:
        from b12x.comm import pcie
    except Exception as e:  # noqa: BLE001 - optional dependency
        logger.warning_once("b12x comm.pcie is unavailable (%s); keeping NCCL.", e)
        return None
    if not pcie.is_supported():
        logger.warning_once("b12x comm.pcie reports unsupported; keeping NCCL.")
        return None
    return pcie


def _surfaces(kind: str) -> dict[str, str]:
    if kind == "bf16":
        return {
            "reduce_scatter": "PCIeTwoShotBF16.reduce_scatter",
            "all_gather": "PCIeTwoShotBF16.all_gather",
        }
    return {
        "reduce_scatter": "TwoShotReduceScatter.reduce_scatter_fp8",
        "all_gather": "TwoShotReduceScatter.all_gather_fp8",
    }


def _create(
    pcie: Any,
    group: ProcessGroup,
    world_size: int,
    kind: str,
    row_elems: int,
    max_rows_per_rank: int,
    device: torch.device,
) -> _Channel | None:
    from b12x.preparation import require_prepared

    runtime = None
    channel = None
    error: Exception | None = None
    try:
        cls = pcie.PCIeTwoShotBF16 if kind == "bf16" else pcie.TwoShotReduceScatter
        runtime = cls.from_exchange_group(
            exchange_group=group,
            device=device,
            max_rows=max_rows_per_rank * world_size,
            row_elems=row_elems,
        )
        dtype = torch.bfloat16 if kind == "bf16" else torch.float8_e4m3fn
        plans = {}
        for operation, surface in _surfaces(kind).items():
            rows = max_rows_per_rank * (
                world_size if operation == "reduce_scatter" else 1
            )
            call: dict[str, Any] = {
                "payload": torch.empty((rows, row_elems), dtype=dtype, device=device),
                "threads": _THREADS,
                "block_limit": _BLOCK_LIMIT,
            }
            if kind == "fp8":
                call["scale"] = torch.empty(rows, dtype=torch.float32, device=device)
            plan = pcie.plan(
                pcie.query_from_runtime(runtime, surface=surface, call=call),
                runtime=runtime,
            )
            require_prepared(plan, "comm.pcie")
            plans[operation] = plan
        channel = _Channel(runtime=runtime, plans=plans)
    except Exception as e:  # noqa: BLE001 - agree below, then fall back
        error = e
    ok = torch.tensor([0 if channel is None else 1], dtype=torch.int32)
    dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group)
    if int(ok.item()) == 1:
        logger.info(
            "b12x PCIe two-shot %s channel ready (world=%d, row_elems=%d, "
            "max_rows_per_rank=%d).",
            kind,
            world_size,
            row_elems,
            max_rows_per_rank,
        )
        return channel
    logger.warning(
        "b12x PCIe two-shot %s channel setup failed on %s; keeping NCCL: %s",
        kind,
        "this rank" if error is not None else "a peer rank",
        error,
    )
    if runtime is not None:
        with suppress(Exception):
            runtime.close()
    return None


def _channel(
    group: Any,
    world_size: int,
    kind: str,
    row_elems: int,
    max_rows_per_rank: int,
    device: torch.device,
) -> _Channel | None:
    if not isinstance(group, ProcessGroup):
        return None
    key = (id(group), kind, row_elems, max_rows_per_rank)
    if key in _CHANNELS:
        return _CHANNELS[key]
    if torch.cuda.is_current_stream_capturing():
        # Setup allocates and exchanges IPC handles; every rank captures the
        # same shapes, so all of them skip it here alike.
        return None
    built = sum(1 for k in _CHANNELS if k[0] == id(group) and k[1] == kind)
    if built >= _MAX_CHANNELS:
        return None
    pcie = _b12x_pcie()
    _CHANNELS[key] = (
        None
        if pcie is None
        else _create(
            pcie, group, world_size, kind, row_elems, max_rows_per_rank, device
        )
    )
    return _CHANNELS[key]


def _capture(channel: _Channel, operation: str):
    if torch.cuda.is_current_stream_capturing():
        return channel.runtime.capture(plan=channel.plans[operation])
    return nullcontext()


def _aligned(t: torch.Tensor) -> torch.Tensor:
    t = t.contiguous()
    return t if t.data_ptr() % 16 == 0 else t.clone()


def _usable(kind: str, world_size: int) -> bool:
    return kind in _WORLD_SIZES and world_size in _WORLD_SIZES[kind]


def reduce_scatter(
    group: Any,
    world_size: int,
    kind: str,
    max_rows_per_rank: int,
    x: torch.Tensor,
) -> torch.Tensor | None:
    """Sum `x` `[world * rows, H]` (BF16) and return this rank's `[rows, H]`
    shard, or None to keep the next backend."""
    if not _usable(kind, world_size) or x.dim() != 2 or x.dtype != torch.bfloat16:
        return None
    rows_total, row_elems = map(int, x.shape)
    if rows_total % world_size or row_elems % _ROW_ALIGN[kind]:
        return None
    rows = rows_total // world_size
    if not 0 < rows <= max_rows_per_rank:
        return None
    channel = _channel(group, world_size, kind, row_elems, max_rows_per_rank, x.device)
    if channel is None:
        return None
    out = torch.empty((rows, row_elems), dtype=torch.bfloat16, device=x.device)
    plan = channel.plans["reduce_scatter"]
    with _capture(channel, "reduce_scatter"):
        if kind == "fp8":
            from vllm import _custom_ops as ops

            payload, scale = ops.scaled_fp8_quant(
                x.contiguous(), use_per_token_if_dynamic=True
            )
            channel.runtime.reduce_scatter_fp8(
                payload,
                scale.view(-1),
                out,
                plan=plan,
                threads=_THREADS,
                block_limit=_BLOCK_LIMIT,
            )
        else:
            channel.runtime.reduce_scatter(
                _aligned(x), out, plan=plan, threads=_THREADS, block_limit=_BLOCK_LIMIT
            )
    return out


def all_gather(
    group: Any,
    world_size: int,
    kind: str,
    max_rows_per_rank: int,
    x: torch.Tensor,
) -> torch.Tensor | None:
    """Concatenate every rank's `x` along dim 0 (equal row counts), or None
    to keep the next backend."""
    if not _usable(kind, world_size) or x.dim() == 0:
        return None
    rows = int(x.shape[0])
    if not 0 < rows <= max_rows_per_rank:
        return None
    if kind == "bf16":
        row_bytes = (x.numel() // rows) * x.element_size()
        if row_bytes == 0 or row_bytes % 16:
            return None
        row_elems = row_bytes // 2
        channel = _channel(
            group, world_size, kind, row_elems, max_rows_per_rank, x.device
        )
        if channel is None:
            return None
        # The BF16 all-gather copies 16-byte words verbatim: any dtype.
        payload = _aligned(x).view(-1).view(torch.uint8).view(torch.bfloat16)
        payload = payload.view(rows, row_elems)
        out = torch.empty(
            (rows * world_size, row_elems), dtype=torch.bfloat16, device=x.device
        )
        with _capture(channel, "all_gather"):
            channel.runtime.all_gather(
                payload,
                out,
                plan=channel.plans["all_gather"],
                threads=_THREADS,
                block_limit=_BLOCK_LIMIT,
            )
        return out.view(torch.uint8).view(x.dtype).view(rows * world_size, *x.shape[1:])
    # fp8: per-token quantized BF16 rows only.
    if x.dim() != 2 or x.dtype != torch.bfloat16 or x.shape[1] % _ROW_ALIGN[kind]:
        return None
    row_elems = int(x.shape[1])
    channel = _channel(group, world_size, kind, row_elems, max_rows_per_rank, x.device)
    if channel is None:
        return None
    from vllm import _custom_ops as ops

    payload, scale = ops.scaled_fp8_quant(x.contiguous(), use_per_token_if_dynamic=True)
    out = torch.empty(
        (rows * world_size, row_elems), dtype=torch.bfloat16, device=x.device
    )
    with _capture(channel, "all_gather"):
        channel.runtime.all_gather_fp8(
            payload,
            scale.view(-1),
            out,
            plan=channel.plans["all_gather"],
            threads=_THREADS,
            block_limit=_BLOCK_LIMIT,
        )
    return out


def gather_rows(
    dist_group: Any, tensors: list[torch.Tensor], sizes: list[int], max_rows: int
) -> list[torch.Tensor] | None:
    """`all2all._gather_rows` on the b12x BF16 byte-copy all-gather: every
    tensor's rows packed into one 16-byte-aligned row, gathered, unpacked.
    Equal shards only; None keeps the existing path."""
    world_size = int(dist_group.world_size)
    rows = int(tensors[0].shape[0]) if tensors else 0
    if (
        not _usable("bf16", world_size)
        or rows == 0
        or len(sizes) != world_size
        or any(int(size) != rows for size in sizes)
        or any(t.shape[0] != rows or not t.is_cuda for t in tensors)
    ):
        return None
    widths = [t.numel() // rows * t.element_size() for t in tensors]
    row_bytes = -(-sum(widths) // 16) * 16
    if row_bytes == 0:
        return None
    packed = torch.empty((rows, row_bytes), dtype=torch.uint8, device=tensors[0].device)
    offset = 0
    for tensor, width in zip(tensors, widths):
        packed[:, offset : offset + width] = tensor.reshape(rows, -1).view(torch.uint8)
        offset += width
    gathered = all_gather(dist_group.cpu_group, world_size, "bf16", max_rows, packed)
    if gathered is None:
        return None
    out = []
    offset = 0
    for tensor, width in zip(tensors, widths):
        part = gathered[:, offset : offset + width].contiguous().view(tensor.dtype)
        tail = tensor.shape[1:]
        out.append(part.view(-1, *tail) if tail else part.view(-1))
        offset += width
    return out
