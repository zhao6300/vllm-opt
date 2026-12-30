# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Overlap a row-wise producer of a TP partial sum with its all-reduce.

Large batches (VLLM_DSV41_CHUNKED_AR_TOKENS) produce the partial chunk by
chunk on the current stream; each chunk's all-reduce runs on a side stream
while the next chunk is produced, so only the last one stays exposed. On PCIe
the b12x DMA all-reduce moves data on the copy engines, beside the producer's
GEMMs on the SMs. The fork and join sit inside one producer call, so piecewise
and breakable CUDA graph captures hold both. Engram's wkv pipelines its two
all-gathers on the same stream and chunks (`Engram._chunked_kv`).
"""

from collections.abc import Callable

import torch

import vllm.envs as envs
from vllm.distributed import get_tp_group, tensor_model_parallel_all_reduce
from vllm.utils.math_utils import round_up
from vllm.v1.worker.ubatching import dbo_enabled

# Chunk boundaries are rounded to this many rows, for GEMM tile alignment.
_ROW_ALIGN = 128


def chunk_bounds(num_tokens: int, weights: tuple[float, ...]) -> list[tuple[int, int]]:
    """The `(start, stop)` row ranges splitting `num_tokens` rows in the
    proportions `weights`, boundaries rounded to `_ROW_ALIGN` rows; chunks that
    rounding empties are dropped."""
    total = sum(weights)
    bounds, start, acc = [], 0, 0.0
    for weight in weights[:-1]:
        acc += weight
        stop = min(round_up(round(num_tokens * acc / total), _ROW_ALIGN), num_tokens)
        if stop > start:
            bounds.append((start, stop))
            start = stop
    if start < num_tokens:
        bounds.append((start, num_tokens))
    return bounds


def dp_chunk_bounds(
    dp_tokens: list[int], weights: tuple[float, ...]
) -> list[list[tuple[int, int]]]:
    """Each DP rank's `chunk_bounds` of its own rows, `len(weights)` of them on
    every rank so that their collectives pair up: a batch too small to split
    that often repeats its last row."""
    bounds = [chunk_bounds(n, weights) for n in dp_tokens]
    return [
        b + [(n - 1, n)] * (len(weights) - len(b)) for n, b in zip(dp_tokens, bounds)
    ]


def parse_split(name: str, value: str) -> tuple[float, ...] | None:
    """The env `name`'s comma-separated positive chunk weights, at least two;
    None (an even split) when empty."""
    if not value.strip():
        return None
    weights = tuple(float(w) for w in value.split(","))
    if len(weights) < 2 or any(w <= 0 for w in weights):
        raise ValueError(
            f"{name} takes two or more positive weights, e.g. 0.7,0.3; got {value!r}"
        )
    return weights


class ChunkedAllReduce:
    def __init__(self) -> None:
        self.min_tokens = envs.VLLM_DSV41_CHUNKED_AR_TOKENS
        self.num_chunks = max(2, envs.VLLM_DSV41_CHUNKED_AR_CHUNKS)
        self.even = (1.0,) * self.num_chunks
        # None splits a site evenly. The MoE outlasts its all-reduce, so a short
        # last chunk exposes less; wo_b's all-reduce outlasts its GEMM, so a
        # short first chunk does.
        self.moe_split = parse_split(
            "VLLM_DSV41_CHUNKED_AR_MOE_SPLIT", envs.VLLM_DSV41_CHUNKED_AR_MOE_SPLIT
        )
        self.wo_b_split = parse_split(
            "VLLM_DSV41_CHUNKED_AR_WO_B_SPLIT", envs.VLLM_DSV41_CHUNKED_AR_WO_B_SPLIT
        )
        self.stream = torch.cuda.Stream(
            priority=envs.VLLM_DSV41_CHUNKED_AR_STREAM_PRIORITY
        )
        # Its all-reduces get their own NCCL communicator, so they never share
        # one with the current stream's collectives. Collective over TP.
        pynccl_comm = getattr(get_tp_group().device_communicator, "pynccl_comm", None)
        if pynccl_comm is not None and not pynccl_comm.disabled:
            pynccl_comm.bind_stream(self.stream)

    def applies(self, num_tokens: int) -> bool:
        # Under DBO the all-reduces already overlap the other microbatch.
        return num_tokens >= self.min_tokens and not dbo_enabled()

    def chunks(
        self, num_tokens: int, weights: tuple[float, ...] | None = None
    ) -> list[tuple[int, int]]:
        """The `(start, stop)` row ranges a batch of `num_tokens` splits into,
        in the proportions `weights` (even by default)."""
        return chunk_bounds(num_tokens, weights or self.even)

    def __call__(
        self,
        num_tokens: int,
        produce: Callable[[int, int], torch.Tensor],
        weights: tuple[float, ...] | None = None,
        bounds: list[tuple[int, int]] | None = None,
    ) -> torch.Tensor:
        """The all-reduced `produce(0, num_tokens)`, from per-chunk calls of
        `produce(start, stop)` that each return rows `start:stop` of the TP
        partial, split as `bounds`, or else `chunks(num_tokens, weights)`."""
        main = torch.cuda.current_stream()
        out: torch.Tensor | None = None
        # The partials stay referenced until the join, so the allocator cannot
        # hand their memory to the current stream while an all-reduce reads it.
        partials = []
        for start, stop in bounds or self.chunks(num_tokens, weights):
            partial = produce(start, stop)
            if out is None:
                out = partial.new_empty((num_tokens, *partial.shape[1:]))
            self.stream.wait_stream(main)
            with torch.cuda.stream(self.stream):
                out[start:stop].copy_(tensor_model_parallel_all_reduce(partial))
            partials.append(partial)
        main.wait_stream(self.stream)
        assert out is not None
        return out
