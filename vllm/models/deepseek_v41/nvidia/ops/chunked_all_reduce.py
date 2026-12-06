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
from vllm.utils.math_utils import cdiv, round_up
from vllm.v1.worker.ubatching import dbo_enabled

# Chunk boundaries are rounded to this many rows, for GEMM tile alignment.
_ROW_ALIGN = 128


class ChunkedAllReduce:
    def __init__(self) -> None:
        self.min_tokens = envs.VLLM_DSV41_CHUNKED_AR_TOKENS
        self.num_chunks = max(2, envs.VLLM_DSV41_CHUNKED_AR_CHUNKS)
        self.stream = torch.cuda.Stream()
        # Its all-reduces get their own NCCL communicator, so they never share
        # one with the current stream's collectives. Collective over TP.
        pynccl_comm = getattr(get_tp_group().device_communicator, "pynccl_comm", None)
        if pynccl_comm is not None and not pynccl_comm.disabled:
            pynccl_comm.bind_stream(self.stream)

    @classmethod
    def create(cls, tp_size: int) -> "ChunkedAllReduce | None":
        if envs.VLLM_DSV41_CHUNKED_AR_TOKENS <= 0 or tp_size == 1:
            return None
        return cls()

    def applies(self, num_tokens: int) -> bool:
        # Under DBO the all-reduces already overlap the other microbatch.
        return num_tokens >= self.min_tokens and not dbo_enabled()

    def chunks(self, num_tokens: int) -> list[tuple[int, int]]:
        """The `(start, stop)` row ranges a batch of `num_tokens` splits into."""
        step = round_up(cdiv(num_tokens, self.num_chunks), _ROW_ALIGN)
        return [
            (start, min(start + step, num_tokens))
            for start in range(0, num_tokens, step)
        ]

    def __call__(
        self, num_tokens: int, produce: Callable[[int, int], torch.Tensor]
    ) -> torch.Tensor:
        """The all-reduced `produce(0, num_tokens)`, from per-chunk calls of
        `produce(start, stop)` that each return rows `start:stop` of the TP
        partial."""
        main = torch.cuda.current_stream()
        out: torch.Tensor | None = None
        # The partials stay referenced until the join, so the allocator cannot
        # hand their memory to the current stream while an all-reduce reads it.
        partials = []
        for start, stop in self.chunks(num_tokens):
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
