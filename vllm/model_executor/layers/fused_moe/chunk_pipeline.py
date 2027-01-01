# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Overlap the DP dispatch and combine of an allgather_reducescatter modular MoE
kernel with the experts of other chunks of its rows.

    current stream:                 experts 0     experts 1
    side stream:    dispatch 0, 1        combine 0             combine 1

Active around one MoE forward: `FusedMoEKernelModularImpl.apply` runs its rows
through `run`, and `MoEPrepareAndFinalizeNaiveDPEPModular` takes its combine
stream and buffers from it. Every DP rank runs the same number of chunks, so
that their collectives pair up.
"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import torch

from vllm.forward_context import get_forward_context

_active: "MoEChunkPipeline | None" = None


def get_moe_chunk_pipeline() -> "MoEChunkPipeline | None":
    return _active


class MoEChunkPipeline:
    def __init__(
        self,
        stream: torch.cuda.Stream,
        bounds: list[tuple[int, int]],
        sizes: list[list[int]],
        on_chunk: Callable[[int, int, torch.Tensor], None],
    ) -> None:
        """Args:
        stream: side stream of the DP collectives, with its own communicator.
        bounds: this rank's `(start, stop)` rows of each chunk.
        sizes: every DP rank's row count, per chunk.
        on_chunk: called with `(start, stop, output_rows)` once a chunk's
            combine is queued on `stream`; it orders its own reads after that.
        """
        self.stream = stream
        self.bounds = bounds
        self.sizes = sizes
        self.on_chunk = on_chunk
        self.ran = False
        self._buffers: list[torch.Tensor] = []

    @contextmanager
    def activate(self) -> Iterator[None]:
        global _active
        assert _active is None
        _active = self
        try:
            yield
        finally:
            _active = None

    @contextmanager
    def comm_region(self) -> Iterator[None]:
        """Run the body on the side stream, after the current stream's work."""
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            yield

    def allocate(
        self, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        """A chunk's own combine input, kept until the pipeline is joined: the
        side stream may still read it while later chunks run."""
        buffer = torch.empty(shape, dtype=dtype, device=device)
        self._buffers.append(buffer)
        return buffer

    def run(
        self,
        prepare: Callable[[int, int], Any],
        execute: Callable[[int, int, Any], torch.Tensor],
    ) -> None:
        """Dispatch every chunk with `prepare(start, stop)` on the side stream,
        then run `execute(start, stop, prepared)`, its experts and combine, chunk
        by chunk."""
        metadata = get_forward_context().dp_metadata
        assert metadata is not None
        main = torch.cuda.current_stream()
        # Side-stream results stay referenced until the join.
        prepared = []
        with self.comm_region():
            for (start, stop), sizes in zip(self.bounds, self.sizes):
                with metadata.chunk_sizes(sizes):
                    outputs = prepare(start, stop)
                dispatched = torch.cuda.Event()
                dispatched.record(self.stream)
                prepared.append((outputs, dispatched))
        for (start, stop), sizes, (outputs, dispatched) in zip(
            self.bounds, self.sizes, prepared
        ):
            main.wait_event(dispatched)
            with metadata.chunk_sizes(sizes):
                rows = execute(start, stop, outputs)
            self.on_chunk(start, stop, rows)
        main.wait_stream(self.stream)
        self.ran = True
