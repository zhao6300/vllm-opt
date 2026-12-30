# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`ChunkedAllReduce` reassembles every row of a chunked producer, joined back
to the current stream, eagerly and inside a captured CUDA graph. With one TP
rank the all-reduce is the identity, so the result must equal the producer's
whole output exactly. The chunk split covers every row once, in the requested
proportions, on tile-aligned boundaries."""

import pytest
import torch

from vllm.forward_context import DPMetadata
from vllm.models.deepseek_v41.nvidia.ops.chunked_all_reduce import (
    ChunkedAllReduce,
    chunk_bounds,
    dp_chunk_bounds,
    parse_split,
)


@pytest.mark.parametrize(
    ("num_tokens", "weights", "expected"),
    [
        (8192, (1.0, 1.0), [(0, 4096), (4096, 8192)]),
        # 0.7 of 8192 = 5734.4 rounds up to the 128-row tile at 5760.
        (8192, (0.7, 0.3), [(0, 5760), (5760, 8192)]),
        (8192, (0.5, 0.3, 0.2), [(0, 4096), (4096, 6656), (6656, 8192)]),
        (
            4096,
            (1.0, 1.0, 1.0, 1.0),
            [(0, 1024), (1024, 2048), (2048, 3072), (3072, 4096)],
        ),
        # A chunk rounding empties is dropped; the rest still covers every row.
        (200, (0.9, 0.1), [(0, 200)]),
    ],
)
def test_chunk_bounds(num_tokens, weights, expected):
    assert chunk_bounds(num_tokens, weights) == expected


@pytest.mark.parametrize(
    "dp_tokens", [[8192, 8192], [8192, 300], [8192, 1], [100, 2048, 5000]]
)
def test_dp_chunks_pair_up_across_ranks(dp_tokens):
    """Every DP rank runs as many MoE dispatches as the others, each sized by
    all ranks' chunks, and between them covers its own rows."""
    bounds = dp_chunk_bounds(dp_tokens, (0.7, 0.3))

    for num_tokens, chunks in zip(dp_tokens, bounds):
        assert len(chunks) == 2
        assert all(0 <= start < stop <= num_tokens for start, stop in chunks)
        assert {r for a, b in chunks for r in range(a, b)} == set(range(num_tokens))
    metadata = DPMetadata(torch.tensor(dp_tokens, dtype=torch.int32))
    for chunk in zip(*bounds):
        sizes = [stop - start for start, stop in chunk]
        with metadata.chunk_sizes(sizes), metadata.sp_local_sizes(1):
            assert metadata.get_chunk_sizes_across_dp_rank() == sizes
    with metadata.sp_local_sizes(1):
        assert metadata.get_chunk_sizes_across_dp_rank() == dp_tokens


@pytest.mark.parametrize("value", ["0.7", "0.7,0", "0.7,-0.3", "a,b"])
def test_parse_split_rejects(value):
    with pytest.raises(ValueError):
        parse_split("X", value)


def test_parse_split():
    assert parse_split("X", "") is None
    assert parse_split("X", "0.7, 0.3") == (0.7, 0.3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("weights", [None, (0.7, 0.3)])
@pytest.mark.parametrize("num_chunks", [2, 3])
@pytest.mark.parametrize("num_tokens", [128, 1000, 4096])
@pytest.mark.parametrize("capture", [False, True])
def test_chunked_all_reduce_matches_producer(
    dist_init, monkeypatch, weights, num_chunks, num_tokens, capture
):
    monkeypatch.setenv("VLLM_DSV41_CHUNKED_AR_TOKENS", "1")
    monkeypatch.setenv("VLLM_DSV41_CHUNKED_AR_CHUNKS", str(num_chunks))
    chunked = ChunkedAllReduce()
    x = torch.randn(num_tokens, 256, device="cuda", dtype=torch.bfloat16)
    calls: list[tuple[int, int]] = []

    def produce(start: int, stop: int) -> torch.Tensor:
        calls.append((start, stop))
        return x[start:stop] * 2 + 1

    if capture:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
            out = chunked(num_tokens, produce, weights)
        x.copy_(torch.randn_like(x))
        graph.replay()
    else:
        out = chunked(num_tokens, produce, weights)
    torch.accelerator.synchronize()

    torch.testing.assert_close(out, x * 2 + 1, atol=0, rtol=0)
    assert calls[0][0] == 0 and calls[-1][1] == num_tokens
    assert all(a[1] == b[0] for a, b in zip(calls, calls[1:]))
    assert calls == chunked.chunks(num_tokens, weights)
