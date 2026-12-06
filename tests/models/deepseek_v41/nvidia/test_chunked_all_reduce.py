# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`ChunkedAllReduce` reassembles every row of a chunked producer, joined back
to the current stream, eagerly and inside a captured CUDA graph. With one TP
rank the all-reduce is the identity, so the result must equal the producer's
whole output exactly."""

import pytest
import torch

from vllm.models.deepseek_v41.nvidia.ops.chunked_all_reduce import ChunkedAllReduce

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.mark.parametrize("num_chunks", [2, 3])
@pytest.mark.parametrize("num_tokens", [128, 1000, 4096])
@pytest.mark.parametrize("capture", [False, True])
def test_chunked_all_reduce_matches_producer(
    dist_init, monkeypatch, num_chunks, num_tokens, capture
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
            out = chunked(num_tokens, produce)
        x.copy_(torch.randn_like(x))
        graph.replay()
    else:
        out = chunked(num_tokens, produce)
    torch.accelerator.synchronize()

    torch.testing.assert_close(out, x * 2 + 1, atol=0, rtol=0)
    assert calls[0][0] == 0 and calls[-1][1] == num_tokens
    assert all(a[1] == b[0] for a, b in zip(calls, calls[1:]))
    assert len(calls) <= num_chunks
