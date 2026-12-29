# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Vocabulary-sharded sampling must pick the tokens of full-vocabulary sampling.

Every TP rank is simulated in-process: each all-gather is fed with the inputs of
all ranks.
"""

import contextlib
from collections.abc import Callable
from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.worker.gpu import vocab_shard
from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample
from vllm.v1.worker.gpu.vocab_shard import (
    VocabShard,
    shard_gumbel_sample,
    shard_rejection_sample,
)

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="Triton kernels require CUDA"
)

DEVICE = current_platform.device_type


class _PendingGather(Exception):
    pass


def _run_on_all_ranks(
    monkeypatch: pytest.MonkeyPatch, tp_size: int, fn: Callable[[int], object]
) -> list:
    """Run `fn(rank)` for every rank, replaying until no all-gather is missing."""
    gathered: list[torch.Tensor] = []
    monkeypatch.setattr(
        vocab_shard, "get_tp_group", lambda: SimpleNamespace(world_size=tp_size)
    )
    while True:
        inputs, outputs = [], []
        for rank in range(tp_size):
            calls = iter(gathered)

            def all_gather(tensor, calls=calls, inputs=inputs):
                if (result := next(calls, None)) is not None:
                    return result
                inputs.append(tensor.clone())
                raise _PendingGather

            monkeypatch.setattr(vocab_shard, "all_gather_dim0", all_gather)
            with contextlib.suppress(_PendingGather):
                outputs.append(fn(rank))
        if not inputs:
            return outputs
        assert len(inputs) == tp_size
        gathered.append(torch.cat(inputs))


@pytest.mark.parametrize("use_fp64", [False, True])
@pytest.mark.parametrize("is_drafting", [False, True])
def test_gumbel_sample_matches_full_vocab(monkeypatch, is_drafting, use_fp64):
    torch.manual_seed(0)
    tp_size, width, num_cols = 4, 2560, 3
    logits = (torch.randn(6, tp_size * width, device=DEVICE) * 4).bfloat16()
    idx_mapping = torch.tensor([5, 2, 7, 0, 4, 3], dtype=torch.int32, device=DEVICE)
    temperature = torch.tensor([0.0, 1, 1, 0.7, 2.0, 0.7, 1, 1], device=DEVICE)
    seed = torch.arange(8, dtype=torch.int64, device=DEVICE) * 7919
    pos = torch.arange(6, dtype=torch.int64, device=DEVICE) + 100
    col = torch.tensor(1, dtype=torch.int32, device=DEVICE) if is_drafting else None

    def new_cache(vocab_size):
        if not is_drafting:
            return None
        return torch.zeros(
            8, num_cols, vocab_size, dtype=logits.dtype, device=logits.device
        )

    full_cache = new_cache(tp_size * width)
    expected = gumbel_sample(
        logits,
        idx_mapping,
        temperature,
        seed,
        pos,
        apply_temperature=True,
        is_drafting=is_drafting,
        logits_cache=full_cache,
        logits_cache_col=col,
        use_fp64=use_fp64,
    )
    caches = [new_cache(width) for _ in range(tp_size)]
    sampled = _run_on_all_ranks(
        monkeypatch,
        tp_size,
        lambda rank: shard_gumbel_sample(
            logits[:, rank * width : (rank + 1) * width].contiguous(),
            idx_mapping,
            temperature,
            seed,
            pos,
            VocabShard(rank * width, width),
            is_drafting=is_drafting,
            use_fp64=use_fp64,
            logits_cache=caches[rank],
            logits_cache_col=col,
        ),
    )

    for tokens in sampled:
        torch.testing.assert_close(tokens, expected, rtol=0, atol=0)
    if full_cache is not None:
        torch.testing.assert_close(torch.cat(caches, -1), full_cache, rtol=0, atol=0)


@pytest.mark.parametrize("tp_size", [2, 4])
def test_rejection_sample_matches_full_vocab(monkeypatch, tp_size):
    torch.manual_seed(0)
    num_reqs, num_steps, vocab_size = 48, 4, 20480
    num_logits = num_reqs * (num_steps + 1)
    width = vocab_size // tp_size

    idx_mapping = torch.randperm(64)[:num_reqs].to(torch.int32).to(DEVICE)
    expanded_idx_mapping = idx_mapping.repeat_interleave(num_steps + 1)
    local_pos = torch.arange(num_steps + 1, dtype=torch.int32).repeat(num_reqs)
    local_pos = local_pos.to(DEVICE)
    cu_num_logits = torch.arange(num_reqs + 1, dtype=torch.int32, device=DEVICE)
    cu_num_logits *= num_steps + 1
    pos = torch.arange(num_logits, dtype=torch.int64, device=DEVICE)
    seed = torch.arange(64, dtype=torch.int64, device=DEVICE) * 104729
    # A third of the requests are greedy.
    temperature = torch.tensor([0.0, 1.0, 0.7], device=DEVICE).repeat(22)[:64]
    draft_temperature = torch.where(temperature > 0, temperature * 1.25, temperature)

    target = torch.randn(num_logits, vocab_size, device=DEVICE) * 3
    cache = DraftLogitsCache(
        64, num_steps, vocab_size, dtype=torch.float32, fill=0.0, device=DEVICE
    )
    draft_sampled = torch.zeros(num_logits, dtype=torch.int64, device=DEVICE)
    for step in range(num_steps):
        rows = torch.arange(step, num_logits, num_steps + 1, device=DEVICE)
        reqs = expanded_idx_mapping[rows].long()
        noise = torch.randn(num_reqs, vocab_size, device=DEVICE)
        cache.values[reqs, step] = target[rows] + noise
        probs = (cache.values[reqs, step] / 2).softmax(-1)
        draft_sampled[rows + 1] = torch.multinomial(probs, 1).squeeze(1)
        # Make the greedy drafts match the target often.
        greedy = temperature[reqs] == 0
        matches = greedy & (torch.arange(num_reqs, device=DEVICE) % 2 == 0)
        draft_sampled[rows[matches] + 1] = target[rows[matches]].argmax(-1)
    draft_sampled[7 * (num_steps + 1) + 3] = -1  # A placeholder draft.

    scale = temperature[expanded_idx_mapping.long()]
    target = target / torch.where(scale > 0, scale, 1.0).unsqueeze(1)
    args = (cu_num_logits, pos, idx_mapping, expanded_idx_mapping, local_pos)
    expected, expected_num = rejection_sample(
        target,
        cache,
        draft_sampled,
        *args,
        temperature,
        seed,
        num_steps,
        draft_temperature=draft_temperature,
    )

    def run(rank):
        columns = slice(rank * width, (rank + 1) * width)
        return shard_rejection_sample(
            target[:, columns].contiguous(),
            cache.values[..., columns].contiguous(),
            draft_sampled,
            *args,
            temperature,
            draft_temperature,
            seed,
            num_steps,
            VocabShard(rank * width, width),
        )

    results = _run_on_all_ranks(monkeypatch, tp_size, run)

    # Both outcomes occur, so the comparison covers accepts and resamples.
    assert (expected_num == 1).any() and (expected_num > 2).any()
    valid = torch.arange(num_steps + 1, device=DEVICE) < expected_num.unsqueeze(1)
    for sampled, num_sampled in results:
        torch.testing.assert_close(num_sampled, expected_num, rtol=0, atol=0)
        torch.testing.assert_close(sampled[valid], expected[valid], rtol=0, atol=0)
