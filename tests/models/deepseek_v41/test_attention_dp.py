# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stage attention DP row planning: each rank keeps only its requests' rows,
and the all-gather of every rank's rows maps back to the batch order."""

import numpy as np
import pytest
import torch

from vllm.models.deepseek_v41.common.attention_dp import AttentionDP, plan_rows
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers

PAD = -1
# The plan's indices go to the device through pinned staging buffers.
requires_cuda = pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="needs pinned host memory"
)


@pytest.mark.parametrize(
    "shards,query_lens,num_padded",
    [
        # Decodes first, then a prefill: shard rows are not contiguous.
        ([1, 0, 1, 0], [1, 1, 5, 3], 10),
        # Every token on one shard: the others hold padding only.
        ([2, 2], [4, 1], 5),
        ([0, 1, 2, 3], [1, 1, 1, 1], 4),
    ],
)
def test_gathered_rows_rebuild_the_batch(shards, query_lens, num_padded):
    tp_size = 4
    shards_np = np.array(shards)
    lens_np = np.array(query_lens)
    num_tokens = int(lens_np.sum())
    batch_shard = np.repeat(shards_np, lens_np)
    plans = [plan_rows(shards_np, lens_np, num_padded, tp_size, r) for r in range(4)]
    gathered = np.concatenate([row_idx for row_idx, _, _ in plans])
    for rank, (row_idx, inv_idx, num_local) in enumerate(plans):
        assert row_idx.size == max(np.bincount(batch_shard, minlength=4).max(), 1)
        assert num_local == int((batch_shard == rank).sum())
        # A rank's real rows are its own requests' tokens, in batch order.
        assert np.array_equal(row_idx[:num_local], np.flatnonzero(batch_shard == rank))
        # Every rank derives the same inverse map.
        assert np.array_equal(inv_idx, plans[0][1])
    assert np.array_equal(gathered[plans[0][1][:num_tokens]], np.arange(num_tokens))


def _batch(num_tokens: int, query_lens: list[int]) -> InputBatch:
    buffers = InputBuffers(8, 64, torch.device("cuda"))
    batch = InputBatch.make_dummy(
        len(query_lens), sum(query_lens), buffers, is_padding=False
    )
    # make_dummy spreads tokens evenly; set the lengths under test.
    lens = np.array(query_lens, dtype=np.int32)
    batch.num_scheduled_tokens = lens
    batch.query_start_loc_np[1 : len(lens) + 1] = np.cumsum(lens)
    batch.query_start_loc.copy_(torch.from_numpy(batch.query_start_loc_np))
    batch.positions.copy_(torch.arange(num_tokens) + 100)
    return batch


@requires_cuda
def test_rank_sub_batch_holds_its_requests_rows_and_slots():
    query_lens = [1, 1, 5, 3]
    batch = _batch(10, query_lens)
    slot_mappings = torch.arange(20, device="cuda").view(2, 10) + 1000
    block_tables = (torch.arange(4, device="cuda").view(4, 1),)
    attention_dp = AttentionDP(tp_size=2, tp_rank=0, max_num_tokens=64)

    sub, sub_tables, sub_slots = attention_dp.prepare(
        batch, [1, 0, 1, 0], block_tables, slot_mappings, PAD
    )

    # Rank 0 owns requests 1 and 3: batch rows 1 and 7-9; rank 1 holds 6.
    rows = [1, 7, 8, 9]
    assert sub.req_ids == [batch.req_ids[1], batch.req_ids[3]]
    assert sub.query_start_loc_np.tolist() == [0, 1, 4]
    assert sub.query_start_loc.tolist() == [0, 1, 4]
    assert (sub.num_tokens, sub.num_tokens_after_padding) == (4, 6)
    assert sub.positions[:4].tolist() == [100 + r for r in rows]
    assert sub.is_padding.tolist() == [False] * 4 + [True] * 2
    assert sub_tables[0].tolist() == [[1], [3]]
    for group in range(2):
        expected = [1000 + 10 * group + r for r in rows] + [PAD] * 2
        assert sub_slots[group].tolist() == expected
        # The batch buffer (the runner's per-layer slot views) now agrees.
        assert slot_mappings[group].tolist() == expected + [PAD] * 4
    step = attention_dp.begin(10, torch.device("cuda"))
    assert step.num_reqs == 2
    assert step.row_idx[:4].tolist() == rows


@requires_cuda
def test_dummy_batch_runs_replicated_on_every_rank():
    """Dummy requests carry no KV, so each rank sizes its rows for a shard
    holding the whole step."""
    batch = _batch(6, [3, 3])
    slot_mappings = torch.full((1, 6), PAD, device="cuda")
    attention_dp = AttentionDP(tp_size=4, tp_rank=2, max_num_tokens=64)

    sub, _, _ = attention_dp.prepare(batch, [None, None], (), slot_mappings, PAD)

    assert sub is batch
    step = attention_dp.begin(6, torch.device("cuda"))
    assert step.row_idx.tolist() == step.inv_idx.tolist() == list(range(6))
    assert step.query_start_loc is not None


@requires_cuda
def test_unplanned_forward_runs_replicated():
    """Profile runs build no attention metadata, so no step is planned."""
    attention_dp = AttentionDP(tp_size=4, tp_rank=1, max_num_tokens=64)
    step = attention_dp.begin(5, torch.device("cuda"))
    assert step.row_idx.tolist() == list(range(5))
    assert step.query_start_loc is None
