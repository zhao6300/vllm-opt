# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stage attention DP row planning: each rank keeps only its requests' rows,
the all-gather of every rank's rows maps back to the batch order, CUDA graph
steps hold a row count that depends on the token count alone, and on the last
stage each rank drafts its own requests and pads its replay batch like the
others."""

import numpy as np
import pytest
import torch

from vllm.config import CompilationConfig, CUDAGraphMode, SchedulerConfig, VllmConfig
from vllm.models.deepseek_v41.common.attention_dp import (
    AttentionDP,
    cudagraph_num_tokens,
    graph_local_len,
    graph_num_tokens,
    plan_requests,
    plan_rows,
)
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers

PAD = -1
TP = 4
MAX_GRAPH_TOKENS = 32
# The plan's indices go to the device through pinned staging buffers.
requires_cuda = pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="needs pinned host memory"
)


def _gather(plans: list[tuple[np.ndarray, np.ndarray, int]]) -> np.ndarray:
    """The rank-major all-gather of every rank's rows, as batch row ids."""
    return np.concatenate([row_idx for row_idx, _, _ in plans])


@pytest.mark.parametrize(
    "shards,query_lens,num_padded,local_len",
    [
        # Decodes first, then a prefill: shard rows are not contiguous.
        ([1, 0, 1, 0], [1, 1, 5, 3], 10, None),
        # Every token on one shard: the others hold padding only.
        ([2, 2], [4, 1], 5, None),
        ([0, 1, 2, 3], [1, 1, 1, 1], 4, None),
        # A graph step: every rank holds more rows than its largest shard.
        ([1, 0, 1, 0], [1, 1, 5, 3], 12, 8),
    ],
)
def test_gathered_rows_rebuild_the_batch(shards, query_lens, num_padded, local_len):
    shards_np, lens_np = np.array(shards), np.array(query_lens)
    num_tokens = int(lens_np.sum())
    batch_shard = np.repeat(shards_np, lens_np)
    plans = [
        plan_rows(shards_np, lens_np, num_padded, TP, r, local_len) for r in range(TP)
    ]
    expected_len = local_len or max(np.bincount(batch_shard, minlength=TP).max(), 1)
    for rank, (row_idx, inv_idx, num_local) in enumerate(plans):
        assert row_idx.size == expected_len
        assert num_local == int((batch_shard == rank).sum())
        # A rank's real rows are its own requests' tokens, in batch order.
        assert np.array_equal(row_idx[:num_local], np.flatnonzero(batch_shard == rank))
        # Every rank derives the same inverse map, padding rows included.
        assert np.array_equal(inv_idx, plans[0][1])
        assert inv_idx.size == num_padded and inv_idx.max() < TP * expected_len
    inv_idx = plans[0][1]
    assert np.array_equal(_gather(plans)[inv_idx[:num_tokens]], np.arange(num_tokens))


def test_plan_rejects_a_shard_above_the_graph_rows():
    with pytest.raises(RuntimeError, match="CUDA graph"):
        plan_rows(np.array([0, 0]), np.array([3, 3]), 8, TP, 0, local_len=5)


@pytest.mark.parametrize("unit", [1, 2, 3])
def test_graph_rows_are_whole_units_within_the_batch(unit):
    for num_reqs in range(1, 40):
        num_tokens = num_reqs * unit
        local_len = graph_local_len(num_tokens, TP, unit)
        assert local_len % unit == 0 and local_len <= num_tokens
        # The ranks' rows hold the whole batch.
        assert TP * local_len >= num_tokens


@pytest.mark.parametrize("unit", [1, 2, 3])
def test_padded_dispatch_holds_the_largest_shard(unit):
    """Every graph at or above the dispatch size has rows for the shard, so the
    graph shape never depends on how requests spread over shards."""
    for num_reqs in range(1, 24):
        for max_reqs in range(1, num_reqs + 1):
            tokens = graph_num_tokens(max_reqs * unit, num_reqs * unit, TP)
            for graph_reqs in range(-(-tokens // unit), 3 * num_reqs + 2):
                assert graph_local_len(graph_reqs * unit, TP, unit) >= max_reqs * unit


def test_cudagraph_num_tokens():
    def dispatch(shards, lens, num_tokens):
        return cudagraph_num_tokens(shards, lens, num_tokens, TP, MAX_GRAPH_TOKENS)

    # Balanced shards fit the batch's own graph.
    assert dispatch([0, 1, 2, 3] * 2, [1] * 8, 8) == 8
    # Five of eight decodes on one shard need a graph of 16 tokens.
    assert dispatch([0, 0, 0, 0, 0, 1, 2, 3], [1] * 8, 8) == 16
    # No graph holds a shard of 30 tokens at 4 ranks.
    assert dispatch([0, 1], [30, 1], 31) is None
    # Dummy batches and steps without graphs keep their size.
    assert dispatch([None, None], [4, 4], 8) == 8
    assert cudagraph_num_tokens([0, 0], [8, 8], 16, TP, 0) == 16


def _vllm_config(cudagraph_mode: CUDAGraphMode) -> VllmConfig:
    config = VllmConfig(
        scheduler_config=SchedulerConfig(
            max_num_seqs=16,
            max_num_batched_tokens=64,
            max_model_len=64,
            is_encoder_decoder=False,
        ),
        compilation_config=CompilationConfig(
            max_cudagraph_capture_size=MAX_GRAPH_TOKENS
        ),
    )
    # The runner stores the mode it resolved for the attention backends.
    config.compilation_config.cudagraph_mode = cudagraph_mode
    return config


def _attention_dp(
    tp_rank: int, cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE
) -> AttentionDP:
    return AttentionDP(_vllm_config(cudagraph_mode), TP, tp_rank, device="cuda")


def _batch(
    query_lens: list[int], num_padded_reqs: int | None = None, num_padded: int = 0
) -> InputBatch:
    """A batch of requests of `query_lens` tokens with `num_padded` padding
    tokens, numbered by position (100 + row) and request state (10 + i)."""
    buffers = InputBuffers(16, 64, torch.device("cuda"))
    num_tokens = sum(query_lens)
    batch = InputBatch.make_dummy(
        len(query_lens), num_tokens + num_padded, buffers, is_padding=False
    )
    lens = np.array(query_lens, dtype=np.int32)
    num_reqs = len(lens)
    batch.num_scheduled_tokens = lens
    batch.num_tokens = num_tokens
    batch.query_start_loc_np[1 : num_reqs + 1] = np.cumsum(lens)
    batch.query_start_loc_np[num_reqs + 1 :] = num_tokens
    batch.query_start_loc.copy_(torch.from_numpy(batch.query_start_loc_np))
    batch.positions.copy_(torch.arange(num_tokens + num_padded) + 100)
    batch.seq_lens[:num_reqs].copy_(torch.from_numpy(lens + 7))
    batch.seq_lens_cpu_upper_bound[:num_reqs] = torch.from_numpy(lens + 7)
    batch.idx_mapping.copy_(torch.arange(num_reqs) + 10)
    batch.idx_mapping_np = np.arange(num_reqs) + 10
    batch.is_prefilling_np[:] = lens > 2
    if num_padded_reqs is not None:
        batch.num_reqs_after_padding = num_padded_reqs
    return batch


def _tables(num_reqs: int) -> tuple[torch.Tensor, ...]:
    return (torch.arange(num_reqs, device="cuda").view(-1, 1).int() + 1,)


def _slots(num_tokens: int) -> torch.Tensor:
    return torch.arange(num_tokens, device="cuda").view(1, -1) + 1000


@requires_cuda
def test_eager_sub_batch_holds_its_requests_rows_and_slots():
    batch = _batch([1, 1, 5, 3])
    slot_mappings = _slots(10)
    attention_dp = _attention_dp(0, CUDAGraphMode.NONE)

    sub, tables, slots = attention_dp.prepare(
        batch, [1, 0, 1, 0], _tables(4), slot_mappings, PAD, CUDAGraphMode.NONE
    )

    # Rank 0 owns requests 1 and 3: batch rows 1 and 7-9; rank 1 holds 6.
    rows = [1, 7, 8, 9]
    assert sub.req_ids == [batch.req_ids[1], batch.req_ids[3]]
    assert sub.query_start_loc_np.tolist() == [0, 1, 4]
    assert sub.query_start_loc.tolist() == [0, 1, 4]
    assert sub.idx_mapping.tolist() == [11, 13]
    assert sub.seq_lens.tolist() == [8, 10]
    assert sub.is_prefilling_np.tolist() == [False, True]
    assert (sub.num_tokens, sub.num_tokens_after_padding) == (4, 6)
    assert sub.positions[:4].tolist() == [100 + r for r in rows]
    assert sub.is_padding.tolist() == [False] * 4 + [True] * 2
    assert tables[0].tolist() == [[2], [4]]
    expected = [1000 + r for r in rows] + [PAD] * 2
    assert slots[0].tolist() == expected
    # The batch buffer (the runner's per-layer slot views) now agrees.
    assert slot_mappings[0].tolist() == expected + [PAD] * 4
    step = attention_dp.begin(10)
    assert step.row_idx[:4].tolist() == rows
    # The plan stays for a forward of the same batch.
    assert attention_dp.begin(10) is step


@requires_cuda
def test_full_decode_graph_sub_batch_has_the_graphs_shape():
    """8 decodes of 2 tokens in a graph of 8 requests: each rank holds 3
    requests' worth of rows (graph_local_len), whatever it attends."""
    batch = _batch([2] * 8, num_padded_reqs=8)
    attention_dp = _attention_dp(0)

    sub, tables, slots = attention_dp.prepare(
        batch,
        [0, 1, 2, 3, 0, 1, 2, 3],
        _tables(8),
        _slots(16),
        PAD,
        CUDAGraphMode.FULL,
    )

    assert graph_local_len(16, TP, 2) == 6
    assert (sub.num_reqs, sub.num_reqs_after_padding) == (2, 3)
    assert sub.num_tokens_after_padding == 6
    assert sub.query_start_loc.tolist() == [0, 2, 4, 4]
    assert sub.seq_lens.tolist() == [9, 9, 0]
    assert sub.seq_lens_cpu_upper_bound.tolist() == [9, 9, 0]
    assert tables[0].tolist() == [[1], [5], [0]]
    assert slots[0].tolist() == [1000, 1001, 1008, 1009, PAD, PAD]
    # A FULL replay runs no forward to take a plan.
    assert attention_dp.next_step is None


@requires_cuda
def test_rank_without_requests_attends_a_stand_in():
    batch = _batch([2] * 4, num_padded_reqs=4)
    attention_dp = _attention_dp(0)

    sub, tables, slots = attention_dp.prepare(
        batch, [1, 2, 3, 1], _tables(4), _slots(8), PAD, CUDAGraphMode.FULL
    )

    # One decode's worth of padding rows, with no context and no KV slots.
    assert sub.num_reqs == 1 and sub.num_tokens == 2
    assert sub.query_start_loc_np.tolist()[:2] == [0, 2]
    assert sub.seq_lens.tolist()[0] == 2
    assert not sub.is_prefilling_np.any()
    assert sub.num_computed_tokens_np.tolist() == [0]
    assert tables[0][0].tolist() == [0]
    assert bool(sub.is_padding.all())
    assert set(slots[0].tolist()) == {PAD}


@requires_cuda
def test_capture_and_replay_share_the_graphs_buffers():
    """A FULL graph reads the sub-batch's device fields at capture-time
    addresses; the replay's plan must refill the same ones, at the same shape."""
    attention_dp = _attention_dp(1)
    capture = _batch([2] * 8, num_padded_reqs=8)
    captured, captured_tables, _ = attention_dp.prepare(
        capture,
        [None] * 8,
        _tables(8),
        _slots(16),
        PAD,
        CUDAGraphMode.NONE,
        for_capture=True,
    )
    capture_step = attention_dp.begin(16)
    replayed, replayed_tables, _ = attention_dp.prepare(
        _batch([2] * 8, num_padded_reqs=8),
        [1, 1, 0, 2, 3, 1, 2, 0],
        _tables(8),
        _slots(16),
        PAD,
        CUDAGraphMode.FULL,
    )

    # The capture holds every graph row as uniform decodes.
    assert captured.query_start_loc_np.tolist() == [0, 2, 4, 6]
    for name in ("num_reqs_after_padding", "num_tokens_after_padding"):
        assert getattr(captured, name) == getattr(replayed, name)
    for name in ("query_start_loc", "seq_lens", "positions", "is_padding"):
        assert getattr(captured, name).data_ptr() == getattr(replayed, name).data_ptr()
    assert captured_tables[0].data_ptr() == replayed_tables[0].data_ptr()
    assert capture_step.row_idx.data_ptr() == attention_dp._row_idx.data_ptr()
    # Rank 1 attends requests 0, 1 and 5: all of the graph's rows.
    assert replayed.query_start_loc.tolist() == [0, 2, 4, 6]
    assert capture_step.row_idx.tolist() == [0, 1, 2, 3, 10, 11]


@requires_cuda
def test_dummy_batch_outside_graphs_runs_replicated():
    """Dummy requests carry no KV, so each rank sizes its rows for a shard
    holding the whole step (memory profiling)."""
    batch = _batch([20, 20])
    attention_dp = _attention_dp(2)

    sub, _, _ = attention_dp.prepare(
        batch, [None, None], (), _slots(40), PAD, CUDAGraphMode.NONE
    )

    assert sub is batch
    step = attention_dp.begin(40)
    assert step.row_idx.tolist() == step.inv_idx.tolist() == list(range(40))
    assert step.query_start_loc is not None


@requires_cuda
def test_unplanned_forward_runs_replicated():
    """Profile runs build no attention metadata, so no step is planned."""
    step = _attention_dp(1).begin(5)
    assert step.row_idx.tolist() == list(range(5))
    assert step.query_start_loc is None


@pytest.mark.parametrize("shards", [[1, 0, 1, 3, 0, 1], [2], [0, 0, 0]])
def test_gathered_drafts_rebuild_the_batch(shards):
    """Each rank drafts its requests in batch order, padded to the largest
    shard's count; the rank-major gather indexed by req_inv is batch order."""
    shards_np = np.array(shards)
    req_inv, max_local_reqs = plan_requests(shards_np, TP)
    assert max_local_reqs == np.bincount(shards_np, minlength=TP).max()
    gathered = np.full(TP * max_local_reqs, -1)
    for rank in range(TP):
        local = np.flatnonzero(shards_np == rank)
        start = rank * max_local_reqs
        gathered[start : start + local.size] = local
    assert np.array_equal(gathered[req_inv], np.arange(len(shards)))


def _plan_eager(tp_rank: int, shards: list[int], query_lens: list[int]):
    attention_dp = _attention_dp(tp_rank, CUDAGraphMode.NONE)
    batch = _batch(query_lens)
    num_reqs, num_tokens = len(query_lens), sum(query_lens)
    sub, _, _ = attention_dp.prepare(
        batch, shards, _tables(num_reqs), _slots(num_tokens), PAD, CUDAGraphMode.NONE
    )
    return attention_dp, batch, sub


@requires_cuda
def test_replay_batch_pads_to_the_largest_shard():
    """Every rank's replay layers run as many rows (the MoE gathers across
    ranks), and each keeps its own requests' kept rows."""
    # Kept rows of the whole batch: decodes keep 1, prefills their window (8).
    kept_full = np.array([1, 1, 8, 8, 1])
    attention_dp, _, _ = _plan_eager(0, [1, 0, 1, 0, 1], [1, 1, 30, 20, 1])
    kept_lens, num_padded = attention_dp.replay_rows(kept_full)
    assert kept_lens.tolist() == [1, 8]
    # Shard 1 keeps 1 + 8 + 1 rows.
    assert num_padded == 10
    standin_dp, _, _ = _plan_eager(2, [1, 0, 1, 0, 1], [1, 1, 30, 20, 1])
    kept_lens, num_padded = standin_dp.replay_rows(kept_full)
    # A rank without requests replays its stand-in's padding row.
    assert kept_lens.tolist() == [1]
    assert num_padded == 10


@requires_cuda
def test_draft_view_holds_this_ranks_requests():
    attention_dp, batch, sub = _plan_eager(1, [1, 0, 1, 0], [1, 1, 5, 3])
    hidden = torch.arange(10, device="cuda").view(10, 1).float()
    block_tables = (torch.zeros(4, 1, dtype=torch.int32, device="cuda"),)

    view = attention_dp.draft_view(
        4,
        hidden,
        [hidden + 100],
        torch.tensor([1, 2, 3, 4], device="cuda"),
        torch.tensor([0, 0, 1, 2], device="cuda"),
        block_tables,
    )

    assert view is not None and view.input_batch is sub
    # Rank 1 owns requests 0 and 2: batch rows 0 and 2-6, padded to rank 0's 4+.
    rows = [0, 2, 3, 4, 5, 6]
    assert view.hidden_states[:6, 0].tolist() == rows
    assert view.aux_hidden_states is not None
    assert view.aux_hidden_states[0][:6, 0].tolist() == [100 + r for r in rows]
    assert view.num_sampled.tolist() == [1, 3]
    assert view.num_rejected.tolist() == [0, 1]
    # Every rank drafts as many requests: the largest shard's.
    assert view.dp_sync_state.num_reqs == 2
    # The speculator reads the requests' block tables in sub-batch order.
    assert block_tables[0][:2, 0].tolist() == [1, 3]
    # A dummy batch, not planned, drafts as is.
    assert attention_dp.draft_view(5, hidden, None, hidden, hidden, ()) is None


@requires_cuda
def test_draft_view_of_a_rank_without_requests_is_a_stand_in():
    attention_dp, _, sub = _plan_eager(3, [1, 0, 1, 0], [1, 1, 5, 3])
    hidden = torch.zeros(10, 1, device="cuda")
    counts = torch.tensor([4, 4, 4, 4], device="cuda")

    view = attention_dp.draft_view(4, hidden, None, counts, counts, ())

    assert view is not None and view.input_batch.num_reqs == 1
    # One sampled token and none rejected: its context stays in its rows.
    assert view.num_sampled.tolist() == [1]
    assert view.num_rejected.tolist() == [0]


@requires_cuda
def test_block_table_buffers_follow_the_runners_tables():
    """Memory profiling plans with a smaller KV cache, then the runner builds
    wider block tables: the sub-batch's tables must take their width."""
    attention_dp = _attention_dp(0, CUDAGraphMode.NONE)
    for width in (2, 5):
        tables = (torch.ones(4, width, dtype=torch.int32, device="cuda"),)
        _, sub_tables, _ = attention_dp.prepare(
            _batch([1, 1, 5, 3]),
            [1, 0, 1, 0],
            tables,
            _slots(10),
            PAD,
            CUDAGraphMode.NONE,
        )
        assert sub_tables[0].shape[1] == width
        dst = (torch.zeros(4, width, dtype=torch.int32, device="cuda"),)
        hidden = torch.zeros(10, 1, device="cuda")
        counts = torch.zeros(4, dtype=torch.int32, device="cuda")
        attention_dp.draft_view(4, hidden, None, counts, counts, dst)
        assert dst[0][:2].tolist() == [[1] * width] * 2
