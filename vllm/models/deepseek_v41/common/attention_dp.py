# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stage attention DP (`ParallelConfig.attention_dp_pp_ranks`).

On such a pipeline stage every TP rank runs attention with unsharded weights on
the requests of its own shard (`Request.attn_shard`) and keeps KV only for
them, while the rest of the layer runs the sequence-parallel path: each rank
holds `local_len` rows (its tokens, padded to a length every rank agrees on)
and the MoE exchanges them with all-gather / reduce-scatter. Rows are picked
by index rather than as contiguous chunks, because a request's tokens must
stay on its shard's rank.

Eager steps pad to the largest shard. CUDA graph steps of `T` tokens hold
`graph_local_len(T)` rows, so a graph's shapes depend on `T` alone; a step
whose largest shard holds more takes a bigger graph (`cudagraph_num_tokens`).
Every index the graphs read lives in a persistent buffer.

On the last stage the speculator drafts each rank's requests alone, as on a
DP rank (`draft_view`): its batch is the rank's sub-batch, padded to the
largest shard's requests, and the drafts are gathered back to batch order.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np
import torch

from vllm.config import CUDAGraphMode, VllmConfig
from vllm.distributed import (
    get_pp_group,
    get_tensor_model_parallel_rank,
    tensor_model_parallel_all_gather,
)
from vllm.distributed.parallel_state import in_single_pp_stage
from vllm.models.common.ops.sequence_parallel import sp_all_gather
from vllm.utils.math_utils import cdiv
from vllm.v1.worker.gpu.buffer_utils import UvaBufferPool
from vllm.v1.worker.gpu.dp_utils import DPSyncState
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.model_states.interface import DraftView

# A graph step holds this many times a balanced shard's rows (numerator,
# denominator): headroom for uneven shards against MoE rows of padding.
GRAPH_SLACK = (5, 4)


def is_attention_dp_stage(vllm_config: VllmConfig) -> bool:
    parallel_config = vllm_config.parallel_config
    ranks = parallel_config.attention_dp_pp_ranks
    if not ranks:
        return False
    # The drafter is built and run in single_pp_stage() on the last stage.
    if in_single_pp_stage():
        return parallel_config.pipeline_parallel_size - 1 in ranks
    return get_pp_group().rank_in_group in ranks


def gather_rows(
    x: torch.Tensor, compute: Callable[[torch.Tensor], torch.Tensor]
) -> torch.Tensor:
    """`compute(x)` for an op whose TP ranks must see the same rows (a
    vocab-parallel embedding or head): every rank's `x`, all of one row count,
    is gathered, computed on, and this rank's rows of the result returned."""
    rows = x.shape[0]
    out = compute(tensor_model_parallel_all_gather(x, 0))
    start = get_tensor_model_parallel_rank() * rows
    return out[start : start + rows]


def graph_local_len(num_tokens: int, tp_size: int, unit: int = 1) -> int:
    """The rows each rank holds in a CUDA graph of `num_tokens` tokens, whole
    `unit`s of rows (a uniform decode graph's query length)."""
    num, den = GRAPH_SLACK
    units = num_tokens // unit
    return unit * min(units, cdiv(num * units, den * tp_size))


def graph_num_tokens(max_local_tokens: int, num_tokens: int, tp_size: int) -> int:
    """The fewest tokens, at least `num_tokens`, whose graphs hold a shard of
    `max_local_tokens` (`graph_local_len` grows with the tokens)."""
    num, den = GRAPH_SLACK
    return max(num_tokens, cdiv(den * tp_size * max_local_tokens, num))


def cudagraph_num_tokens(
    shards: list[int | None],
    query_lens: list[int],
    num_tokens: int,
    tp_size: int,
    graph_max_tokens: int,
) -> int | None:
    """The tokens to pick a CUDA graph for a batch of `num_tokens` with, whose
    request i holds `query_lens[i]` tokens on shard `shards[i]`: at least the
    batch's, enough rows for its largest shard; None when no graph of at most
    `graph_max_tokens` has that many."""
    if not graph_max_tokens or None in shards:
        return num_tokens
    counts = np.bincount(np.array(shards), weights=query_lens, minlength=tp_size)
    tokens = graph_num_tokens(int(counts.max()), num_tokens, tp_size)
    return tokens if tokens <= graph_max_tokens else None


@dataclass
class AttnDPStep:
    """How one forward's batch rows map to this rank's rows."""

    # [local_len] the batch rows this rank holds; padding rows repeat row 0.
    row_idx: torch.Tensor
    # [num_tokens] each batch row's index into the rank-major all-gather of
    # every rank's local rows.
    inv_idx: torch.Tensor
    # [local_len] this rank's padding rows.
    is_padding: torch.Tensor
    # The whole batch's query_start_loc, for the Engram hash; None when the
    # step was not prepared by the model state (profile runs).
    query_start_loc: torch.Tensor | None

    @property
    def num_tokens(self) -> int:
        return self.inv_idx.shape[0]

    def shard(self, x: torch.Tensor) -> torch.Tensor:
        return x.index_select(0, self.row_idx)

    def gather(self, x: torch.Tensor) -> torch.Tensor:
        return sp_all_gather(x).index_select(0, self.inv_idx)

    def local_padding(self, is_padding: torch.Tensor | None) -> torch.Tensor:
        """This rank's rows of the batch's padding mask, with its own pad rows."""
        if is_padding is None:
            return self.is_padding
        return self.shard(is_padding) | self.is_padding


def plan_rows(
    shards: np.ndarray,
    query_lens: np.ndarray,
    num_tokens_padded: int,
    tp_size: int,
    tp_rank: int,
    local_len: int | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """`(row_idx, inv_idx, num_local_tokens)` of a batch whose request i holds
    `query_lens[i]` rows and belongs to shard `shards[i]`; see AttnDPStep.
    `local_len` defaults to the largest shard's tokens."""
    token_shard = np.repeat(shards, query_lens)
    counts = np.bincount(token_shard, minlength=tp_size)
    max_local = int(counts.max())
    if local_len is None:
        local_len = max(max_local, 1)
    elif max_local > local_len:
        raise RuntimeError(
            f"Attention DP: a shard holds {max_local} of the step's tokens, more "
            f"than the {local_len} rows its CUDA graph has."
        )
    starts = np.cumsum(counts) - counts
    order = np.argsort(token_shard, kind="stable")
    pos_in_shard = np.arange(order.size) - np.repeat(starts, counts)
    inv_idx = np.zeros(num_tokens_padded, dtype=np.int64)
    inv_idx[order] = token_shard[order] * local_len + pos_in_shard
    num_local = int(counts[tp_rank])
    row_idx = np.zeros(local_len, dtype=np.int64)
    row_idx[:num_local] = order[starts[tp_rank] : starts[tp_rank] + num_local]
    return row_idx, inv_idx, num_local


def plan_requests(shards: np.ndarray, tp_size: int) -> tuple[np.ndarray, int]:
    """`(req_inv, max_local_reqs)` of a batch whose request i belongs to shard
    `shards[i]`: each request's index into the rank-major all-gather of every
    rank's requests, each rank's padded to `max_local_reqs`."""
    counts = np.bincount(shards, minlength=tp_size)
    max_local_reqs = max(int(counts.max()), 1)
    order = np.argsort(shards, kind="stable")
    pos = np.empty(shards.size, dtype=np.int64)
    pos[order] = np.arange(shards.size) - np.repeat(np.cumsum(counts) - counts, counts)
    return shards * max_local_reqs + pos, max_local_reqs


@dataclass
class StepPlan:
    """The requests of the batch `AttentionDP.prepare` planned last."""

    # [num_reqs] each batch request's shard.
    shards: np.ndarray
    # The batch requests this rank attends; a stand-in (row 0) when it has none.
    req_idx: np.ndarray
    standin: bool
    # The largest shard's requests.
    max_local_reqs: int
    sub_batch: InputBatch


class AttentionDP:
    """Plans each forward of an attention-DP stage: the model state's plan for
    the coming eager forward (`next_step`) and the running forward's (`step`),
    and the requests of the batch last planned (`plan`)."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        tp_size: int,
        tp_rank: int,
        device: torch.device | str | None = None,
    ) -> None:
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.compilation_config = vllm_config.compilation_config
        self.next_step: AttnDPStep | None = None
        self.step: AttnDPStep | None = None
        # None for dummy batches, which run alike on every rank.
        self.plan: StepPlan | None = None

        max_reqs = vllm_config.scheduler_config.max_num_seqs
        max_tokens = max(
            vllm_config.scheduler_config.max_num_batched_tokens, self.graph_max_tokens
        )

        def buffer(size: int, dtype: torch.dtype) -> torch.Tensor:
            return torch.zeros(size, dtype=dtype, device=device)

        self._arange = torch.arange(max_tokens, dtype=torch.int64, device=device)
        # The step's indices and padding, and the sub-batch's device fields:
        # captured graphs read these addresses, each step refills them.
        self._row_idx = buffer(max_tokens, torch.int64)
        self._inv_idx = buffer(max_tokens, torch.int64)
        self._local_padding = buffer(max_tokens, torch.bool)
        self._positions = buffer(max_tokens, torch.int64)
        self._input_ids = buffer(max_tokens, torch.int32)
        self._is_padding = buffer(max_tokens, torch.bool)
        self._req_idx = buffer(max_reqs, torch.int64)
        self._req_inv = buffer(max_reqs, torch.int64)
        self._num_sampled = torch.ones(1, dtype=torch.int32, device=device)
        self._num_rejected = torch.zeros(1, dtype=torch.int32, device=device)
        self._idx_mapping = buffer(max_reqs, torch.int64)
        self._seq_lens = buffer(max_reqs, torch.int32)
        self._query_start_loc = buffer(max_reqs + 1, torch.int32)
        self._block_tables: list[torch.Tensor] = []
        self._index_staging = UvaBufferPool(2 * max_tokens + 2 * max_reqs, torch.int64)
        self._query_start_loc_staging = UvaBufferPool(max_reqs + 1, torch.int32)
        self._seq_lens_staging = UvaBufferPool(max_reqs, torch.int32)

    @property
    def graph_max_tokens(self) -> int:
        """The most tokens a CUDA graph holds; 0 without CUDA graphs."""
        config = self.compilation_config
        if config.cudagraph_mode in (None, CUDAGraphMode.NONE):
            return 0
        prefill_sizes = config.prefill_cudagraph_capture_token_sizes or []
        return max([config.max_cudagraph_capture_size or 0, *prefill_sizes])

    def cudagraph_num_tokens(
        self, shards: list[int | None], query_lens: list[int], num_tokens: int
    ) -> int | None:
        return cudagraph_num_tokens(
            shards, query_lens, num_tokens, self.tp_size, self.graph_max_tokens
        )

    def begin(self, num_tokens: int) -> AttnDPStep:
        """Take the planned step, or the replicated one when none matches.
        The plan stays: a graph capture's warmup and capture share it."""
        step = self.next_step
        if step is None or step.num_tokens != num_tokens:
            step = self._replicated(num_tokens, None)
        self.step = step
        return step

    def _replicated(
        self, num_tokens: int, query_start_loc: torch.Tensor | None
    ) -> AttnDPStep:
        """Every rank holds every row: dummy batches outside CUDA graphs, which
        carry no KV, so each rank sizes its activations for a shard holding the
        whole step."""
        rows = self._arange[:num_tokens]
        self._row_idx[:num_tokens].copy_(rows)
        self._inv_idx[:num_tokens].copy_(rows)
        self._local_padding[:num_tokens].zero_()
        return AttnDPStep(
            self._row_idx[:num_tokens],
            self._inv_idx[:num_tokens],
            self._local_padding[:num_tokens],
            query_start_loc,
        )

    def prepare(
        self,
        input_batch: InputBatch,
        shards: list[int | None],
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        pad_slot_id: int,
        cudagraph_mode: CUDAGraphMode,
        for_capture: bool = False,
    ) -> tuple[InputBatch, tuple[torch.Tensor, ...], torch.Tensor]:
        """Plan the forward of `input_batch`, whose request i belongs to shard
        `shards[i]` (None: a dummy request), and return this rank's sub-batch
        with its block tables and slot mappings. The batch's slot mappings
        buffer is rewritten in place to the sub-batch's.

        A graph step holds `graph_local_len` rows; a FULL graph's sub-batch
        holds requests up to the batch's padded count, of one `unit` each for a
        uniform decode graph. A rank holding no request attends padding rows as
        a request of one `unit`, so its attention runs on valid metadata."""
        num_reqs = input_batch.num_reqs
        num_padded = input_batch.num_reqs_after_padding
        num_tokens = input_batch.num_tokens_after_padding
        query_start_loc = input_batch.query_start_loc[: num_reqs + 1]
        is_dummy = None in shards
        in_graph = cudagraph_mode != CUDAGraphMode.NONE or (
            is_dummy and num_tokens <= self.graph_max_tokens
        )
        self.plan = None
        if is_dummy and not in_graph:
            self.next_step = self._replicated(num_tokens, query_start_loc)
            return input_batch, block_tables, slot_mappings
        full_graph = cudagraph_mode == CUDAGraphMode.FULL or (is_dummy and for_capture)
        unit = 1
        if full_graph and num_tokens % num_padded == 0:
            unit = num_tokens // num_padded
        local_len = (
            graph_local_len(num_tokens, self.tp_size, unit) if in_graph else None
        )

        seq_lens: np.ndarray | None = None
        req_inv = np.zeros(0, dtype=np.int64)
        max_local_reqs = 0
        if is_dummy:
            # A graph capture: every rank holds the graph's rows, spread over
            # as many requests as the step it replays.
            assert local_len is not None
            row_idx, inv_idx = np.arange(local_len), np.arange(num_tokens)
            num_local = local_len
            num_padded_reqs = min(num_padded, local_len // unit)
            req_idx = np.arange(min(num_reqs, num_padded_reqs))
            base, extra = divmod(local_len, req_idx.size)
            query_lens = np.full(req_idx.size, base, dtype=np.int32)
            query_lens[:extra] += 1
            seq_lens = query_lens
        else:
            all_query_lens = np.diff(input_batch.query_start_loc_np[: num_reqs + 1])
            row_idx, inv_idx, num_local = plan_rows(
                np.array(shards),
                all_query_lens,
                num_tokens,
                self.tp_size,
                self.tp_rank,
                local_len,
            )
            shards_np = np.array(shards)
            req_idx = np.flatnonzero(shards_np == self.tp_rank)
            req_inv, max_local_reqs = plan_requests(shards_np, self.tp_size)
            query_lens = all_query_lens[req_idx]
            if req_idx.size == 0:
                req_idx = np.zeros(1, np.int64)
                query_lens = np.full(1, unit, np.int32)
                seq_lens = query_lens
            num_padded_reqs = req_idx.size
            if full_graph:
                assert local_len is not None
                num_padded_reqs = min(num_padded, local_len // unit)
        local_len = row_idx.size

        staged = self._index_staging.copy_to_uva(
            np.concatenate([row_idx, inv_idx, req_idx, req_inv])
        )
        rows = self._row_idx[:local_len]
        rows.copy_(staged[:local_len], non_blocking=True)
        self._inv_idx[:num_tokens].copy_(
            staged[local_len : local_len + num_tokens], non_blocking=True
        )
        num_sub_reqs = req_idx.size
        sub_req_idx = self._req_idx[:num_sub_reqs]
        req_end = local_len + num_tokens + num_sub_reqs
        sub_req_idx.copy_(staged[local_len + num_tokens : req_end], non_blocking=True)
        self._req_inv[: req_inv.size].copy_(staged[req_end:], non_blocking=True)
        local_padding = self._local_padding[:local_len]
        torch.ge(self._arange[:local_len], num_local, out=local_padding)
        step = AttnDPStep(
            rows, self._inv_idx[:num_tokens], local_padding, query_start_loc
        )
        # A FULL graph replay runs no forward to take the step; a PIECEWISE one
        # captured on first use does.
        self.next_step = None if cudagraph_mode == CUDAGraphMode.FULL else step

        local_slots = slot_mappings.index_select(1, rows)
        local_slots.masked_fill_(local_padding, pad_slot_id)
        slot_mappings[:, :local_len].copy_(local_slots)
        slot_mappings[:, local_len:].fill_(pad_slot_id)

        if [(t.shape[1], t.dtype) for t in self._block_tables] != [
            (t.shape[1], t.dtype) for t in block_tables
        ]:
            # Sized from the runner's tables, which memory profiling builds
            # for a smaller KV cache before the real ones (and their graphs).
            self._block_tables = [
                table.new_zeros((self._req_idx.shape[0], table.shape[1]))
                for table in block_tables
            ]
        # Dummy and stand-in requests read the null block.
        num_selected = 0 if seq_lens is not None else num_sub_reqs
        for table, buf in zip(block_tables, self._block_tables):
            torch.index_select(
                table, 0, sub_req_idx[:num_selected], out=buf[:num_selected]
            )
            buf[num_selected:num_padded_reqs].zero_()
        sub_seq_lens = self._seq_lens[:num_padded_reqs]
        if seq_lens is None:
            torch.index_select(
                input_batch.seq_lens,
                0,
                sub_req_idx,
                out=sub_seq_lens[:num_sub_reqs],
            )
            sub_seq_lens[num_sub_reqs:].zero_()
            seq_lens_cpu = input_batch.seq_lens_cpu_upper_bound[
                torch.from_numpy(req_idx)
            ].numpy()
        else:
            seq_lens_cpu = seq_lens
            self._seq_lens_staging.copy_to_gpu(
                np.pad(seq_lens, (0, num_padded_reqs - seq_lens.size)),
                out=sub_seq_lens,
            )

        sub_batch = self._sub_batch(
            input_batch,
            req_idx,
            query_lens,
            num_padded_reqs,
            seq_lens_cpu,
            local_len,
            standin=seq_lens is not None and not is_dummy,
        )
        if not is_dummy:
            self.plan = StepPlan(
                shards_np,
                req_idx,
                seq_lens is not None,
                max_local_reqs,
                sub_batch,
            )
        return (
            sub_batch,
            tuple(buf[:num_padded_reqs] for buf in self._block_tables),
            slot_mappings[:, :local_len],
        )

    def draft_view(
        self,
        num_reqs: int,
        hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        input_block_tables: Sequence[torch.Tensor],
    ) -> DraftView | None:
        """The speculator's inputs for this rank's requests of the planned batch
        of `num_reqs` requests, as on a DP rank: its sub-batch, the target's
        hidden state rows of its tokens, and its requests' counts. Its block
        tables are copied into `input_block_tables`, where the speculator reads
        them. None for a batch not planned (dummy batches), which every rank
        drafts alike.

        A rank without requests drafts its stand-in, which writes no KV (its
        block table row is the null block's) and whose drafts are dropped."""
        plan = self.plan
        if plan is None or plan.shards.size != num_reqs:
            return None
        sub = plan.sub_batch
        rows = self._row_idx[: sub.num_tokens_after_padding]
        num_local = 0 if plan.standin else plan.req_idx.size
        if plan.standin:
            num_sampled, num_rejected = self._num_sampled, self._num_rejected
        else:
            req_idx = self._req_idx[:num_local]
            num_sampled = num_sampled.index_select(0, req_idx)
            num_rejected = num_rejected.index_select(0, req_idx)
        for dst, src in zip(input_block_tables, self._block_tables):
            dst[: sub.num_reqs].copy_(src[: sub.num_reqs])
        max_local_reqs = plan.max_local_reqs
        req_inv = self._req_inv[:num_reqs]

        def gather(drafts: torch.Tensor) -> torch.Tensor:
            local = drafts.new_full((max_local_reqs, *drafts.shape[1:]), -1)
            local[:num_local].copy_(drafts[:num_local])
            return tensor_model_parallel_all_gather(local, 0).index_select(0, req_inv)

        return DraftView(
            sub,
            hidden_states.index_select(0, rows),
            None
            if aux_hidden_states is None
            else [x.index_select(0, rows) for x in aux_hidden_states],
            num_sampled,
            num_rejected,
            DPSyncState(
                num_tokens_across_dp=torch.tensor([max_local_reqs], dtype=torch.int32),
                uniform_token_count=None,
                max_query_len=None,
                eager=False,
                num_reqs=max_local_reqs,
            ),
            gather,
        )

    def replay_rows(self, kept_lens: np.ndarray) -> tuple[np.ndarray, int]:
        """This rank's entries of the planned batch's per-request `kept_lens`
        (the stand-in keeps its rows), and the rows every rank's replay batch
        pads to: the largest shard's."""
        plan = self.plan
        assert plan is not None
        per_shard = np.bincount(plan.shards, weights=kept_lens, minlength=self.tp_size)
        num_padded = max(int(per_shard.max()), 1)
        if plan.standin:
            return plan.sub_batch.num_scheduled_tokens.copy(), num_padded
        return kept_lens[plan.req_idx], num_padded

    def _sub_batch(
        self,
        input_batch: InputBatch,
        req_idx: np.ndarray,
        query_lens: np.ndarray,
        num_padded_reqs: int,
        seq_lens_cpu: np.ndarray,
        local_len: int,
        standin: bool,
    ) -> InputBatch:
        """The sub-`InputBatch` of requests `req_idx`, of `query_lens` tokens
        each, padded to `num_padded_reqs` requests, whose tokens sit at the
        planned `local_len` batch rows. A stand-in request (a rank holding none)
        is no prefill and has no context. Like a microbatch's, the sub-batch
        describes the forward only: its sampling fields are carried over and
        must not be read."""
        assert input_batch.pcp is None and input_batch.dcp_local_seq_lens is None
        num_reqs = req_idx.size
        rows = self._row_idx[:local_len]
        num_tokens = int(query_lens.sum())
        query_start_loc_np = np.full(num_padded_reqs + 1, num_tokens, dtype=np.int32)
        query_start_loc_np[0] = 0
        np.cumsum(query_lens, out=query_start_loc_np[1 : num_reqs + 1])
        query_start_loc = self._query_start_loc[: num_padded_reqs + 1]
        self._query_start_loc_staging.copy_to_gpu(
            query_start_loc_np, out=query_start_loc
        )
        seq_lens_cpu_upper_bound = np.zeros(num_padded_reqs, dtype=np.int32)
        seq_lens_cpu_upper_bound[:num_reqs] = seq_lens_cpu

        def select(x: np.ndarray) -> np.ndarray:
            return np.zeros_like(x[req_idx]) if standin else x[req_idx]

        def select_optional(x: np.ndarray | None) -> np.ndarray | None:
            return None if x is None else select(x)

        is_prefilling_np = select(input_batch.is_prefilling_np)
        sub_req_idx = self._req_idx[:num_reqs]
        idx_mapping = self._idx_mapping[:num_reqs]
        torch.index_select(input_batch.idx_mapping, 0, sub_req_idx, out=idx_mapping)
        positions = self._positions[:local_len]
        torch.index_select(input_batch.positions, 0, rows, out=positions)
        input_ids = self._input_ids[:local_len]
        torch.index_select(input_batch.input_ids, 0, rows, out=input_ids)
        is_padding = self._is_padding[:local_len]
        torch.index_select(input_batch.is_padding, 0, rows, out=is_padding)
        is_padding |= self._local_padding[:local_len]
        return replace(
            input_batch,
            req_ids=[input_batch.req_ids[i] for i in req_idx],
            num_reqs=num_reqs,
            num_reqs_after_padding=num_padded_reqs,
            idx_mapping=idx_mapping,
            idx_mapping_np=input_batch.idx_mapping_np[req_idx],
            num_scheduled_tokens=query_lens,
            num_tokens=num_tokens,
            num_tokens_after_padding=local_len,
            query_start_loc=query_start_loc,
            query_start_loc_np=query_start_loc_np,
            seq_lens=self._seq_lens[:num_padded_reqs],
            seq_lens_cpu_upper_bound=torch.from_numpy(seq_lens_cpu_upper_bound),
            num_computed_tokens_np=select(input_batch.num_computed_tokens_np),
            prefill_len_np=select(input_batch.prefill_len_np),
            num_computed_prefill_tokens_np=select(
                input_batch.num_computed_prefill_tokens_np
            ),
            is_prefilling_np=is_prefilling_np,
            has_prefill=bool(is_prefilling_np.any()),
            input_ids=input_ids,
            positions=positions,
            is_padding=is_padding,
            prompt_lens=None
            if input_batch.prompt_lens is None
            else input_batch.prompt_lens.index_select(0, sub_req_idx),
            max_seq_len_np=select_optional(input_batch.max_seq_len_np),
            max_query_len=max(int(query_lens.max(initial=0)), 1),
            prefill_runs_as_decode_np=select_optional(
                input_batch.prefill_runs_as_decode_np
            ),
            fast_prefill=None,
        )
