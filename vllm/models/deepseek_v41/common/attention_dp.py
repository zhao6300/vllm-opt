# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stage attention DP (`ParallelConfig.attention_dp_pp_ranks`).

On such a pipeline stage every TP rank runs attention with unsharded weights on
the requests of its own shard (`Request.attn_shard`) and keeps KV only for
them, while the rest of the layer runs the sequence-parallel path: each rank
holds `local_len` rows (its tokens, padded to the stage's largest shard) and
the MoE exchanges them with all-gather / reduce-scatter. Rows are picked by
index rather than as contiguous chunks, because a request's tokens must stay
on its shard's rank.
"""

from dataclasses import dataclass, replace

import numpy as np
import torch

from vllm.config import VllmConfig
from vllm.distributed import get_pp_group
from vllm.models.common.ops.sequence_parallel import sp_all_gather
from vllm.v1.worker.gpu.buffer_utils import UvaBufferPool
from vllm.v1.worker.gpu.input_batch import InputBatch


def is_attention_dp_stage(vllm_config: VllmConfig) -> bool:
    ranks = vllm_config.parallel_config.attention_dp_pp_ranks
    return bool(ranks) and get_pp_group().rank_in_group in ranks


@dataclass
class AttnDPStep:
    """How one forward's batch rows map to this rank's rows."""

    # [local_len] the batch rows this rank holds; padding rows repeat row 0.
    row_idx: torch.Tensor
    # [num_tokens] each batch row's index into the rank-major all-gather of
    # every rank's local rows.
    inv_idx: torch.Tensor
    # [local_len] this rank's padding rows; None when there are none.
    is_padding: torch.Tensor | None
    # The whole batch's query_start_loc, for the Engram hash; None when the
    # step was not prepared by the model state (profile runs).
    query_start_loc: torch.Tensor | None
    # Requests this rank attends; 0 runs attention without metadata.
    num_reqs: int

    @property
    def num_tokens(self) -> int:
        return self.inv_idx.shape[0]

    @classmethod
    def replicated(
        cls, num_tokens: int, device: torch.device, query_start_loc=None
    ) -> "AttnDPStep":
        """Every rank holds every row: dummy batches, which carry no KV, so
        each rank sizes its activations for a shard holding the whole step."""
        rows = torch.arange(num_tokens, dtype=torch.int64, device=device)
        return cls(rows, rows, None, query_start_loc, -1)

    def shard(self, x: torch.Tensor) -> torch.Tensor:
        return x.index_select(0, self.row_idx)

    def gather(self, x: torch.Tensor) -> torch.Tensor:
        return sp_all_gather(x).index_select(0, self.inv_idx)

    def local_padding(self, is_padding: torch.Tensor | None) -> torch.Tensor | None:
        """This rank's rows of the batch's padding mask, with its own pad rows."""
        if is_padding is None:
            return self.is_padding
        local = self.shard(is_padding)
        return local if self.is_padding is None else local | self.is_padding


def plan_rows(
    shards: np.ndarray,
    query_lens: np.ndarray,
    num_tokens_padded: int,
    tp_size: int,
    tp_rank: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """`(row_idx, inv_idx, num_local_tokens)` of a batch whose request i holds
    `query_lens[i]` rows and belongs to shard `shards[i]`; see AttnDPStep."""
    token_shard = np.repeat(shards, query_lens)
    counts = np.bincount(token_shard, minlength=tp_size)
    local_len = max(int(counts.max()), 1)
    starts = np.cumsum(counts) - counts
    order = np.argsort(token_shard, kind="stable")
    pos_in_shard = np.arange(order.size) - np.repeat(starts, counts)
    inv_idx = np.zeros(num_tokens_padded, dtype=np.int64)
    inv_idx[order] = token_shard[order] * local_len + pos_in_shard
    num_local = int(counts[tp_rank])
    row_idx = np.zeros(local_len, dtype=np.int64)
    row_idx[:num_local] = order[starts[tp_rank] : starts[tp_rank] + num_local]
    return row_idx, inv_idx, num_local


class AttentionDP:
    """The model state's plan for the coming forward (`next_step`) and the
    running forward's (`step`)."""

    def __init__(self, tp_size: int, tp_rank: int, max_num_tokens: int) -> None:
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.next_step: AttnDPStep | None = None
        self.step: AttnDPStep | None = None
        self._staging = UvaBufferPool(2 * max_num_tokens, torch.int64)
        self._query_start_loc_staging = UvaBufferPool(max_num_tokens + 1, torch.int32)

    def begin(self, num_tokens: int, device: torch.device) -> AttnDPStep:
        """Take the planned step, or the replicated one when none matches."""
        step, self.next_step = self.next_step, None
        if step is None or step.num_tokens != num_tokens:
            step = AttnDPStep.replicated(num_tokens, device)
        self.step = step
        return step

    def prepare(
        self,
        input_batch: InputBatch,
        shards: list[int | None],
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        pad_slot_id: int,
    ) -> tuple[InputBatch, tuple[torch.Tensor, ...], torch.Tensor]:
        """Plan the forward of `input_batch`, whose request i belongs to shard
        `shards[i]` (None: a dummy request), and return this rank's sub-batch
        with its block tables and slot mappings. The batch's slot mappings
        buffer is rewritten in place to the sub-batch's."""
        num_reqs = input_batch.num_reqs
        device = input_batch.positions.device
        if None in shards:
            self.next_step = AttnDPStep.replicated(
                input_batch.num_tokens_after_padding,
                device,
                input_batch.query_start_loc[: num_reqs + 1],
            )
            return input_batch, block_tables, slot_mappings

        query_lens = np.diff(input_batch.query_start_loc_np[: num_reqs + 1])
        shards_np = np.array(shards, dtype=np.int64)
        row_idx_np, inv_idx_np, num_local = plan_rows(
            shards_np,
            query_lens,
            input_batch.num_tokens_after_padding,
            self.tp_size,
            self.tp_rank,
        )
        req_idx_np = np.flatnonzero(shards_np == self.tp_rank)
        local_len = row_idx_np.size
        indices = self._staging.copy_to_gpu(
            np.concatenate([row_idx_np, inv_idx_np, req_idx_np])
        )
        row_idx, inv_idx, req_idx = indices.split(
            [local_len, inv_idx_np.size, req_idx_np.size]
        )
        is_padding = None
        if num_local < local_len:
            is_padding = torch.arange(local_len, device=device) >= num_local
        self.next_step = AttnDPStep(
            row_idx,
            inv_idx,
            is_padding,
            input_batch.query_start_loc[: num_reqs + 1],
            req_idx_np.size,
        )

        local_slots = slot_mappings.index_select(1, row_idx)
        if is_padding is not None:
            local_slots.masked_fill_(is_padding, pad_slot_id)
        slot_mappings[:, :local_len].copy_(local_slots)
        slot_mappings[:, local_len:].fill_(pad_slot_id)
        sub_batch = select_requests(
            input_batch,
            req_idx_np,
            req_idx,
            query_lens[req_idx_np],
            row_idx,
            num_local,
            self._query_start_loc_staging,
        )
        if is_padding is not None:
            sub_batch.is_padding = sub_batch.is_padding | is_padding
        return (
            sub_batch,
            tuple(table.index_select(0, req_idx) for table in block_tables),
            slot_mappings[:, :local_len],
        )


def select_requests(
    input_batch: InputBatch,
    req_idx_np: np.ndarray,
    req_idx: torch.Tensor,
    query_lens: np.ndarray,
    row_idx: torch.Tensor,
    num_tokens: int,
    query_start_loc_staging: UvaBufferPool,
) -> InputBatch:
    """The sub-`InputBatch` of requests `req_idx`, of `query_lens` tokens each,
    whose tokens sit at batch rows `row_idx` (padded past `num_tokens`). Like a
    microbatch's, it describes the forward only: its sampling fields are carried
    over and must not be read."""
    assert input_batch.pcp is None and input_batch.dcp_local_seq_lens is None
    query_start_loc_np = np.zeros(req_idx_np.size + 1, dtype=np.int32)
    np.cumsum(query_lens, out=query_start_loc_np[1:])
    cpu_req_idx = torch.from_numpy(req_idx_np)

    def select_np(x: np.ndarray | None) -> np.ndarray | None:
        return None if x is None else x[req_idx_np]

    is_prefilling_np = input_batch.is_prefilling_np[req_idx_np]
    return replace(
        input_batch,
        req_ids=[input_batch.req_ids[i] for i in req_idx_np],
        num_reqs=req_idx_np.size,
        num_reqs_after_padding=req_idx_np.size,
        idx_mapping=input_batch.idx_mapping.index_select(0, req_idx),
        idx_mapping_np=input_batch.idx_mapping_np[req_idx_np],
        num_scheduled_tokens=query_lens,
        num_tokens=num_tokens,
        num_tokens_after_padding=row_idx.shape[0],
        query_start_loc=query_start_loc_staging.copy_to_gpu(query_start_loc_np),
        query_start_loc_np=query_start_loc_np,
        seq_lens=input_batch.seq_lens.index_select(0, req_idx),
        seq_lens_cpu_upper_bound=input_batch.seq_lens_cpu_upper_bound[cpu_req_idx],
        num_computed_tokens_np=input_batch.num_computed_tokens_np[req_idx_np],
        prefill_len_np=input_batch.prefill_len_np[req_idx_np],
        num_computed_prefill_tokens_np=input_batch.num_computed_prefill_tokens_np[
            req_idx_np
        ],
        is_prefilling_np=is_prefilling_np,
        has_prefill=bool(is_prefilling_np.any()),
        input_ids=input_batch.input_ids.index_select(0, row_idx),
        positions=input_batch.positions.index_select(0, row_idx),
        is_padding=input_batch.is_padding.index_select(0, row_idx),
        prompt_lens=None
        if input_batch.prompt_lens is None
        else input_batch.prompt_lens.index_select(0, req_idx),
        max_seq_len_np=select_np(input_batch.max_seq_len_np),
        max_query_len=max(int(query_lens.max(initial=0)), 1),
        prefill_runs_as_decode_np=select_np(input_batch.prefill_runs_as_decode_np),
        fast_prefill=None,
    )
