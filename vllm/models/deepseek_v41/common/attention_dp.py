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
"""

from dataclasses import dataclass, replace

import numpy as np
import torch

from vllm.config import CUDAGraphMode, VllmConfig
from vllm.distributed import get_pp_group
from vllm.models.common.ops.sequence_parallel import sp_all_gather
from vllm.utils.math_utils import cdiv
from vllm.v1.worker.gpu.buffer_utils import UvaBufferPool
from vllm.v1.worker.gpu.input_batch import InputBatch

# A graph step holds this many times a balanced shard's rows (numerator,
# denominator): headroom for uneven shards against MoE rows of padding.
GRAPH_SLACK = (5, 4)


def is_attention_dp_stage(vllm_config: VllmConfig) -> bool:
    ranks = vllm_config.parallel_config.attention_dp_pp_ranks
    return bool(ranks) and get_pp_group().rank_in_group in ranks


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


class AttentionDP:
    """Plans each forward of an attention-DP stage: the model state's plan for
    the coming eager forward (`next_step`) and the running forward's (`step`)."""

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
        self._idx_mapping = buffer(max_reqs, torch.int64)
        self._seq_lens = buffer(max_reqs, torch.int32)
        self._query_start_loc = buffer(max_reqs + 1, torch.int32)
        self._block_tables: list[torch.Tensor] = []
        self._index_staging = UvaBufferPool(2 * max_tokens + max_reqs, torch.int64)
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
            req_idx = np.flatnonzero(np.array(shards) == self.tp_rank)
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
            np.concatenate([row_idx, inv_idx, req_idx])
        )
        rows = self._row_idx[:local_len]
        rows.copy_(staged[:local_len], non_blocking=True)
        self._inv_idx[:num_tokens].copy_(
            staged[local_len : local_len + num_tokens], non_blocking=True
        )
        num_sub_reqs = req_idx.size
        sub_req_idx = self._req_idx[:num_sub_reqs]
        sub_req_idx.copy_(staged[local_len + num_tokens :], non_blocking=True)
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

        if not self._block_tables:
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
        return (
            sub_batch,
            tuple(buf[:num_padded_reqs] for buf in self._block_tables),
            slot_mappings[:, :local_len],
        )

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
