# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Vocabulary-sharded sampling and verification (VLLM_VOCAB_SHARDED_SAMPLING).

A TP LM head computes each rank's own columns of the vocabulary. Every rank
processes every row over its columns, and the ranks all-gather a few values per
row and block instead of the logits. Gumbel noise is keyed by token id, so the
largest draw of all shards is the draw over the full vocabulary. Verification
combines the shards' partial logsumexps in the same way; its sums run in another
order than on full logits, so they can differ in the last bits.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn

import vllm.envs as envs
from vllm.distributed.parallel_state import get_tp_group
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.triton_utils import tl, tldevice, triton
from vllm.v1.worker.gpu.input_batch import InputBatch, get_num_sampled_and_rejected
from vllm.v1.worker.gpu.sample.batch_shard import all_gather_dim0, get_tp_pynccl_comm
from vllm.v1.worker.gpu.sample.gumbel import (
    _gumbel_combine_kernel,
    gumbel_noised_argmax,
    spec_step_seed,
    tl_rand32,
)
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import gather_draft_sampled
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
    _compute_global_logsumexp,
    _compute_global_target_argmax,
    _compute_local_logits_stats_kernel,
    _insert_resampled_kernel,
    _is_bonus_logit,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.sched.output import GrammarOutput

logger = init_logger(__name__)

_GUMBEL_BLOCK_SIZE = 1024
_STATS_BLOCK_SIZE = 8192


@dataclass(frozen=True, slots=True)
class VocabShard:
    """The columns of the vocabulary that this TP rank's LM head computes."""

    start: int
    width: int


def plain_vocab_shard(model: nn.Module, vocab_size: int) -> VocabShard | None:
    """This rank's shard of the LM head of `model`, or None unless the TP ranks
    hold equal, unpadded slices of the vocabulary in rank order."""
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None:
        lm_head = getattr(getattr(model, "language_model", None), "lm_head", None)
    indices = getattr(lm_head, "shard_indices", None)
    tp_size = get_tp_group().world_size
    if (
        lm_head is None
        or indices is None
        or lm_head.tp_size != tp_size
        or vocab_size % tp_size
    ):
        return None
    width = vocab_size // tp_size
    start = lm_head.tp_rank * width
    if (
        lm_head.num_embeddings_per_partition != width
        or indices.num_org_elements != width
        or indices.num_elements_padded != width
        or indices.org_vocab_start_index != start
    ):
        return None
    return VocabShard(start, width)


def vocab_sharded_sampling_shard(
    vllm_config: "VllmConfig", target_model: nn.Module
) -> VocabShard | None:
    """The shard that sampling runs on, or None to keep it on full-vocabulary
    logits. Decided from the config and the model, so every TP rank agrees."""
    if not envs.VLLM_VOCAB_SHARDED_SAMPLING:
        return None
    model_config = vllm_config.model_config
    spec_config = vllm_config.speculative_config
    blockers = {
        "tensor_parallel_size is 1": get_tp_group().world_size == 1,
        "the platform is not CUDA": not current_platform.is_cuda(),
        "PyNCCL is unavailable": get_tp_pynccl_comm() is None,
        "the model has no compute_logits_local": not hasattr(
            target_model, "compute_logits_local"
        ),
        "watermarking is enabled": vllm_config.watermark_config is not None,
        "return_sampling_mask is set": model_config.return_sampling_mask,
        "VLLM_COMPUTE_NANS_IN_LOGITS is set": envs.VLLM_COMPUTE_NANS_IN_LOGITS,
        "prefill_context_parallel_size is above 1": (
            vllm_config.parallel_config.prefill_context_parallel_size > 1
        ),
        "the rejection sample method is not 'standard'": (
            spec_config is not None
            and spec_config.rejection_sample_method != "standard"
        ),
    }
    reasons = [reason for reason, blocked in blockers.items() if blocked]
    shard = None
    if not reasons:
        shard = plain_vocab_shard(target_model, model_config.get_vocab_size())
        if shard is None:
            reasons = ["the LM head is not split into equal vocabulary slices"]
    if reasons:
        logger.warning_once(
            "VLLM_VOCAB_SHARDED_SAMPLING is off: %s.", "; ".join(reasons)
        )
    return shard


def _gather_shard_blocks(*blocks: torch.Tensor) -> list[torch.Tensor]:
    """Concatenate every TP rank's [num_rows, num_blocks] tensors along the block
    dimension, in rank (vocabulary) order, with one all-gather."""
    num_rows, num_blocks = blocks[0].shape
    # Token ids are exact in fp64.
    packed = torch.stack([block.double() for block in blocks], dim=-1)
    gathered = all_gather_dim0(packed).view(
        get_tp_group().world_size, num_rows, num_blocks, len(blocks)
    )
    gathered = gathered.transpose(0, 1).reshape(num_rows, -1, len(blocks))
    return [
        gathered[..., i].to(block.dtype).contiguous() for i, block in enumerate(blocks)
    ]


def _gather_shard_winners(
    tokens: torch.Tensor, values: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """All-gather one local winner per row from every TP rank."""
    num_rows = tokens.shape[0]
    tp_size = get_tp_group().world_size
    packed = torch.stack([tokens.double(), values.double()], dim=-1)
    gathered = all_gather_dim0(packed).view(tp_size, num_rows, 2).permute(1, 0, 2)
    return (
        gathered[..., 0].to(torch.int64).contiguous(),
        gathered[..., 1].to(values.dtype).contiguous(),
    )


@triton.jit(do_not_specialize=["num_blocks"])
def _combine_local_blocks_kernel(
    out_values_ptr,
    out_tokens_ptr,
    values_ptr,
    values_stride,
    tokens_ptr,
    tokens_stride,
    num_blocks,
    PADDED_NUM_BLOCKS: tl.constexpr,
    NAN_FIRST: tl.constexpr,
):
    """Reduce one rank's block winners to one (value, token) per row."""
    row = tl.program_id(0).to(tl.int64)
    blocks = tl.arange(0, PADDED_NUM_BLOCKS)
    mask = blocks < num_blocks
    values = tl.load(
        values_ptr + row * values_stride + blocks,
        mask=mask,
        other=float("-inf"),
    )
    if NAN_FIRST:
        nan_block = tl.min(
            tl.where(values != values, blocks, PADDED_NUM_BLOCKS), axis=0
        )
        if nan_block < PADDED_NUM_BLOCKS:
            winner = nan_block
        else:
            maximum = tl.max(values, axis=0)
            winner = tl.min(
                tl.where(mask & (values == maximum), blocks, PADDED_NUM_BLOCKS),
                axis=0,
            )
    else:
        clean = tl.where(values != values, float("-inf"), values)
        maximum = tl.max(clean, axis=0)
        winner = tl.min(
            tl.where(mask & (clean == maximum), blocks, PADDED_NUM_BLOCKS),
            axis=0,
        )
    tl.store(
        out_values_ptr + row,
        tl.load(values_ptr + row * values_stride + winner),
    )
    tl.store(
        out_tokens_ptr + row,
        tl.load(tokens_ptr + row * tokens_stride + winner),
    )


@triton.jit(do_not_specialize=["num_blocks", "vocab_start"])
def _combine_local_stats_kernel(
    stats_ptr,
    stats_stride,
    target_argmax_ptr,
    target_argmax_stride,
    target_max_ptr,
    target_max_stride,
    target_sumexp_ptr,
    target_sumexp_stride,
    draft_max_ptr,
    draft_max_stride,
    draft_sumexp_ptr,
    draft_sumexp_stride,
    num_blocks,
    vocab_start,
    PADDED_NUM_BLOCKS: tl.constexpr,
):
    """Reduce one rank's per-block logits stats to one tuple per row."""
    row = tl.program_id(0).to(tl.int64)
    blocks = tl.arange(0, PADDED_NUM_BLOCKS)
    mask = blocks < num_blocks
    target_max = tl.load(
        target_max_ptr + row * target_max_stride + blocks,
        mask=mask,
        other=float("-inf"),
    )
    target_sumexp = tl.load(
        target_sumexp_ptr + row * target_sumexp_stride + blocks,
        mask=mask,
        other=0.0,
    )
    target_max_clean = tl.where(target_max != target_max, float("-inf"), target_max)
    win = tl.argmax(target_max_clean, axis=0)
    target_token = (
        tl.load(target_argmax_ptr + row * target_argmax_stride + win) + vocab_start
    )
    target_global_max = tl.max(target_max, axis=0)
    target_global_sum = tl.sum(
        tl.where(
            mask,
            target_sumexp * tl.exp(target_max - target_global_max),
            0.0,
        ),
        axis=0,
    )
    draft_max = tl.load(
        draft_max_ptr + row * draft_max_stride + blocks,
        mask=mask,
        other=float("-inf"),
    )
    draft_sumexp = tl.load(
        draft_sumexp_ptr + row * draft_sumexp_stride + blocks,
        mask=mask,
        other=0.0,
    )
    draft_global_max = tl.max(draft_max, axis=0)
    draft_global_sum = tl.sum(
        tl.where(
            mask,
            draft_sumexp * tl.exp(draft_max - draft_global_max),
            0.0,
        ),
        axis=0,
    )
    out = stats_ptr + row * stats_stride
    tl.store(out, target_global_max)
    tl.store(out + 1, target_global_sum)
    tl.store(out + 2, target_token.to(tl.float32))
    tl.store(out + 3, draft_global_max)
    tl.store(out + 4, draft_global_sum)


@triton.jit(do_not_specialize=["width", "vocab_start"])
def _shard_gumbel_kernel(
    # [num_rows, num_blocks]
    values_ptr,
    values_stride,
    # [num_rows, num_blocks]
    tokens_ptr,
    tokens_stride,
    # [num_rows, width]
    logits_ptr,
    logits_stride,
    # [num_rows, width]
    bias_ptr,
    bias_stride,
    # [num_rows]
    expanded_idx_mapping_ptr,
    # [max_num_reqs]
    seeds_ptr,
    # [num_rows]
    pos_ptr,
    # [max_num_reqs]
    temp_ptr,
    # [max_num_reqs, num_cols, width]
    logits_cache_ptr,
    logits_cache_stride_0,
    logits_cache_stride_1,
    logits_cache_col_ptr,
    width,
    vocab_start,
    BLOCK_SIZE: tl.constexpr,
    IS_DRAFTING: tl.constexpr,
    USE_FP64: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    block_idx = tl.program_id(1)
    block = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block < width
    logits = tl.load(
        logits_ptr + row * logits_stride + block, mask=mask, other=float("-inf")
    )
    if HAS_BIAS:
        bias = tl.load(bias_ptr + row * bias_stride + block, mask=mask, other=0.0)
        logits = (logits.to(tl.float32) + bias.to(tl.float32)).to(logits.dtype)
    req_state_idx = tl.load(expanded_idx_mapping_ptr + row).to(tl.int64)
    is_valid_req = req_state_idx >= 0
    temp = tl.load(temp_ptr + req_state_idx, mask=is_valid_req, other=0.0).to(
        tl.float32
    )
    seed = tl.load(seeds_ptr + req_state_idx, mask=is_valid_req, other=0)
    if logits_cache_ptr is not None:
        # As gumbel_block_argmax: cache before temperature, and give each
        # speculative step its own noise stream.
        col = tl.load(logits_cache_col_ptr)
        tl.store(
            logits_cache_ptr
            + req_state_idx * logits_cache_stride_0
            + col * logits_cache_stride_1
            + block,
            logits,
            mask=mask & is_valid_req,
        )
        seed = spec_step_seed(seed, col)
    value, idx = gumbel_noised_argmax(
        logits.to(tl.float32),
        block + vocab_start,
        mask,
        seed,
        tl.load(pos_ptr + row),
        temp,
        IS_DRAFTING=IS_DRAFTING,
        USE_FP64=USE_FP64,
    )
    tl.store(values_ptr + row * values_stride + block_idx, value)
    tl.store(
        tokens_ptr + row * tokens_stride + block_idx,
        vocab_start + block_idx * BLOCK_SIZE + idx,
    )


def _use_gumbel_fast_path() -> bool:
    """Combine local blocks before the TP gather only inside a captured graph.

    The extra kernel launch costs more than the smaller gather saves in eager
    calls, such as prefill sampling."""
    return (
        envs.VLLM_VOCAB_SHARDED_SAMPLING_OPT
        and torch.cuda.is_current_stream_capturing()
    )


def shard_gumbel_sample(
    logits: torch.Tensor,  # [num_rows, shard.width]
    expanded_idx_mapping: torch.Tensor,  # [num_rows]
    temperature: torch.Tensor,  # [max_num_reqs]
    seed: torch.Tensor,  # [max_num_reqs]
    pos: torch.Tensor,  # [num_rows]
    shard: VocabShard,
    *,
    is_drafting: bool,
    use_fp64: bool = False,
    # [max_num_reqs, num_cols, shard.width]
    logits_cache: torch.Tensor | None = None,
    logits_cache_col: torch.Tensor | None = None,  # scalar
    bias: torch.Tensor | None = None,  # [num_rows, shard.width]
) -> torch.Tensor:
    """`gumbel_sample` with `apply_temperature`, from this rank's vocabulary
    shard of the logits. Every TP rank calls it with the same rows and gets the
    same tokens."""
    expanded_idx_mapping = expanded_idx_mapping.contiguous()
    pos = pos.contiguous()
    num_rows, width = logits.shape
    assert width == shard.width and logits.stride(-1) == 1
    if bias is not None:
        assert bias.shape == logits.shape and bias.dtype == logits.dtype
        assert bias.stride(-1) == 1
    if logits_cache is not None:
        assert logits_cache.dtype == logits.dtype and logits_cache.size(-1) == width
        assert logits_cache_col is not None
        logits_cache_col = logits_cache_col.contiguous()
    num_blocks = triton.cdiv(width, _GUMBEL_BLOCK_SIZE)
    values = logits.new_empty(
        num_rows, num_blocks, dtype=torch.float64 if use_fp64 else torch.float32
    )
    tokens = logits.new_empty(num_rows, num_blocks, dtype=torch.int64)
    _shard_gumbel_kernel[(num_rows, num_blocks)](
        values,
        values.stride(0),
        tokens,
        tokens.stride(0),
        logits,
        logits.stride(0),
        bias,
        bias.stride(0) if bias is not None else 0,
        expanded_idx_mapping,
        seed,
        pos,
        temperature,
        logits_cache,
        logits_cache.stride(0) if logits_cache is not None else 0,
        logits_cache.stride(1) if logits_cache is not None else 0,
        logits_cache_col,
        width,
        shard.start,
        BLOCK_SIZE=_GUMBEL_BLOCK_SIZE,
        IS_DRAFTING=is_drafting,
        USE_FP64=use_fp64,
        HAS_BIAS=bias is not None,
    )
    if _use_gumbel_fast_path():
        local_values = logits.new_empty(num_rows, dtype=values.dtype)
        local_tokens = logits.new_empty(num_rows, dtype=torch.int64)
        _combine_local_blocks_kernel[(num_rows,)](
            local_values,
            local_tokens,
            values,
            values.stride(0),
            tokens,
            tokens.stride(0),
            num_blocks,
            PADDED_NUM_BLOCKS=triton.next_power_of_2(num_blocks),
            NAN_FIRST=True,
        )
        tokens, values = _gather_shard_winners(local_tokens, local_values)
    else:
        tokens, values = _gather_shard_blocks(tokens, values)
    sampled = tokens.new_empty(num_rows)
    _gumbel_combine_kernel[(num_rows,)](
        tokens,
        tokens.stride(0),
        values,
        values.stride(0),
        sampled,
        tokens.shape[1],
        PADDED_NUM_BLOCKS=triton.next_power_of_2(tokens.shape[1]),
    )
    return sampled


@triton.jit(do_not_specialize=["width", "vocab_start"])
def _ban_stop_tokens_kernel(
    # [num_rows, width]
    logits_ptr,
    logits_stride,
    # [num_rows]
    expanded_idx_mapping_ptr,
    pos_ptr,
    # [max_num_reqs]
    min_lens_ptr,
    num_stop_token_ids_ptr,
    # [max_num_reqs, BLOCK_SIZE]
    stop_token_ids_ptr,
    stop_token_ids_stride,
    width,
    vocab_start,
    BLOCK_SIZE: tl.constexpr,
):
    """The min_tokens ban of `_bias_kernel`, on this rank's columns."""
    row = tl.program_id(0).to(tl.int64)
    req_state_idx = tl.load(expanded_idx_mapping_ptr + row).to(tl.int64)
    num_ids = tl.load(num_stop_token_ids_ptr + req_state_idx)
    min_len = tl.load(min_lens_ptr + req_state_idx)
    if num_ids > 0 and tl.load(pos_ptr + row) + 1 < min_len:
        ids = tl.arange(0, BLOCK_SIZE)
        mask = ids < num_ids
        column = tl.load(
            stop_token_ids_ptr + req_state_idx * stop_token_ids_stride + ids,
            mask=mask,
            other=0,
        )
        column -= vocab_start
        mask &= (column >= 0) & (column < width)
        tl.store(logits_ptr + row * logits_stride + column, float("-inf"), mask=mask)


@triton.jit(
    do_not_specialize=[
        "num_logits",
        "width",
        "vocab_start",
        "token_logits_offset0",
        "token_logits_offset1",
    ]
)
def _token_logits_kernel(
    # [num_logits, out_stride]
    token_logits_ptr,
    token_logits_stride,
    token_logits_offset0,
    token_logits_offset1,
    # [num_logits, width]
    target_logits_ptr,
    target_logits_stride,
    # [max_num_reqs, num_steps, width]
    draft_logits_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    # [num_logits]
    draft_sampled_ptr,
    expanded_idx_mapping_ptr,
    expanded_local_pos_ptr,
    num_logits,
    width,
    vocab_start,
):
    """The target and draft logits of the draft token that follows each row,
    -inf where another shard holds it."""
    logit_idx = tl.program_id(0).to(tl.int64)
    token = tl.full((), -1, tl.int64)
    if not _is_bonus_logit(expanded_local_pos_ptr, logit_idx, num_logits):
        token = tl.load(draft_sampled_ptr + logit_idx + 1).to(tl.int64)
    column = token - vocab_start
    owned = (token >= 0) & (column >= 0) & (column < width)
    req_state_idx = tl.load(expanded_idx_mapping_ptr + logit_idx).to(tl.int64)
    step = tl.load(expanded_local_pos_ptr + logit_idx)
    target_logit = tl.load(
        target_logits_ptr + logit_idx * target_logits_stride + column,
        mask=owned,
        other=float("-inf"),
    )
    draft_logit = tl.load(
        draft_logits_ptr
        + req_state_idx * draft_logits_stride_0
        + step * draft_logits_stride_1
        + column,
        mask=owned,
        other=float("-inf"),
    )
    row_ptr = token_logits_ptr + logit_idx * token_logits_stride
    tl.store(row_ptr + token_logits_offset0, target_logit.to(tl.float32))
    tl.store(row_ptr + token_logits_offset1, draft_logit.to(tl.float32))


@triton.jit
def _shard_accept_kernel(
    # [num_reqs, num_steps + 1]
    sampled_ptr,
    sampled_stride,
    # [num_reqs]
    num_sampled_ptr,
    target_lse_ptr,
    draft_lse_ptr,
    # [num_logits, num_blocks], of all shards
    target_max_ptr,
    target_sumexp_ptr,
    target_argmax_ptr,
    draft_max_ptr,
    draft_sumexp_ptr,
    stats_stride,
    # [num_logits]
    target_token_logit_ptr,
    draft_token_logit_ptr,
    draft_sampled_ptr,
    # [num_reqs + 1]
    cu_num_logits_ptr,
    # [num_reqs]
    idx_mapping_ptr,
    # [max_num_reqs]
    temp_ptr,
    draft_temp_ptr,
    seed_ptr,
    # [num_logits]
    pos_ptr,
    num_blocks,
    PADDED_NUM_BLOCKS: tl.constexpr,
    APPLY_TARGET_TEMP: tl.constexpr,
):
    """The standard rejection loop of `_rejection_kernel`, from the statistics
    of all shards."""
    req_idx = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + req_idx).to(tl.int64)
    start_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)
    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1)
    seed = tl.load(seed_ptr + req_state_idx)
    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
    is_greedy = temp == 0.0
    draft_temp = tl.load(draft_temp_ptr + req_state_idx).to(tl.float32)

    accepted_length = tl.zeros((), tl.int64)
    target_lse = 0.0
    draft_lse = 0.0
    verifying = True
    for i in range(end_idx - start_idx - 1):
        logit_idx = start_idx + i
        draft_token = tl.load(draft_sampled_ptr + logit_idx + 1).to(tl.int64)
        is_valid_draft = draft_token >= 0
        draft_token = tl.maximum(0, draft_token)
        if not is_greedy:
            verifying &= is_valid_draft
        if verifying:
            output = draft_token
            if is_greedy:
                target_argmax = _compute_global_target_argmax(
                    target_max_ptr,
                    stats_stride,
                    target_argmax_ptr,
                    stats_stride,
                    logit_idx,
                    num_blocks,
                    PADDED_NUM_BLOCKS,
                )
                accepted = (target_argmax == draft_token) & is_valid_draft
                output = tl.where(accepted, draft_token, target_argmax)
            else:
                target_lse = _compute_global_logsumexp(
                    target_max_ptr,
                    stats_stride,
                    target_sumexp_ptr,
                    stats_stride,
                    logit_idx,
                    num_blocks,
                    PADDED_NUM_BLOCKS,
                )
                draft_lse = _compute_global_logsumexp(
                    draft_max_ptr,
                    stats_stride,
                    draft_sumexp_ptr,
                    stats_stride,
                    logit_idx,
                    num_blocks,
                    PADDED_NUM_BLOCKS,
                )
                u = tl_rand32(seed, tl.load(pos_ptr + logit_idx), includes_zero=False)
                target_logit = tl.load(target_token_logit_ptr + logit_idx)
                if APPLY_TARGET_TEMP:
                    target_logit = target_logit / temp
                target_logprob = target_logit - target_lse
                draft_logprob = (
                    tl.load(draft_token_logit_ptr + logit_idx) / draft_temp - draft_lse
                )
                accepted = target_logprob > tl.log(u) + draft_logprob
            verifying = accepted
            accepted_length += accepted
            tl.store(sampled_ptr + req_idx * sampled_stride + i, output)
    tl.store(num_sampled_ptr + req_idx, accepted_length)
    tl.store(target_lse_ptr + req_idx, target_lse)
    tl.store(draft_lse_ptr + req_idx, draft_lse)


@triton.jit(do_not_specialize=["width", "vocab_start"])
def _shard_resample_kernel(
    # [num_reqs, num_blocks]
    values_ptr,
    values_stride,
    tokens_ptr,
    tokens_stride,
    # [num_logits, width]
    target_logits_ptr,
    target_logits_stride,
    # [max_num_reqs, num_steps, width]
    draft_logits_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    # [num_reqs]
    target_lse_ptr,
    draft_lse_ptr,
    rejected_step_ptr,
    # [num_reqs + 1]
    cu_num_logits_ptr,
    # [num_logits]
    expanded_idx_mapping_ptr,
    draft_sampled_ptr,
    # [max_num_reqs]
    temp_ptr,
    draft_temp_ptr,
    seed_ptr,
    # [num_logits]
    pos_ptr,
    width,
    vocab_start,
    BLOCK_SIZE: tl.constexpr,
    USE_FP64: tl.constexpr,
    APPLY_TARGET_TEMP: tl.constexpr,
):
    """`_resample_kernel` over this rank's columns."""
    req_idx = tl.program_id(0)
    resample_idx = tl.load(rejected_step_ptr + req_idx)
    token_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64) + resample_idx
    req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx).to(tl.int64)
    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
    is_bonus = token_idx == tl.load(cu_num_logits_ptr + req_idx + 1) - 1
    if temp == 0.0 and not is_bonus:
        # The accept kernel already stored the target argmax.
        return

    block_idx = tl.program_id(1)
    block = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block < width
    residual = tl.load(
        target_logits_ptr + token_idx * target_logits_stride + block,
        mask=mask,
        other=float("-inf"),
    ).to(tl.float32)
    if APPLY_TARGET_TEMP and temp != 0.0:
        residual = residual / temp
    rejected_token = tl.load(
        draft_sampled_ptr + token_idx + 1, mask=not is_bonus, other=0
    )
    if not is_bonus and rejected_token >= 0:
        draft_logits = tl.load(
            draft_logits_ptr
            + req_state_idx * draft_logits_stride_0
            + resample_idx * draft_logits_stride_1
            + block,
            mask=mask,
            other=float("-inf"),
        ).to(tl.float32) / tl.load(draft_temp_ptr + req_state_idx).to(tl.float32)
        target_log_probs = residual - tl.load(target_lse_ptr + req_idx)
        draft_log_probs = draft_logits - tl.load(draft_lse_ptr + req_idx)
        ratio = tl.exp(draft_log_probs - target_log_probs)
        residual = tl.where(
            ratio < 1.0,
            target_log_probs + tldevice.log1p(-ratio),
            float("-inf"),
        ).to(tl.float32)

    value, idx = gumbel_noised_argmax(
        residual,
        block + vocab_start,
        mask,
        tl.load(seed_ptr + req_state_idx),
        tl.load(pos_ptr + token_idx),
        temp,
        IS_DRAFTING=False,
        USE_FP64=USE_FP64,
        APPLY_TEMPERATURE=False,
    )
    tl.store(values_ptr + req_idx * values_stride + block_idx, value)
    tl.store(
        tokens_ptr + req_idx * tokens_stride + block_idx,
        vocab_start + block_idx * BLOCK_SIZE + idx,
    )


def shard_rejection_sample(
    target_logits: torch.Tensor,  # [num_logits, shard.width]
    draft_logits: torch.Tensor,  # [max_num_reqs, num_steps, shard.width]
    draft_sampled: torch.Tensor,  # [num_logits]
    cu_num_logits: torch.Tensor,  # [num_reqs + 1]
    pos: torch.Tensor,  # [num_logits]
    idx_mapping: torch.Tensor,  # [num_reqs]
    expanded_idx_mapping: torch.Tensor,  # [num_logits]
    expanded_local_pos: torch.Tensor,  # [num_logits]
    temperature: torch.Tensor,  # [max_num_reqs]
    draft_temperature: torch.Tensor,  # [max_num_reqs]
    seed: torch.Tensor,  # [max_num_reqs]
    num_speculative_steps: int,
    shard: VocabShard,
    use_fp64: bool = False,
    apply_target_temp: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`rejection_sample` (standard method) from this rank's vocabulary shard of
    the target and draft logits. Every TP rank gets the same result."""
    num_logits, width = target_logits.shape
    num_reqs = idx_mapping.shape[0]
    assert width == shard.width == draft_logits.size(-1)
    assert target_logits.stride(-1) == 1 and draft_logits.stride(-1) == 1
    draft_stride_0, draft_stride_1 = draft_logits.stride(0), draft_logits.stride(1)

    num_blocks = triton.cdiv(width, _STATS_BLOCK_SIZE)
    target_argmax = target_logits.new_zeros(num_logits, num_blocks, dtype=torch.int64)
    target_max, target_sumexp, draft_max, draft_sumexp = (
        target_logits.new_zeros(num_logits, num_blocks, dtype=torch.float32)
        for _ in range(4)
    )
    _compute_local_logits_stats_kernel[(num_logits, num_blocks)](
        target_argmax,
        target_argmax.stride(0),
        target_max,
        target_max.stride(0),
        target_sumexp,
        target_sumexp.stride(0),
        draft_max,
        draft_max.stride(0),
        draft_sumexp,
        draft_sumexp.stride(0),
        target_logits,
        target_logits.stride(0),
        draft_logits,
        draft_stride_0,
        draft_stride_1,
        width,
        None,  # draft_logits_row_mapping
        expanded_idx_mapping,
        expanded_local_pos,
        temperature,
        width,
        num_logits,
        BLOCK_SIZE=_STATS_BLOCK_SIZE,
        HAS_DRAFT_LOGITS=True,
        draft_temp_ptr=draft_temperature,
        APPLY_TARGET_TEMP=apply_target_temp,
    )
    if envs.VLLM_VOCAB_SHARDED_SAMPLING_OPT:
        stats_out = target_logits.new_empty(num_logits, 7, dtype=torch.float32)
        _token_logits_kernel[(num_logits,)](
            stats_out,
            stats_out.stride(0),
            5,
            6,
            target_logits,
            target_logits.stride(0),
            draft_logits,
            draft_stride_0,
            draft_stride_1,
            draft_sampled,
            expanded_idx_mapping,
            expanded_local_pos,
            num_logits,
            width,
            shard.start,
        )
        _combine_local_stats_kernel[(num_logits,)](
            stats_out,
            stats_out.stride(0),
            target_argmax,
            target_argmax.stride(0),
            target_max,
            target_max.stride(0),
            target_sumexp,
            target_sumexp.stride(0),
            draft_max,
            draft_max.stride(0),
            draft_sumexp,
            draft_sumexp.stride(0),
            num_blocks,
            shard.start,
            PADDED_NUM_BLOCKS=triton.next_power_of_2(num_blocks),
        )
        tp_size = get_tp_group().world_size
        gathered = (
            all_gather_dim0(stats_out)
            .view(tp_size, num_logits, 7)
            .permute(1, 2, 0)
            .contiguous()
        )
        target_max = gathered[:, 0, :]
        target_sumexp = gathered[:, 1, :]
        target_argmax = gathered[:, 2, :]
        draft_max = gathered[:, 3, :]
        draft_sumexp = gathered[:, 4, :]
        target_token_logit = gathered[:, 5, :].amax(dim=1)
        draft_token_logit = gathered[:, 6, :].amax(dim=1)
        stats = [target_max, target_sumexp, target_argmax, draft_max, draft_sumexp]
        num_all_blocks = tp_size
        stats_stride = gathered.stride(0)
    else:
        token_logits = target_logits.new_empty(num_logits, 2, dtype=torch.float32)
        _token_logits_kernel[(num_logits,)](
            token_logits,
            token_logits.stride(0),
            0,
            1,
            target_logits,
            target_logits.stride(0),
            draft_logits,
            draft_stride_0,
            draft_stride_1,
            draft_sampled,
            expanded_idx_mapping,
            expanded_local_pos,
            num_logits,
            width,
            shard.start,
        )
        *stats, target_token_logit, draft_token_logit = _gather_shard_blocks(
            target_max,
            target_sumexp,
            target_argmax + shard.start,
            draft_max,
            draft_sumexp,
            token_logits[:, :1].expand(-1, num_blocks),
            token_logits[:, 1:].expand(-1, num_blocks),
        )
        num_all_blocks = stats[0].shape[1]
        stats_stride = stats[0].stride(0)
        target_token_logit = target_token_logit.amax(dim=1)
        draft_token_logit = draft_token_logit.amax(dim=1)

    sampled = draft_sampled.new_empty(
        num_reqs, num_speculative_steps + 1, dtype=torch.int64
    )
    num_sampled = sampled.new_empty(num_reqs, dtype=torch.int32)
    target_lse = target_logits.new_empty(num_reqs, dtype=torch.float32)
    draft_lse = target_logits.new_empty(num_reqs, dtype=torch.float32)
    # Only the shard holding a draft token has a finite logit for it.
    _shard_accept_kernel[(num_reqs,)](
        sampled,
        sampled.stride(0),
        num_sampled,
        target_lse,
        draft_lse,
        *stats,
        stats_stride,
        target_token_logit,
        draft_token_logit,
        draft_sampled,
        cu_num_logits,
        idx_mapping,
        temperature,
        draft_temperature,
        seed,
        pos,
        num_all_blocks,
        PADDED_NUM_BLOCKS=triton.next_power_of_2(num_all_blocks),
        APPLY_TARGET_TEMP=apply_target_temp,
        num_warps=1,
    )

    num_blocks = triton.cdiv(width, _GUMBEL_BLOCK_SIZE)
    values = target_logits.new_empty(
        num_reqs, num_blocks, dtype=torch.float64 if use_fp64 else torch.float32
    )
    tokens = target_logits.new_empty(num_reqs, num_blocks, dtype=torch.int64)
    _shard_resample_kernel[(num_reqs, num_blocks)](
        values,
        values.stride(0),
        tokens,
        tokens.stride(0),
        target_logits,
        target_logits.stride(0),
        draft_logits,
        draft_stride_0,
        draft_stride_1,
        target_lse,
        draft_lse,
        num_sampled,
        cu_num_logits,
        expanded_idx_mapping,
        draft_sampled,
        temperature,
        draft_temperature,
        seed,
        pos,
        width,
        shard.start,
        BLOCK_SIZE=_GUMBEL_BLOCK_SIZE,
        USE_FP64=use_fp64,
        APPLY_TARGET_TEMP=apply_target_temp,
    )
    if envs.VLLM_VOCAB_SHARDED_SAMPLING_OPT:
        local_values = target_logits.new_empty(num_reqs, dtype=values.dtype)
        local_tokens = target_logits.new_empty(num_reqs, dtype=torch.int64)
        _combine_local_blocks_kernel[(num_reqs,)](
            local_values,
            local_tokens,
            values,
            values.stride(0),
            tokens,
            tokens.stride(0),
            num_blocks,
            PADDED_NUM_BLOCKS=triton.next_power_of_2(num_blocks),
            NAN_FIRST=False,
        )
        tokens, values = _gather_shard_winners(local_tokens, local_values)
    else:
        tokens, values = _gather_shard_blocks(tokens, values)
    _insert_resampled_kernel[(num_reqs,)](
        sampled,
        sampled.stride(0),
        num_sampled,
        tokens,
        tokens.stride(0),
        values,
        values.stride(0),
        tokens.shape[1],
        cu_num_logits,
        expanded_idx_mapping,
        temperature,
        PADDED_RESAMPLE_NUM_BLOCKS=triton.next_power_of_2(tokens.shape[1]),
        num_warps=1,
    )
    return sampled, num_sampled


def target_vocab_shard(
    vllm_config: "VllmConfig", model: nn.Module, speculator: object
) -> VocabShard | None:
    """The shard that target sampling runs on. With speculative decoding,
    verification reads draft logits on the same shard, so the drafter decides."""
    if vllm_config.speculative_config is None:
        return vocab_sharded_sampling_shard(vllm_config, model)
    shard = getattr(speculator, "vocab_shard", None)
    if shard is None and envs.VLLM_VOCAB_SHARDED_SAMPLING:
        logger.warning_once(
            "VLLM_VOCAB_SHARDED_SAMPLING is off: the drafter does not cache "
            "vocabulary-sharded draft logits."
        )
    return shard


class VocabShardedSampler:
    """Target sampling and verification on this rank's vocabulary shard.

    Every TP rank handles every request, so no output needs gathering. The
    min_tokens ban on stop tokens is applied to the shard. Steps with top-k,
    top-p, min-p, penalties, logit bias, allowed token ids, bad words, a
    thinking budget, logprobs or a grammar run on full-vocabulary logits.
    """

    def __init__(
        self,
        shard: VocabShard,
        model,
        model_state,
        sampler,
        rejection_sampler,
        speculator,
        masked_token_ids: torch.Tensor | None,
    ):
        self.shard = shard
        self.model = model
        self.model_state = model_state
        self.sampler = sampler
        self.rejection_sampler = rejection_sampler
        self.speculator = speculator
        self.masked_token_ids = None
        if masked_token_ids is not None:
            columns = masked_token_ids - shard.start
            self.masked_token_ids = columns[(columns >= 0) & (columns < shard.width)]
        # For steps that verify on full-vocabulary logits.
        self.full_cache: DraftLogitsCache | None = None
        if speculator is not None:
            local = speculator.draft_logits.values
            self.full_cache = DraftLogitsCache(
                local.shape[0],
                local.shape[1],
                shard.width * get_tp_group().world_size,
                dtype=local.dtype,
                fill=0.0,
                device=local.device,
            )
        logger.info("Vocabulary-sharded sampling enabled.")

    def sample(
        self,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        grammar_output: "GrammarOutput | None",
    ) -> SamplerOutput | None:
        """Sample the step on vocabulary shards, or return None if it needs
        full-vocabulary logits. Decides from state that every TP rank shares."""
        idx_mapping_np = input_batch.idx_mapping_np
        may_mask = self.sampler.may_mask_logits[idx_mapping_np]
        only_stop_tokens = self.sampler.masks_only_stop_tokens[idx_mapping_np]
        if (
            grammar_output is not None
            or np.any(may_mask & ~only_stop_tokens)
            or self.sampler.get_logprobs_dims(idx_mapping_np) is not None
        ):
            return None
        logits = self.model.compute_logits_local(
            self.model_state.select_sample_hidden_states(hidden_states, input_batch)
        )
        if self.masked_token_ids is not None:
            logits.index_fill_(-1, self.masked_token_ids, float("-inf"))
        if np.any(may_mask):
            self._ban_stop_tokens(logits, input_batch)
        if input_batch.num_draft_tokens == 0 or self.rejection_sampler is None:
            return self._sample(logits, input_batch)
        return self._verify(logits, input_batch)

    def full_draft_logits(self, idx_mapping: torch.Tensor) -> DraftLogitsCache:
        """The batch's draft logits gathered over the vocabulary."""
        assert self.full_cache is not None
        rows = idx_mapping.long()
        local = self.speculator.draft_logits.values[rows]
        gathered = all_gather_dim0(local).view(-1, *local.shape)
        self.full_cache.values[rows] = gathered.permute(1, 2, 0, 3).flatten(2)
        return self.full_cache

    def _ban_stop_tokens(self, logits: torch.Tensor, input_batch: InputBatch) -> None:
        state = self.sampler.logit_bias_state
        stop_token_ids = state.stop_token_ids.gpu
        _ban_stop_tokens_kernel[(logits.shape[0],)](
            logits,
            logits.stride(0),
            input_batch.expanded_idx_mapping,
            input_batch.positions[input_batch.logits_indices],
            state.min_lens.gpu,
            state.num_stop_token_ids.gpu,
            stop_token_ids,
            stop_token_ids.stride(0),
            logits.shape[1],
            self.shard.start,
            BLOCK_SIZE=triton.next_power_of_2(stop_token_ids.shape[1]),
        )

    def _sample(self, logits: torch.Tensor, input_batch: InputBatch) -> SamplerOutput:
        sampler = self.sampler
        sampled = shard_gumbel_sample(
            logits,
            input_batch.expanded_idx_mapping,
            sampler.sampling_states.temperature.gpu,
            sampler.sampling_states.seeds.gpu,
            input_batch.positions[input_batch.logits_indices],
            self.shard,
            is_drafting=False,
            use_fp64=sampler.use_fp64_gumbel,
        )
        if sampler.trace_replay_state is not None:
            sampler.trace_replay_state.apply_trace(sampled, input_batch.idx_mapping)
        num_sampled, num_rejected = get_num_sampled_and_rejected(
            input_batch.seq_lens.new_empty(input_batch.num_reqs),
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            sampler.req_states.prefill_len.gpu,
            single_token=True,
        )
        return SamplerOutput(sampled.view(-1, 1), None, None, num_sampled, num_rejected)

    def _verify(self, logits: torch.Tensor, input_batch: InputBatch) -> SamplerOutput:
        sampler = self.sampler
        early_exit = self.speculator.early_exit
        draft_sampled, pos = gather_draft_sampled(
            input_batch.input_ids,
            input_batch.positions,
            input_batch.logits_indices,
            input_batch.expanded_idx_mapping,
            input_batch.expanded_local_pos,
            sampler.req_states.prefill_len.gpu,
            None if early_exit is None else early_exit.num_drafted_per_req,
        )
        # Temperature is all that apply_sampling_params does for these steps.
        apply_target_temp = envs.VLLM_VOCAB_SHARDED_SAMPLING_OPT
        if not apply_target_temp and np.any(
            sampler.needs_logits_processing[input_batch.idx_mapping_np]
        ):
            logits = logits.float()
            sampler.sampling_states.apply_temperature(
                logits, input_batch.expanded_idx_mapping, input_batch.idx_mapping_np
            )
        sampled, num_sampled = shard_rejection_sample(
            logits,
            self.speculator.draft_logits.values,
            draft_sampled,
            input_batch.cu_num_logits,
            pos,
            input_batch.idx_mapping,
            input_batch.expanded_idx_mapping,
            input_batch.expanded_local_pos,
            sampler.sampling_states.temperature.gpu,
            sampler.sampling_states.draft_temperature.gpu,
            sampler.sampling_states.seeds.gpu,
            self.rejection_sampler.num_speculative_steps,
            self.shard,
            use_fp64=sampler.use_fp64_gumbel,
            apply_target_temp=apply_target_temp,
        )
        if sampler.trace_replay_state is not None:
            sampler.trace_replay_state.apply_trace_to_verified(
                sampled,
                num_sampled,
                draft_sampled,
                input_batch.cu_num_logits,
                input_batch.idx_mapping,
            )
        num_sampled, num_rejected = get_num_sampled_and_rejected(
            num_sampled,
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            sampler.req_states.prefill_len.gpu,
        )
        return SamplerOutput(sampled, None, None, num_sampled, num_rejected)
