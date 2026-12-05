# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Contract checks for the opt-in SM120 fused indexer top-k guard.

The guard is pure tensor-metadata validation, so it runs on CPU. The kernel
it selects needs SM120; the numerical comparison lives in
`tests/models/deepseek_v41/nvidia/test_sm120_flashinfer_opt_ins.py`.
"""

import pytest
import torch

from vllm.model_executor.layers import sparse_attn_indexer as sai
from vllm.v1.attention.backends.mla.indexer import (
    DeepseekV32IndexerPrefillChunkMetadata,
)


def _inputs(
    use_fp4_cache: bool = False, batch: int = 2, next_n: int = 1, **overrides
) -> dict:
    heads, page_kv, pages = 32, 64, 8
    rows = batch * next_n
    if use_fp4_cache:
        q = torch.empty(batch, next_n, heads, 64, dtype=torch.int8)
        q_scale = torch.empty(batch, next_n, heads, dtype=torch.int32)
        kv_cache = torch.empty(pages, page_kv, 1, 68, dtype=torch.uint8)
    else:
        q = torch.empty(batch, next_n, heads, 128, dtype=torch.float8_e4m3fn)
        q_scale = None
        kv_cache = torch.empty(pages, page_kv, 1, 132, dtype=torch.uint8)
    inputs = dict(
        q=q,
        q_scale=q_scale,
        kv_cache=kv_cache,
        weights=torch.empty(rows, heads, dtype=torch.float32),
        seq_lens=torch.full((batch, next_n), 100, dtype=torch.int32),
        block_table=torch.zeros(batch, pages, dtype=torch.int32),
        indices=None,
        dcp_world_size=1,
        use_fp4_cache=use_fp4_cache,
        topk_tokens=512,
        candidate_blocks=None,
        candidate_block_size=8,
        candidate_write=False,
        needs_padded_path=False,
    )
    inputs.update(overrides)
    return inputs


@pytest.fixture(autouse=True)
def _enabled(monkeypatch):
    monkeypatch.setattr(sai, "sm120_fused_indexer_topk_enabled", lambda: True)


def test_accepts_the_fp8_decode_contract():
    kwargs = sai._sm120_fused_indexer_topk_kwargs(**_inputs())
    assert kwargs == {"top_k": 512, "candidate_block_size": 8}


def test_accepts_the_mxfp4_decode_contract():
    kwargs = sai._sm120_fused_indexer_topk_kwargs(**_inputs(use_fp4_cache=True))
    assert kwargs == {"top_k": 512, "candidate_block_size": 8}


def test_off_switch_returns_none(monkeypatch):
    monkeypatch.setattr(sai, "sm120_fused_indexer_topk_enabled", lambda: False)
    assert sai._sm120_fused_indexer_topk_kwargs(**_inputs()) is None


@pytest.mark.parametrize(
    "override",
    [
        {"q_scale": torch.empty(2, 1, 32, dtype=torch.int32)},
        {"needs_padded_path": True},
        {"topk_tokens": 0},
        {"topk_tokens": 4097},
        {"dcp_world_size": 2},
        {"indices": torch.zeros(2, dtype=torch.int32)},
    ],
)
def test_rejects_unsupported_fp8_batches(override):
    assert sai._sm120_fused_indexer_topk_kwargs(**_inputs(**override)) is None


@pytest.mark.parametrize(
    "override",
    [
        {"q_scale": None},
        {"q_scale": torch.empty(2, 1, 32, dtype=torch.float32)},
        {"q_scale": torch.empty(2, 1, 32, dtype=torch.int32)[:, :, :16]},
        {"q": torch.empty(2, 1, 32, 128, dtype=torch.int8)},
        {"kv_cache": torch.empty(8, 64, 1, 132, dtype=torch.uint8)},
    ],
)
def test_rejects_unsupported_mxfp4_batches(override):
    assert (
        sai._sm120_fused_indexer_topk_kwargs(**_inputs(use_fp4_cache=True, **override))
        is None
    )


def test_rejects_non_fp8_q():
    assert (
        sai._sm120_fused_indexer_topk_kwargs(
            **_inputs(q=torch.empty(2, 1, 32, 128, dtype=torch.bfloat16))
        )
        is None
    )


def test_rejects_mismatched_block_table_batch():
    assert (
        sai._sm120_fused_indexer_topk_kwargs(
            **_inputs(block_table=torch.zeros(3, 8, dtype=torch.int32))
        )
        is None
    )


def test_accepts_the_candidate_source_and_consumer_contracts():
    candidates = torch.empty(2, 2048, dtype=torch.int32)
    assert (
        sai._sm120_fused_indexer_topk_kwargs(
            **_inputs(candidate_blocks=candidates, candidate_write=True)
        )
        is not None
    )
    assert (
        sai._sm120_fused_indexer_topk_kwargs(**_inputs(candidate_blocks=candidates))
        is not None
    )


def test_rejects_candidate_consumer_over_the_capacity():
    # 2048 blocks * 8 keys is exactly the kernel's 16384-key cap; one more
    # block must fall back to the chain.
    assert (
        sai._sm120_fused_indexer_topk_kwargs(
            **_inputs(candidate_blocks=torch.empty(2, 2049, dtype=torch.int32))
        )
        is None
    )


def test_role_switch_limits_which_roles_fuse(monkeypatch):
    monkeypatch.setattr(
        sai, "sm120_fused_indexer_topk_roles", lambda: frozenset({"source"})
    )
    candidates = torch.empty(2, 2048, dtype=torch.int32)
    assert sai._sm120_fused_indexer_topk_kwargs(**_inputs()) is None
    assert (
        sai._sm120_fused_indexer_topk_kwargs(**_inputs(candidate_blocks=candidates))
        is None
    )
    assert (
        sai._sm120_fused_indexer_topk_kwargs(
            **_inputs(candidate_blocks=candidates, candidate_write=True)
        )
        is not None
    )


def test_row_ceiling(monkeypatch):
    # The fused kernel loses at large decode batches; `plain`/`consumer` fall
    # back to the chain above the ceiling, while `source` always fuses.
    monkeypatch.setenv("VLLM_FLASHINFER_DSV41_SM120_FUSED_INDEXER_TOPK_MAX_ROWS", "64")
    small = torch.empty(2, 2048, dtype=torch.int32)
    large = torch.empty(72, 2048, dtype=torch.int32)
    assert (
        sai._sm120_fused_indexer_topk_kwargs(**_inputs(candidate_blocks=small))
        is not None
    )
    assert (
        sai._sm120_fused_indexer_topk_kwargs(
            **_inputs(batch=8, next_n=9, candidate_blocks=large)
        )
        is None
    )
    assert sai._sm120_fused_indexer_topk_kwargs(**_inputs(batch=8, next_n=9)) is None
    assert (
        sai._sm120_fused_indexer_topk_kwargs(
            **_inputs(batch=8, next_n=9, candidate_blocks=large, candidate_write=True)
        )
        is not None
    )


def test_rejects_a_strided_indexer_cache():
    # A stride-2 last dimension breaks the kernel's 132-byte page contract.
    cache = torch.empty(8, 64, 1, 264, dtype=torch.uint8)[..., ::2]
    assert cache.shape == (8, 64, 1, 132)
    assert sai._sm120_fused_indexer_topk_kwargs(**_inputs(kv_cache=cache)) is None


_DEFAULT = object()


def _chunk(
    *,
    max_seqlen_k: int | None = None,
    keys: int = 8192,
    rows: int = 2048,
    compress_ratio: int = 1,
    cu_seqlens_q=_DEFAULT,
    q_causal_offsets=_DEFAULT,
) -> DeepseekV32IndexerPrefillChunkMetadata:
    if max_seqlen_k is None:
        max_seqlen_k = keys
    return DeepseekV32IndexerPrefillChunkMetadata(
        block_table=torch.zeros(1, 8, dtype=torch.int32),
        cu_seqlen_ks=torch.zeros(rows, dtype=torch.int32),
        cu_seqlen_ke=torch.full((rows,), 100, dtype=torch.int32),
        cu_seq_lens=torch.tensor([0, keys], dtype=torch.int32),
        token_to_seq=torch.zeros(keys, dtype=torch.int32),
        total_seq_lens=keys,
        max_seqlen_k=max_seqlen_k,
        token_start=0,
        token_end=rows,
        num_reqs=1,
        max_local_total_seq_lens=keys,
        compress_ratio=compress_ratio,
        cu_seqlens_q=(
            torch.tensor([0, rows], dtype=torch.int32)
            if cu_seqlens_q is _DEFAULT
            else cu_seqlens_q
        ),
        q_causal_offsets=(
            torch.tensor([keys - rows], dtype=torch.int64)
            if q_causal_offsets is _DEFAULT
            else q_causal_offsets
        ),
    )


def _prefill_inputs(
    use_fp4_cache: bool = False, rows: int = 2048, keys: int = 8192, **overrides
) -> dict:
    heads = 32
    if use_fp4_cache:
        q = torch.empty(rows, heads, 64, dtype=torch.int8)
        q_scale = torch.empty(rows, heads, dtype=torch.int32)
        k_quant = torch.empty(keys, 64, dtype=torch.int8)
        k_scale = torch.empty(keys, 4, dtype=torch.uint8)
    else:
        q = torch.empty(rows, heads, 128, dtype=torch.float8_e4m3fn)
        q_scale = None
        k_quant = torch.empty(keys, 128, dtype=torch.float8_e4m3fn)
        k_scale = torch.empty(keys, 1, dtype=torch.float32)
    inputs = dict(
        q=q,
        q_scale=q_scale,
        k_quant=k_quant,
        k_scale=k_scale,
        weights=torch.empty(rows, heads, dtype=torch.float32),
        chunk=_chunk(keys=keys, rows=rows),
        topk_indices=torch.empty(rows, 512, dtype=torch.int32),
        use_fp4_cache=use_fp4_cache,
        topk_tokens=512,
        candidate_blocks=None,
        candidate_block_size=8,
        candidate_write=False,
    )
    inputs.update(overrides)
    return inputs


@pytest.fixture(autouse=True)
def _prefill_enabled(monkeypatch):
    monkeypatch.setattr(sai, "sm120_fused_indexer_topk_prefill_enabled", lambda: True)


def test_prefill_accepts_the_fp8_ragged_contract():
    kwargs = sai._sm120_fused_indexer_topk_prefill_kwargs(**_prefill_inputs())
    assert kwargs is not None
    assert kwargs["top_k"] == 512
    assert kwargs["ratio"] == 1
    assert kwargs["k_scale"].shape == (8192,)
    assert kwargs["k_scale"].dtype == torch.float32


def test_prefill_accepts_the_mxfp4_ragged_contract():
    kwargs = sai._sm120_fused_indexer_topk_prefill_kwargs(
        **_prefill_inputs(use_fp4_cache=True)
    )
    assert kwargs is not None
    assert kwargs["k_scale"].shape == (8192,)
    assert kwargs["k_scale"].dtype == torch.int32


def test_prefill_off_switch_returns_none(monkeypatch):
    monkeypatch.setattr(sai, "sm120_fused_indexer_topk_prefill_enabled", lambda: False)
    assert sai._sm120_fused_indexer_topk_prefill_kwargs(**_prefill_inputs()) is None


def test_prefill_rejects_candidate_roles():
    candidates = torch.empty(4, 2048, dtype=torch.int32)
    assert (
        sai._sm120_fused_indexer_topk_prefill_kwargs(
            **_prefill_inputs(candidate_blocks=candidates)
        )
        is None
    )
    assert (
        sai._sm120_fused_indexer_topk_prefill_kwargs(
            **_prefill_inputs(candidate_blocks=candidates, candidate_write=True)
        )
        is None
    )


def test_prefill_accepts_the_candidate_source_and_consumer(monkeypatch):
    monkeypatch.setenv(
        "VLLM_FLASHINFER_DSV41_SM120_FUSED_INDEXER_TOPK_PREFILL_CANDIDATES", "1"
    )
    candidates = torch.empty(2048, 2048, dtype=torch.int32)
    source = sai._sm120_fused_indexer_topk_prefill_kwargs(
        **_prefill_inputs(candidate_blocks=candidates, candidate_write=True)
    )
    assert source is not None
    assert source["candidate_block_size"] == 8
    assert source["candidate_out"] is candidates
    consumer = sai._sm120_fused_indexer_topk_prefill_kwargs(
        **_prefill_inputs(candidate_blocks=candidates)
    )
    assert consumer is not None
    assert consumer["candidate_block_size"] == 8
    assert consumer["candidate_blocks"] is candidates


def test_prefill_candidate_consumer_needs_topk_coverage(monkeypatch):
    monkeypatch.setenv(
        "VLLM_FLASHINFER_DSV41_SM120_FUSED_INDEXER_TOPK_PREFILL_CANDIDATES", "1"
    )
    # 32 blocks * 8 keys = 256 listed keys, fewer than top_k; the ragged form
    # would return unlisted keys with -inf, which the index-only MLA cannot use.
    candidates = torch.empty(2048, 32, dtype=torch.int32)
    assert (
        sai._sm120_fused_indexer_topk_prefill_kwargs(
            **_prefill_inputs(candidate_blocks=candidates)
        )
        is None
    )


def test_prefill_candidate_source_rejects_bad_block_size(monkeypatch):
    monkeypatch.setenv(
        "VLLM_FLASHINFER_DSV41_SM120_FUSED_INDEXER_TOPK_PREFILL_CANDIDATES", "1"
    )
    candidates = torch.empty(2048, 2048, dtype=torch.int32)
    assert (
        sai._sm120_fused_indexer_topk_prefill_kwargs(
            **_prefill_inputs(
                candidate_blocks=candidates,
                candidate_write=True,
                candidate_block_size=32,
            )
        )
        is None
    )


def test_prefill_candidate_source_skips_the_key_and_row_floors(monkeypatch):
    monkeypatch.setenv(
        "VLLM_FLASHINFER_DSV41_SM120_FUSED_INDEXER_TOPK_PREFILL_CANDIDATES", "1"
    )
    candidates = torch.empty(4, 2048, dtype=torch.int32)
    source = sai._sm120_fused_indexer_topk_prefill_kwargs(
        **_prefill_inputs(
            rows=4, keys=4096, candidate_blocks=candidates, candidate_write=True
        )
    )
    assert source is not None
    assert source["candidate_out"] is candidates
    # The plain and consumer layers keep both floors.
    assert (
        sai._sm120_fused_indexer_topk_prefill_kwargs(
            **_prefill_inputs(rows=4, keys=4096)
        )
        is None
    )
    assert (
        sai._sm120_fused_indexer_topk_prefill_kwargs(
            **_prefill_inputs(rows=4, keys=4096, candidate_blocks=candidates)
        )
        is None
    )


def test_prefill_rejects_short_keys():
    chunk = _chunk(max_seqlen_k=4096, keys=8192)
    assert (
        sai._sm120_fused_indexer_topk_prefill_kwargs(**_prefill_inputs(chunk=chunk))
        is None
    )


def test_prefill_rejects_few_rows_below_long_keys():
    # Short chunks at 32K keys lose to the dense path; the row floor keeps them
    # dense, while 64K+ keys bypass it.
    assert (
        sai._sm120_fused_indexer_topk_prefill_kwargs(
            **_prefill_inputs(rows=1024, keys=32768)
        )
        is None
    )
    assert (
        sai._sm120_fused_indexer_topk_prefill_kwargs(
            **_prefill_inputs(rows=64, keys=131072)
        )
        is not None
    )


def test_prefill_rejects_missing_ragged_metadata():
    for chunk in (
        _chunk(cu_seqlens_q=None),
        _chunk(q_causal_offsets=None),
    ):
        assert (
            sai._sm120_fused_indexer_topk_prefill_kwargs(**_prefill_inputs(chunk=chunk))
            is None
        )


@pytest.mark.parametrize(
    "override",
    [
        {"weights": torch.empty(4, 32, dtype=torch.bfloat16)},
        {"topk_tokens": 0},
        {"topk_tokens": 4097},
        {"topk_indices": torch.empty(4, 1024, dtype=torch.int32)[:, :512]},
        {"k_quant": torch.empty(8192, 128, dtype=torch.float8_e4m3fn)[:, ::2]},
    ],
)
def test_prefill_rejects_unsupported_operands(override):
    assert (
        sai._sm120_fused_indexer_topk_prefill_kwargs(**_prefill_inputs(**override))
        is None
    )
