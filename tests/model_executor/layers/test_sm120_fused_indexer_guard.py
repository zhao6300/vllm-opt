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


def _inputs(use_fp4_cache: bool = False, **overrides) -> dict:
    batch, next_n, heads, page_kv, pages = 2, 1, 32, 64, 8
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
        max_seq_len=1 << 20,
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


def test_consumer_context_floor(monkeypatch):
    monkeypatch.setenv(
        "VLLM_FLASHINFER_DSV41_SM120_FUSED_INDEXER_TOPK_CONSUMER_MIN_CONTEXT",
        "65536",
    )
    candidates = torch.empty(2, 2048, dtype=torch.int32)
    assert (
        sai._sm120_fused_indexer_topk_kwargs(
            **_inputs(candidate_blocks=candidates, max_seq_len=32768)
        )
        is None
    )
    assert (
        sai._sm120_fused_indexer_topk_kwargs(
            **_inputs(candidate_blocks=candidates, max_seq_len=131072)
        )
        is not None
    )


def test_rejects_a_strided_indexer_cache():
    # A stride-2 last dimension breaks the kernel's 132-byte page contract.
    cache = torch.empty(8, 64, 1, 264, dtype=torch.uint8)[..., ::2]
    assert cache.shape == (8, 64, 1, 132)
    assert sai._sm120_fused_indexer_topk_kwargs(**_inputs(kv_cache=cache)) is None
