# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The opt-in SM120 FlashInfer kernels against the paths they replace: the
fused MoE gate against `fused_topk_bias`, the paged indexer logits against
DeepGEMM's, and the FP8 record writer against the Triton one."""

import pytest
import torch
import torch.nn.functional as F

import vllm.utils.flashinfer as fi
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda()
    or not current_platform.is_device_capability_family(120),
    reason="the opt-in FlashInfer kernels target SM120",
)

HIDDEN, EXPERTS, TOPK = 5120, 384, 6


class _Gate(torch.nn.Module):
    def __init__(self, seed: int) -> None:
        super().__init__()
        generator = torch.Generator(device="cuda").manual_seed(seed)
        weight = torch.randn(EXPERTS, HIDDEN, generator=generator, device="cuda")
        self.weight = torch.nn.Parameter((weight * 0.01).to(torch.bfloat16))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        return F.linear(x.float(), self.weight.float()), None


def _routers(monkeypatch, *, bias_vl=None, image_sentinel_lo=0):
    import vllm.model_executor.layers.fused_moe.router.sm12x_mega_gate_router as mg
    from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
        FusedTopKBiasRouter,
    )
    from vllm.model_executor.layers.fused_moe.router.sm12x_mega_gate_router import (
        Sm12xMegaGateRouter,
    )

    monkeypatch.setenv("VLLM_FLASHINFER_DSV41_SM120_MEGA_GATE", "1")
    if not mg.sm12x_mega_gate_available():
        pytest.skip("FlashInfer has no usable SM12x fused gate here")
    generator = torch.Generator(device="cuda").manual_seed(1)
    bias = torch.randn(EXPERTS, generator=generator, device="cuda") * 0.02
    bias = bias.contiguous()
    kwargs = dict(
        top_k=TOPK,
        global_num_experts=EXPERTS,
        e_score_correction_bias=bias,
        renormalize=True,
        routed_scaling_factor=1.5,
        scoring_func="sqrtsoftplus",
        bias_vl=bias_vl,
        image_sentinel_lo=image_sentinel_lo,
    )
    fused = Sm12xMegaGateRouter(**kwargs)
    stock = FusedTopKBiasRouter(**kwargs)
    fused.attach_gate(_Gate(0).cuda(), skipped=True)
    return mg, fused, stock


def _stock_routing(stock, gate, x, input_ids=None):
    from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
        FusedTopKBiasRouter,
    )

    logits, _ = gate(x)
    return FusedTopKBiasRouter._compute_routing(
        stock, x, logits, None, input_ids=input_ids
    )


@pytest.mark.parametrize("rows", [1, 8, 64, 512])
def test_mega_gate_matches_fused_topk_bias(monkeypatch, rows):
    _, fused, stock = _routers(monkeypatch)
    monkeypatch.setattr(
        "vllm.model_executor.layers.fused_moe.router."
        "sm12x_mega_gate_router.get_moe_padding_mask",
        lambda _: None,
    )
    gate = fused._gate()
    x = (torch.randn(rows, HIDDEN, device="cuda") * 0.5).to(torch.bfloat16)
    ref_weights, ref_ids = _stock_routing(stock, gate, x)
    weights, ids = fused._compute_routing(x, None, None)
    assert fused.uses_fused_gate
    assert torch.equal(ids.long(), ref_ids.long())
    torch.testing.assert_close(weights, ref_weights, atol=1e-6, rtol=1e-5)


def test_mega_gate_routes_image_tokens_with_bias_vl(monkeypatch):
    generator = torch.Generator(device="cuda").manual_seed(2)
    bias_vl = (
        torch.randn(EXPERTS, generator=generator, device="cuda") * 0.02
    ).contiguous()
    _, fused, stock = _routers(monkeypatch, bias_vl=bias_vl, image_sentinel_lo=129264)
    monkeypatch.setattr(
        "vllm.model_executor.layers.fused_moe.router."
        "sm12x_mega_gate_router.get_moe_padding_mask",
        lambda _: None,
    )
    gate = fused._gate()
    rows = 16
    x = (torch.randn(rows, HIDDEN, device="cuda") * 0.5).to(torch.bfloat16)
    input_ids = torch.randint(0, 1000, (rows,), dtype=torch.int64, device="cuda")
    input_ids[::3] = 129264
    input_ids[1::5] = 129268
    input_ids[2] = 129269
    input_ids[4] = 129263
    ref_weights, ref_ids = _stock_routing(stock, gate, x, input_ids)
    weights, ids = fused._compute_routing(x, None, None, input_ids=input_ids)
    assert fused.uses_fused_gate
    assert fused._eager_plans
    assert torch.equal(ids.long(), ref_ids.long())
    torch.testing.assert_close(weights, ref_weights, atol=1e-6, rtol=1e-5)


def test_mega_gate_captured_graph_updates_image_mask(monkeypatch):
    generator = torch.Generator(device="cuda").manual_seed(3)
    bias_vl = (
        torch.randn(EXPERTS, generator=generator, device="cuda") * 0.02
    ).contiguous()
    _, fused, stock = _routers(monkeypatch, bias_vl=bias_vl, image_sentinel_lo=129264)
    monkeypatch.setattr(
        "vllm.model_executor.layers.fused_moe.router."
        "sm12x_mega_gate_router.get_moe_padding_mask",
        lambda _: None,
    )
    gate = fused._gate()
    rows = 16
    x = (torch.randn(rows, HIDDEN, device="cuda") * 0.5).to(torch.bfloat16)
    input_ids = torch.randint(0, 1000, (rows,), dtype=torch.int64, device="cuda")
    input_ids[::2] = 129264
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        weights, ids = fused._compute_routing(x, None, None, input_ids=input_ids)
    for ids_value in (None, 7):
        if ids_value is not None:
            input_ids.fill_(ids_value)
        graph.replay()
        torch.cuda.synchronize()
        ref_weights, ref_ids = _stock_routing(stock, gate, x, input_ids)
        assert torch.equal(ids.long(), ref_ids.long())
        torch.testing.assert_close(weights, ref_weights, atol=1e-6, rtol=1e-5)


def test_b12x_wo_buckets_cover_prefill(monkeypatch):
    from vllm.models.deepseek_v41.nvidia.ops import b12x_wo

    monkeypatch.setenv("VLLM_FLASHINFER_DSV41_SM120_B12X_WO_PROJ_MAX_TOKENS", "8192")
    buckets = b12x_wo._buckets()
    assert buckets[:8] == tuple(range(1, 9))
    assert buckets[-1] == 8192
    assert b12x_wo._bucket(8) == 8
    assert b12x_wo._bucket(9) == 16
    assert b12x_wo._bucket(513) == 1024
    assert b12x_wo._bucket(8192) == 8192
    assert b12x_wo._bucket(8193) is None
    assert b12x_wo._bucket(300, (1, 2, 512)) == 512
    assert b12x_wo._bucket(513, (1, 2, 512)) is None


def test_mega_gate_masks_padded_rows(monkeypatch):
    import vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router as bm

    mg, fused, stock = _routers(monkeypatch)
    gate = fused._gate()
    rows = 16
    padding = torch.zeros(rows, dtype=torch.bool, device="cuda")
    padding[::3] = True
    for module in (mg, bm):
        monkeypatch.setattr(module, "get_moe_padding_mask", lambda _: padding)
    x = (torch.randn(rows, HIDDEN, device="cuda") * 0.5).to(torch.bfloat16)
    ref_weights, ref_ids = _stock_routing(stock, gate, x)
    weights, ids = fused._compute_routing(x, None, None)
    assert torch.equal(ids.long(), ref_ids.long())
    assert not ids[padding].ge(0).any(), "padding rows must route nowhere"
    assert not weights[padding].any()
    torch.testing.assert_close(weights, ref_weights, atol=1e-6, rtol=1e-5)


def test_mega_gate_falls_back_when_the_kernel_declines(monkeypatch):
    _, fused, stock = _routers(monkeypatch)
    gate = fused._gate()
    x = (torch.randn(32, HIDDEN, device="cuda") * 0.5).to(torch.bfloat16)
    # A stride-2 view is not contiguous, so the fused kernel declines and the
    # router must run the gate GEMM the runner skipped.
    x = x.repeat_interleave(2, dim=0)[::2]
    ref_weights, ref_ids = _stock_routing(stock, gate, x)
    weights, ids = fused._compute_routing(x, None, None)
    assert torch.equal(ids.long(), ref_ids.long())
    torch.testing.assert_close(weights, ref_weights, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("rows", [16, 64, 1025])
def test_mega_gate_routes_fresh_hidden_states_each_call(monkeypatch, rows):
    """An eager step hands in a new hidden-states tensor every call.

    The gate reuses a plan for small batches, so each call must rank its own
    rows; `1025` covers the shapes that still rebuild a plan per tensor.
    """
    _, fused, stock = _routers(monkeypatch)
    monkeypatch.setattr(
        "vllm.model_executor.layers.fused_moe.router."
        "sm12x_mega_gate_router.get_moe_padding_mask",
        lambda _: None,
    )
    gate = fused._gate()
    for _ in range(3):
        x = (torch.randn(rows, HIDDEN, device="cuda") * 0.5).to(torch.bfloat16)
        ref_weights, ref_ids = _stock_routing(stock, gate, x)
        weights, ids = fused._compute_routing(x, None, None)
        assert torch.equal(ids.long(), ref_ids.long())
        torch.testing.assert_close(weights, ref_weights, atol=1e-6, rtol=1e-5)


def test_indexer_logits_match_deepgemm(monkeypatch):
    from vllm.utils.deep_gemm import (
        fp8_fp4_paged_mqa_logits,
        get_paged_mqa_logits_metadata,
    )

    monkeypatch.setenv("VLLM_FLASHINFER_DSV41_SM120_INDEXER_LOGITS", "1")
    fi.sm120_indexer_logits_enabled.cache_clear()
    if not fi.sm120_indexer_logits_enabled():
        pytest.skip("FlashInfer has no SM120 paged MQA logits here")
    try:
        torch.manual_seed(0)
        heads, dim, row_bytes, page_kv, pages = 32, 128, 132, 64, 12
        num_sms = torch.cuda.get_device_properties(0).multi_processor_count
        for batch, next_n in ((1, 1), (8, 2), (32, 4)):
            kv_cache = torch.zeros(
                batch * pages,
                page_kv,
                1,
                row_bytes,
                dtype=torch.uint8,
                device="cuda",
            )
            values = torch.randn(batch * pages, page_kv, 1, dim, device="cuda")
            kv_cache[..., :dim] = values.to(torch.float8_e4m3fn).view(torch.uint8)
            scale = torch.full((1,), 0.125, device="cuda")
            kv_cache[..., dim:] = scale.view(torch.uint8).expand(
                kv_cache[..., dim:].shape
            )
            block_table = torch.stack(
                [
                    torch.arange(pages, dtype=torch.int32, device="cuda") + i * pages
                    for i in range(batch)
                ]
            )
            context = torch.full(
                (batch, next_n),
                (pages - 2) * page_kv + 1,
                dtype=torch.int32,
                device="cuda",
            )
            q = torch.randn(batch, next_n, heads, dim, device="cuda").to(
                torch.float8_e4m3fn
            )
            weights = torch.randn(batch * next_n, heads, device="cuda")
            ref = fp8_fp4_paged_mqa_logits(
                (q, None),
                kv_cache,
                weights,
                context,
                block_table,
                get_paged_mqa_logits_metadata(context, page_kv, num_sms),
                max_model_len=pages * page_kv,
            )
            width = min(pages * page_kv, block_table.shape[1] * page_kv)
            meta = torch.empty((num_sms + 1, 2), dtype=torch.int32, device="cuda")
            logits = fi.flashinfer_sm120_fp8_paged_mqa_logits(
                q,
                kv_cache,
                weights,
                context,
                block_table,
                meta,
                width,
                page_kv=page_kv,
            )
            # The kernels accumulate in different orders, so logits that
            # cancel to ~0 differ by a few 1e-38; everything else is
            # bit-identical (the host routes also flush denormals).
            for r in range(batch * next_n):
                columns = int(context.reshape(-1)[r])
                torch.testing.assert_close(
                    logits[r, :columns], ref[r, :columns], atol=1e-33, rtol=0
                )
    finally:
        monkeypatch.delenv("VLLM_FLASHINFER_DSV41_SM120_INDEXER_LOGITS")
        fi.sm120_indexer_logits_enabled.cache_clear()


def _fused_indexer_inputs(batch, next_n, pages, page_kv, heads, dim):
    torch.manual_seed(0)
    kv_cache = torch.zeros(
        batch * pages, page_kv, 1, dim + 4, dtype=torch.uint8, device="cuda"
    )
    values = torch.randn(batch * pages, page_kv, 1, dim, device="cuda")
    kv_cache[..., :dim] = values.to(torch.float8_e4m3fn).view(torch.uint8)
    scale = torch.full((1,), 0.125, device="cuda")
    kv_cache[..., dim:] = scale.view(torch.uint8).expand(kv_cache[..., dim:].shape)
    block_table = torch.stack(
        [
            torch.arange(pages, dtype=torch.int32, device="cuda") + i * pages
            for i in range(batch)
        ]
    )
    context = torch.full(
        (batch, next_n),
        (pages - 2) * page_kv + 1,
        dtype=torch.int32,
        device="cuda",
    )
    q = torch.randn(batch, next_n, heads, dim, device="cuda").to(torch.float8_e4m3fn)
    weights = torch.randn(batch * next_n, heads, device="cuda")
    return q, kv_cache, weights, context, block_table


def _reference_logits(q, kv_cache, weights, context, block_table, page_kv):
    from vllm.utils.deep_gemm import (
        fp8_fp4_paged_mqa_logits,
        get_paged_mqa_logits_metadata,
    )

    num_sms = torch.cuda.get_device_properties(0).multi_processor_count
    return fp8_fp4_paged_mqa_logits(
        (q, None),
        kv_cache,
        weights,
        context,
        block_table,
        get_paged_mqa_logits_metadata(context, page_kv, num_sms),
        max_model_len=block_table.shape[1] * page_kv,
    )


@pytest.mark.parametrize("batch,next_n", [(1, 1), (8, 2), (32, 4)])
def test_fused_indexer_topk_matches_the_chain(monkeypatch, batch, next_n):
    """The fused SM120 kernel selects the same top-k set as logits + top-k."""
    monkeypatch.setenv("VLLM_FLASHINFER_DSV41_SM120_FUSED_INDEXER_TOPK", "1")
    fi.sm120_fused_indexer_topk_enabled.cache_clear()
    if not fi.sm120_fused_indexer_topk_enabled():
        pytest.skip("FlashInfer has no SM120 fused DSA indexer top-k here")
    try:
        heads, dim, page_kv, pages, topk = 32, 128, 64, 12, 512
        q, kv_cache, weights, context, block_table = _fused_indexer_inputs(
            batch, next_n, pages, page_kv, heads, dim
        )
        logits = _reference_logits(q, kv_cache, weights, context, block_table, page_kv)
        out = torch.empty(batch * next_n, topk, dtype=torch.int32, device="cuda")
        fi.flashinfer_dsa_indexer_det_topk(
            q,
            kv_cache,
            weights,
            None,
            None,
            top_k=topk,
            indices=out,
            return_scores=False,
            backend="sm120",
            block_table=block_table,
            context_lens=context,
        )
        for row in range(batch * next_n):
            visible = int(context.reshape(-1)[row])
            expected = set(torch.topk(logits[row, :visible], topk).indices.tolist())
            assert set(out[row].tolist()) - {-1} == expected
    finally:
        monkeypatch.delenv("VLLM_FLASHINFER_DSV41_SM120_FUSED_INDEXER_TOPK")
        fi.sm120_fused_indexer_topk_enabled.cache_clear()


def test_fused_indexer_topk_prefill_matches_the_chain(monkeypatch):
    """The ragged SM120 form selects the same prefill top-k set as the chain."""
    from vllm.model_executor.layers.indexer_topk import get_indexer_topk
    from vllm.utils.deep_gemm import fp8_fp4_mqa_logits
    from vllm.v1.attention.backends.mla.indexer import build_prefill_chunk_metadata

    monkeypatch.setenv("VLLM_FLASHINFER_DSV41_SM120_FUSED_INDEXER_TOPK_PREFILL", "1")
    fi.sm120_fused_indexer_topk_prefill_enabled.cache_clear()
    if not fi.sm120_fused_indexer_topk_prefill_enabled():
        pytest.skip("FlashInfer has no SM120 fused DSA indexer top-k here")
    try:
        torch.manual_seed(0)
        tokens, keys, heads, dim, topk = 64, 128, 32, 128, 512
        q = torch.randn(tokens, heads, dim, device="cuda").to(torch.float8_e4m3fn)
        k = torch.randn(keys, dim, device="cuda").to(torch.float8_e4m3fn)
        k_scale = torch.full((keys, 1), 0.125, device="cuda")
        w = torch.randn(tokens, heads, device="cuda")
        query_start_loc = torch.tensor([0, tokens], dtype=torch.int32, device="cuda")
        query_start_loc_cpu = torch.tensor([0, tokens], dtype=torch.int32)
        uncompressed = torch.tensor([keys], dtype=torch.int32, device="cuda")
        compressed = torch.tensor([keys], dtype=torch.int32, device="cuda")
        compressed_cpu = torch.tensor([keys], dtype=torch.int32)
        block_table = torch.zeros(1, 2, dtype=torch.int32, device="cuda")
        chunk = build_prefill_chunk_metadata(
            0,
            1,
            query_start_loc,
            query_start_loc_cpu,
            uncompressed,
            compressed,
            compressed_cpu,
            block_table,
            compress_ratio=1,
            query_slice=slice(0, tokens),
        )
        assert chunk is not None
        assert chunk.cu_seqlens_q is not None
        assert chunk.q_causal_offsets is not None

        logits = fp8_fp4_mqa_logits(
            (q, None),
            (k, k_scale.squeeze(-1)),
            w,
            chunk.cu_seqlen_ks,
            chunk.cu_seqlen_ke,
            chunk.max_seqlen_k,
        )
        dense = torch.empty(tokens, topk, dtype=torch.int32, device="cuda")
        get_indexer_topk("persistent").forward_prefill(
            logits, None, chunk.cu_seqlen_ke - chunk.cu_seqlen_ks, dense, topk
        )

        fused = torch.empty(tokens, topk, dtype=torch.int32, device="cuda")
        fi.flashinfer_dsa_indexer_det_topk(
            q,
            k,
            w,
            chunk.cu_seqlens_q,
            chunk.cu_seq_lens,
            top_k=topk,
            q_causal_offsets=chunk.q_causal_offsets,
            ratio=chunk.compress_ratio,
            k_scale=k_scale.squeeze(-1),
            backend="sm120",
            indices=fused,
            return_scores=False,
        )
        for row in range(tokens):
            assert set(fused[row].tolist()) - {-1} == set(dense[row].tolist()) - {-1}
    finally:
        monkeypatch.delenv("VLLM_FLASHINFER_DSV41_SM120_FUSED_INDEXER_TOPK_PREFILL")
        fi.sm120_fused_indexer_topk_prefill_enabled.cache_clear()


def _fused_indexer_inputs_mxfp4(batch, next_n, pages, page_kv, heads, dim):
    from tests.kernels.test_fused_deepseek_v32_norm_rope import e2m1_pairs, mxfp4_quant

    def mxfp4_quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        codes, scales = mxfp4_quant(x)
        return e2m1_pairs(codes), scales

    torch.manual_seed(0)
    rows = batch * next_n
    q_f = torch.randn(batch, next_n, heads, dim, device="cuda") * 0.5
    q_packed, q_scales = mxfp4_quantize(q_f)
    q_scale = q_scales.view(torch.int32).squeeze(-1)
    k_f = torch.randn(batch * pages, page_kv, 1, dim, device="cuda") * 0.5
    k_packed, k_scales = mxfp4_quantize(k_f)
    # The page is segregated: `page_kv` 64-byte value rows, then their
    # `page_kv` 4-byte ue8m0 scale rows (what indexer_k_store writes).
    kv_cache = torch.zeros(
        batch * pages, page_kv, 1, dim // 2 + 4, dtype=torch.uint8, device="cuda"
    )
    flat = kv_cache.view(batch * pages, -1)
    flat[:, : page_kv * (dim // 2)] = k_packed.reshape(batch * pages, -1)
    flat[:, page_kv * (dim // 2) :] = k_scales.reshape(batch * pages, -1)
    block_table = torch.stack(
        [
            torch.arange(pages, dtype=torch.int32, device="cuda") + i * pages
            for i in range(batch)
        ]
    )
    context = torch.full(
        (batch, next_n),
        (pages - 2) * page_kv + 1,
        dtype=torch.int32,
        device="cuda",
    )
    weights = torch.randn(rows, heads, device="cuda")
    return q_packed, q_scale, kv_cache, weights, context, block_table


@pytest.mark.parametrize("batch,next_n", [(1, 1), (8, 2), (32, 4)])
def test_fused_indexer_topk_matches_the_chain_mxfp4(monkeypatch, batch, next_n):
    """The MXFP4 fused kernel selects the same top-k set as logits + top-k."""
    from vllm.utils.deep_gemm import (
        fp8_fp4_paged_mqa_logits,
        get_paged_mqa_logits_metadata,
    )

    monkeypatch.setenv("VLLM_FLASHINFER_DSV41_SM120_FUSED_INDEXER_TOPK", "1")
    fi.sm120_fused_indexer_topk_enabled.cache_clear()
    if not fi.sm120_fused_indexer_topk_enabled():
        pytest.skip("FlashInfer has no SM120 fused DSA indexer top-k here")
    try:
        heads, dim, page_kv, pages, topk = 32, 128, 64, 12, 512
        q, q_scale, kv_cache, weights, context, block_table = (
            _fused_indexer_inputs_mxfp4(batch, next_n, pages, page_kv, heads, dim)
        )
        num_sms = torch.cuda.get_device_properties(0).multi_processor_count
        logits = fp8_fp4_paged_mqa_logits(
            (q.view(torch.int8), q_scale),
            kv_cache,
            weights,
            context,
            block_table,
            get_paged_mqa_logits_metadata(context, page_kv, num_sms),
            max_model_len=block_table.shape[1] * page_kv,
        )
        out = torch.empty(batch * next_n, topk, dtype=torch.int32, device="cuda")
        fi.flashinfer_dsa_indexer_det_topk(
            q.view(torch.int8),
            kv_cache,
            weights,
            None,
            None,
            top_k=topk,
            q_scale=q_scale,
            indices=out,
            return_scores=False,
            backend="sm120",
            block_table=block_table,
            context_lens=context,
        )
        for row in range(batch * next_n):
            visible = int(context.reshape(-1)[row])
            expected = set(torch.topk(logits[row, :visible], topk).indices.tolist())
            assert set(out[row].tolist()) - {-1} == expected
    finally:
        monkeypatch.delenv("VLLM_FLASHINFER_DSV41_SM120_FUSED_INDEXER_TOPK")
        fi.sm120_fused_indexer_topk_enabled.cache_clear()


def test_fused_indexer_candidate_source_matches_select_candidate_blocks(monkeypatch):
    """The fused kernel's `candidate_out` matches the chain's block selection."""
    from vllm.model_executor.kernels.attention.dsa.candidate_blocks import (
        select_candidate_blocks,
    )

    monkeypatch.setenv("VLLM_FLASHINFER_DSV41_SM120_FUSED_INDEXER_TOPK", "1")
    fi.sm120_fused_indexer_topk_enabled.cache_clear()
    if not fi.sm120_fused_indexer_topk_enabled():
        pytest.skip("FlashInfer has no SM120 fused DSA indexer top-k here")
    try:
        batch, next_n, heads, dim, page_kv, pages = 8, 1, 32, 128, 64, 12
        topk, block_size, topk_blocks = 512, 8, 8
        q, kv_cache, weights, context, block_table = _fused_indexer_inputs(
            batch, next_n, pages, page_kv, heads, dim
        )
        logits = _reference_logits(q, kv_cache, weights, context, block_table, page_kv)
        rows = batch * next_n
        expected = torch.full((rows, topk_blocks), -1, dtype=torch.int32, device="cuda")
        select_candidate_blocks(
            logits,
            None,
            context.reshape(-1),
            topk_blocks,
            block_size,
            expected,
        )
        out = torch.empty(rows, topk, dtype=torch.int32, device="cuda")
        candidates = torch.empty(rows, topk_blocks, dtype=torch.int32, device="cuda")
        fi.flashinfer_dsa_indexer_det_topk(
            q,
            kv_cache,
            weights,
            None,
            None,
            top_k=topk,
            indices=out,
            return_scores=False,
            backend="sm120",
            block_table=block_table,
            context_lens=context,
            candidate_out=candidates,
            candidate_block_size=block_size,
        )
        for row in range(rows):
            assert set(candidates[row].tolist()) - {-1} == (
                set(expected[row].tolist()) - {-1}
            )
    finally:
        monkeypatch.delenv("VLLM_FLASHINFER_DSV41_SM120_FUSED_INDEXER_TOPK")
        fi.sm120_fused_indexer_topk_enabled.cache_clear()


def test_fp8_cache_writer_matches_triton_writer(monkeypatch):
    from vllm.models.deepseek_v41.common.ops.fused_compress_quant_cache import (
        rope_quant_insert,
    )

    if not fi.has_flashinfer_dsv41_fp8_cache_writer():
        pytest.skip("FlashInfer has no DSv4.1 FP8 record writer here")
    torch.manual_seed(0)
    tokens, ratio, pages, page_tokens = 24, 2, 8, 32
    latent = (torch.randn(tokens, 512, device="cuda") * 3).to(torch.bfloat16)
    positions = torch.randint(0, 4096, (tokens,), dtype=torch.int64, device="cuda")
    positions[:8] = (
        torch.arange(8, dtype=torch.int64, device="cuda") * ratio + ratio - 1
    )
    cos_sin = torch.randn(4096, 64, device="cuda")
    slots = torch.randperm(pages * page_tokens, device="cuda")[:tokens]
    slots = slots.to(torch.int32).contiguous()
    slots[::7] = -1

    def write(enabled: bool) -> torch.Tensor:
        monkeypatch.setenv(
            "VLLM_FLASHINFER_DSV41_SM120_FP8_CACHE_WRITER",
            "1" if enabled else "0",
        )
        fi.dsv41_fp8_cache_writer_enabled.cache_clear()
        cache = torch.zeros(pages, page_tokens, 528, dtype=torch.uint8, device="cuda")
        rope_quant_insert(
            latent.clone(),
            positions.clone(),
            cos_sin,
            cache,
            slots.clone(),
            ratio,
            footer_scale=False,
        )
        torch.cuda.synchronize()
        return cache

    try:
        reference = write(False)
        written = write(True)
    finally:
        monkeypatch.delenv("VLLM_FLASHINFER_DSV41_SM120_FP8_CACHE_WRITER")
        fi.dsv41_fp8_cache_writer_enabled.cache_clear()

    # The shared rotation kernel rounds to BF16 before FlashInfer quantizes,
    # so the RoPE dims can be one e4m3 ULP off; NoPE values and every group
    # scale must match exactly.
    assert torch.equal(reference[..., :448], written[..., :448])
    assert torch.equal(reference[..., 512:], written[..., 512:])
    rope = reference[..., 448:512].to(torch.int16) - written[..., 448:512]
    assert int(rope.abs().max()) <= 1
