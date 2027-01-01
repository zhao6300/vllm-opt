# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from importlib import import_module
from types import SimpleNamespace

import pytest
import torch

from vllm.models.deepseek_v41.common.pipeline import (
    get_aux_hidden_state_stages,
    get_sharing_dependencies,
    stage_entry_mhc_state,
    validate_local_sharing,
)
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.deepseek_v41 import DeepseekV41Config

pytestmark = pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")


@pytest.fixture(scope="module")
def pipeline_module():
    return import_module("vllm.models.deepseek_v41.nvidia.pipeline")


@pytest.fixture
def flash_sharing_config():
    return DeepseekV41Config(
        text_config={
            "num_hidden_layers": 40,
            "compress_ratios": [0, 0] + [2] * 18 + [1] * 20,
            "kv_source_layer_ids": [2, 8, 14, 20],
            "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
            "candidate_source_layer_id": 20,
            "candidate_topk_blocks": 32,
        },
    )


@pytest.mark.parametrize("cut", range(1, 40))
def test_every_pipeline_cut_preserves_live_sharing_sources(
    pipeline_module, flash_sharing_config, cut
):
    """Main KV, indexer K, top-k and candidate state have different lifetimes."""
    config = flash_sharing_config
    (boundary,) = pipeline_module.get_pipeline_boundaries(config, [(0, cut), (cut, 40)])
    assert boundary.kv_source == next(
        (s for s, end in zip([2, 8, 14, 20], [8, 14, 20, 40]) if s < cut < end),
        None,
    )
    index_sources = config.index_source_layer_ids
    assert boundary.index_source == next(
        (s for s, end in zip(index_sources, index_sources[1:] + [40]) if s < cut < end),
        None,
    )
    assert boundary.candidate_source == (20 if 20 < cut <= 36 else None)
    # Only index sources 24-36 read another layer's indexer K cache (layer 20's).
    assert boundary.indexer_k_source == (20 if 20 < cut <= 36 else None)


def test_pipeline_state_survives_multiple_hops(pipeline_module, flash_sharing_config):
    boundaries = pipeline_module.get_pipeline_boundaries(
        flash_sharing_config, [(0, 10), (10, 12), (12, 25), (25, 40)]
    )
    assert boundaries == (
        pipeline_module.PipelineBoundary(8, 8),
        pipeline_module.PipelineBoundary(8, 8),
        pipeline_module.PipelineBoundary(20, 24, 20, 20),
    )


@pytest.mark.parametrize(
    "ranges",
    [[], [(0, 0), (0, 40)], [(0, 10), (11, 40)], [(0, 10), (9, 40)], [(0, 39)]],
)
def test_invalid_pipeline_partition_rejected(
    pipeline_module, flash_sharing_config, ranges
):
    with pytest.raises(ValueError, match="partition all layers"):
        pipeline_module.get_pipeline_boundaries(flash_sharing_config, ranges)


def test_pipeline_cut_validates_source_topology(pipeline_module, flash_sharing_config):
    flash_sharing_config.index_source_layer_ids.remove(8)
    with pytest.raises(ValueError, match="publish index keys"):
        pipeline_module.get_pipeline_boundaries(
            flash_sharing_config, [(0, 10), (10, 40)]
        )


@pytest.mark.skip_global_cleanup
def test_stage_entry_injects_engram_before_mhc_pre(monkeypatch):
    model_module = import_module("vllm.models.deepseek_v41.nvidia.model")

    class StopAfterMhcPre(Exception):
        pass

    hidden = torch.arange(24, dtype=torch.float32).reshape(2, 4, 3)
    hashes = torch.arange(6).reshape(2, 3)
    mask = torch.tensor([True, False])
    pre_mix = torch.randn(2, 4)
    engram_calls: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]] = []
    mhc_pre_calls: list[tuple[torch.Tensor, torch.Tensor | None]] = []

    class Engram:
        layer_hash_index = 1

        def __call__(self, residual, layer_hashes, engram_mask):
            engram_calls.append((residual, layer_hashes, engram_mask))
            return residual + 10

    def mhc_pre(residual, *args, pre_mix=None, **kwargs):
        mhc_pre_calls.append((residual, pre_mix))
        raise StopAfterMhcPre

    layer = SimpleNamespace(
        mhc_stream=None,
        engram=Engram(),
        hc_attn_fn=None,
        hc_attn_scale=None,
        hc_attn_base=None,
        rms_norm_eps=1e-6,
        hc_eps=1e-6,
        hc_post_alpha=1.0,
        hc_sinkhorn_iters=1,
        attn_norm=SimpleNamespace(weight=None, variance_epsilon=1e-6),
    )
    monkeypatch.setattr(model_module, "mhc_pre_delayed_tilelang", mhc_pre)

    with pytest.raises(StopAfterMhcPre):
        model_module.DeepseekV4DecoderLayer.forward(
            layer,
            hidden,
            torch.arange(2),
            None,
            pre_mix=pre_mix,
            engram_hashes=hashes,
            engram_mask=mask,
        )

    assert len(engram_calls) == len(mhc_pre_calls) == 1
    engram_residual, layer_hashes, engram_mask = engram_calls[0]
    assert engram_residual is hidden
    assert engram_mask is mask
    torch.testing.assert_close(layer_hashes, hashes[:, 1])
    mhc_residual, mhc_pre_mix = mhc_pre_calls[0]
    torch.testing.assert_close(mhc_residual, hidden + 10)
    assert mhc_pre_mix is pre_mix


def _config():
    return SimpleNamespace(
        num_hidden_layers=40,
        compress_ratios=[0, 0] + [2] * 18 + [1] * 20,
        kv_source_layer_ids=[2, 8, 14, 20],
        index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36],
        candidate_source_layer_id=20,
        candidate_topk_blocks=2048,
    )


@pytest.mark.parametrize(
    "ranges", [[(0, 40)], [(0, 20), (20, 40)], [(0, 8), (8, 14), (14, 20), (20, 40)]]
)
def test_group_aligned_pipeline_cuts_keep_all_sources_local(ranges):
    validate_local_sharing(get_sharing_dependencies(_config(), ranges))


def test_equal_pp4_reports_cross_stage_kv_index_and_candidates():
    dependencies = get_sharing_dependencies(
        _config(), [(0, 10), (10, 20), (20, 30), (30, 40)]
    )
    cross = {
        (d.kind, d.source_layer, d.consumer_layer)
        for d in dependencies
        if d.source_stage != d.consumer_stage
    }
    assert {("kv", 8, 10), ("index", 28, 30), ("candidate", 20, 32)} <= cross
    with pytest.raises(NotImplementedError, match="source layer 8.*stage 0.*stage 1"):
        validate_local_sharing(dependencies)


@pytest.mark.parametrize("values", [[8, 2], [2, 2], [0, 2], [-1, 2], [2, 40]])
def test_invalid_source_lists_fail_before_layer_construction(values):
    config = _config()
    config.kv_source_layer_ids = values
    with pytest.raises(ValueError, match="kv_source_layer_ids"):
        get_sharing_dependencies(config, [(0, 40)])


def test_compressed_consumer_requires_an_earlier_source():
    config = _config()
    config.kv_source_layer_ids = [8, 14, 20]
    with pytest.raises(ValueError, match="layer 2 has no preceding kv source"):
        get_sharing_dependencies(config, [(0, 40)])


def test_candidate_source_must_publish_indices():
    config = _config()
    config.candidate_source_layer_id = 21
    with pytest.raises(ValueError, match="candidate source must be an index source"):
        get_sharing_dependencies(config, [(0, 40)])


PP2_RANGES = [(0, 20), (20, 40)]


def test_dspark_target_layers_are_captured_on_the_last_pp2_stage():
    # dspark_target_layer_ids=[37, 38, 39]: no PP relay needed.
    assert get_aux_hidden_state_stages((37, 38, 39), PP2_RANGES) == {
        37: 1,
        38: 1,
        39: 1,
    }


def test_stage_end_aux_belongs_to_the_stage_that_ends_there():
    # Aux id 20 is layer 19's output, captured at stage 0's end and relayed;
    # aux id 40 is the final layer output on the last stage.
    assert get_aux_hidden_state_stages((2, 20, 21, 40), PP2_RANGES) == {
        2: 0,
        20: 0,
        21: 1,
        40: 1,
    }


@pytest.mark.parametrize("layer_id", [0, -1, 41])
def test_aux_ids_outside_the_backbone_are_rejected(layer_id):
    with pytest.raises(ValueError, match="aux hidden state id"):
        get_aux_hidden_state_stages((layer_id,), PP2_RANGES)


def _mhc_post_ref(x, residual, post_layer_mix, comb_res_mix):
    # tests/kernels/mhc/test_mhc_kernels.py::mhc_post_ref
    term2 = torch.bmm(comb_res_mix.mT, residual.float())
    return (x.float().unsqueeze(-2) * post_layer_mix + term2).bfloat16()


@pytest.mark.parametrize("num_tokens", [1, 7, 128])
def test_stage_entry_state_posts_back_to_the_received_stream(num_tokens):
    """The state a later PP stage starts replay from must post to exactly the
    stream the previous stage sent, so its first layer's KV write and forward
    see the same input as without PP."""
    hc_mult, hidden = 4, 64
    received = torch.randn(num_tokens, hc_mult, hidden).bfloat16()
    pre_mix = torch.rand(num_tokens, hc_mult)

    x, residual, post_mix, res_mix = stage_entry_mhc_state(received, pre_mix)

    assert x.shape == (num_tokens, hidden) and x.dtype == received.dtype
    assert post_mix.shape == (num_tokens, hc_mult, 1)
    assert res_mix.shape == (num_tokens, hc_mult, hc_mult) and res_mix.is_contiguous()
    assert post_mix.dtype == res_mix.dtype == torch.float32
    assert residual is received
    assert torch.equal(_mhc_post_ref(x, residual, post_mix, res_mix), received)


@pytest.mark.parametrize(
    ("dp_size", "moe_backend", "env", "sharded"),
    [
        (1, "auto", "1", False),
        (2, "auto", "1", True),
        (2, "auto", "0", False),
        (2, "deep_gemm_mega_moe", "0", True),
    ],
)
def test_dp_sequence_parallel_can_be_turned_off(
    monkeypatch, dp_size, moe_backend, env, sharded
):
    """VLLM_DSV41_DP_SEQUENCE_PARALLEL=0 keeps the whole batch on each TP rank
    under DP, except with MegaMoE backends, which need sharded tokens."""
    from vllm.models.deepseek_v41.nvidia.model import _use_sequence_parallel

    monkeypatch.setenv("VLLM_DSV41_DP_SEQUENCE_PARALLEL", env)
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            enable_expert_parallel=True,
            tensor_parallel_size=2,
            data_parallel_size=dp_size,
        ),
        kernel_config=SimpleNamespace(moe_backend=moe_backend),
    )

    assert _use_sequence_parallel(vllm_config) == sharded
