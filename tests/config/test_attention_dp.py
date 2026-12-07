# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`attention_dp_pp_ranks` takes only layouts it can run: pipeline stages of
an expert-parallel TP group on one DP rank, with the all-gather /
reduce-scatter MoE, which it then lets run on token-sharded input."""

from types import SimpleNamespace

import pytest

from vllm.config import ParallelConfig, VllmConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.utils.argparse_utils import FlexibleArgumentParser

pytestmark = pytest.mark.cpu_test


def _parallel_config(**overrides) -> ParallelConfig:
    kwargs = dict(
        pipeline_parallel_size=2,
        tensor_parallel_size=4,
        enable_expert_parallel=True,
        all2all_backend="allgather_reducescatter",
        attention_dp_pp_ranks=[0],
        # An explicit backend skips the GPU count check.
        distributed_executor_backend="mp",
    )
    kwargs.update(overrides)
    return ParallelConfig(**kwargs)


def test_default_is_off():
    config = ParallelConfig(distributed_executor_backend="mp")
    assert config.attention_dp_pp_ranks == []
    assert not config.enable_sequence_parallel_moe


@pytest.mark.parametrize("stages", [[0], [1], [0, 1]])
def test_valid_layout_enables_sequence_parallel_moe(stages):
    config = _parallel_config(attention_dp_pp_ranks=stages)
    assert config.enable_sequence_parallel_moe
    assert config.use_sequence_parallel_moe


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        (dict(attention_dp_pp_ranks=[2]), "stages in 0..1"),
        (dict(attention_dp_pp_ranks=[0, 0]), "duplicate"),
        (dict(tensor_parallel_size=1), "tensor parallelism"),
        (dict(enable_expert_parallel=False), "expert-parallel"),
        (dict(data_parallel_size=2), "one DP rank"),
        (dict(all2all_backend="deepep_low_latency"), "allgather_reducescatter"),
        (dict(decode_context_parallel_size=2), "context parallelism"),
        (dict(enable_dbo=True), "DBO"),
    ],
)
def test_invalid_layouts_are_rejected(overrides, reason):
    with pytest.raises(ValueError, match=reason):
        _parallel_config(**overrides)


def _vllm_config(architecture="DeepseekV41ForCausalLM", kv_offloading_size=None):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(attention_dp_pp_ranks=[0]),
        model_config=SimpleNamespace(architecture=architecture),
        cache_config=SimpleNamespace(kv_offloading_size=kv_offloading_size),
        lora_config=None,
        kv_transfer_config=None,
        attention_config=SimpleNamespace(hisparse_config=None),
    )


def test_other_models_are_rejected():
    with pytest.raises(ValueError, match="DeepseekV41ForCausalLM"):
        VllmConfig._verify_attention_dp(_vllm_config("LlamaForCausalLM"))


def test_kv_offloading_is_rejected():
    """--kv-offloading-size adds its KV connector after these checks run, so
    the check must look at the offloading size itself."""
    with pytest.raises(ValueError, match="KV offloading"):
        VllmConfig._verify_attention_dp(_vllm_config(kv_offloading_size=64))


def test_supported_model_passes():
    VllmConfig._verify_attention_dp(_vllm_config())


def test_cli_flag_reaches_engine_args():
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    args = parser.parse_args(["--attention-dp-pp-ranks", "0"])
    assert EngineArgs.from_cli_args(args).attention_dp_pp_ranks == [0]
