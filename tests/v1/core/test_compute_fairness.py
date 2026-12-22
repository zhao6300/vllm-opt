# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adaptive compute fairness between local prefill and decode."""

import pytest

from vllm.config.scheduler import SchedulerConfig
from vllm.v1.core.sched.compute_fairness import PrefillComputeShareController


def _make_scheduler(tmp_path, **kwargs):
    from transformers import OPTConfig

    from tests.v1.core.utils import create_scheduler

    OPTConfig(
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        ffn_dim=32,
        max_position_embeddings=128,
        vocab_size=100,
        word_embed_proj_dim=16,
    ).save_pretrained(tmp_path)
    return create_scheduler(
        model=str(tmp_path),
        skip_tokenizer_init=True,
        **kwargs,
    )


def test_fixed_share_charges_each_class_by_its_share():
    controller = PrefillComputeShareController(0.4)
    # Both classes start at zero virtual runtime; decode is selected first.
    assert controller.select(decode_runnable=True, prefill_runnable=True) == "decode"
    controller.dispatch("decode", contended=True)
    controller.record("decode", 1.0, contended=True)
    assert controller.decode_virtual_runtime == pytest.approx(1.0 / 0.6)
    # Prefill is now behind and takes the next quantum.
    assert controller.select(decode_runnable=True, prefill_runnable=True) == "prefill"
    controller.dispatch("prefill", contended=True)
    controller.record("prefill", 2.0, contended=True, scheduled_tokens=1000)
    assert controller.prefill_virtual_runtime == pytest.approx(2.0 / 0.4)
    assert controller.prefill_seconds_per_token == pytest.approx(0.002)
    # Decode is behind again.
    assert controller.select(decode_runnable=True, prefill_runnable=True) == "decode"


def test_uncontended_service_is_not_charged():
    controller = PrefillComputeShareController(0.4)
    controller.dispatch("prefill", contended=False)
    controller.record("prefill", 2.0, contended=False, scheduled_tokens=100)
    assert controller.prefill_virtual_runtime == 0.0
    assert controller.prefill_seconds_per_token is None


def test_auto_share_tracks_pressure_within_bounds():
    controller = PrefillComputeShareController("auto", "responsive")
    assert controller.effective_prefill_compute_share == 0.4
    # Seed measured costs so the controller can adjust.
    controller.last_decode_seconds = 0.02
    controller.last_prefill_seconds = 0.5
    controller.prefill_seconds_per_token = 0.001
    now = 10.0
    controller.observe_demand(
        prefill_pressure=2.0,
        local_prefill_backlog_tokens=1000,
        decode_runnable=True,
        prefill_runnable=True,
        now=now,
    )
    controller.observe_demand(
        prefill_pressure=2.0,
        local_prefill_backlog_tokens=1000,
        decode_runnable=True,
        prefill_runnable=True,
        now=now + 1.0,
    )
    assert 0.2 <= controller.effective_prefill_compute_share <= 0.8
    assert controller.effective_prefill_compute_share > 0.4


def test_share_threshold_requires_a_slow_decode():
    controller = PrefillComputeShareController(0.4, decode_threshold_seconds=0.03)
    assert not controller.share_active()
    controller.last_decode_interval_seconds = 0.02
    assert not controller.share_active()
    controller.last_decode_interval_seconds = 0.04
    assert controller.share_active()
    assert PrefillComputeShareController(0.4).share_active()


def test_half_life_requires_auto_share():
    with pytest.raises(ValueError, match="requires prefill_compute_share='auto'"):
        PrefillComputeShareController(0.4, "smooth")


def test_config_rejects_half_life_without_auto():
    with pytest.raises(ValueError, match="requires"):
        SchedulerConfig(
            max_model_len=1024,
            is_encoder_decoder=False,
            prefill_compute_share=0.4,
            prefill_compute_half_life="smooth",
        )


def test_config_rejects_share_with_prefill_cadence():
    with pytest.raises(ValueError, match="cannot be combined"):
        SchedulerConfig(
            max_model_len=1024,
            is_encoder_decoder=False,
            prefill_compute_share=0.4,
            prefill_schedule_interval=2,
        )


def test_config_ignores_share_knobs_when_the_share_is_off(monkeypatch):
    from vllm import envs

    monkeypatch.setattr(envs, "VLLM_PREFILL_COMPUTE_SHARE", "")
    config = SchedulerConfig(
        max_model_len=1024,
        is_encoder_decoder=False,
        prefill_compute_half_life="smooth",
        prefill_compute_decode_ms=30.0,
        max_num_prefill_tokens_per_step=64,
    )
    assert config.prefill_compute_share is None
    assert config.prefill_compute_half_life is None
    assert config.prefill_compute_decode_ms == 0.0
    assert config.max_num_prefill_tokens_per_step == 0


def test_env_off_ignores_a_leftover_decode_threshold(monkeypatch):
    from vllm import envs

    monkeypatch.setattr(envs, "VLLM_PREFILL_COMPUTE_SHARE", "off")
    monkeypatch.setattr(envs, "VLLM_PREFILL_COMPUTE_DECODE_MS", "30")
    config = SchedulerConfig(max_model_len=1024, is_encoder_decoder=False)
    assert config.prefill_compute_share is None
    assert config.prefill_compute_decode_ms == 0.0


def test_env_switch_decode_threshold(monkeypatch):
    from vllm import envs

    monkeypatch.setattr(envs, "VLLM_PREFILL_COMPUTE_SHARE", "0.4")
    monkeypatch.setattr(envs, "VLLM_PREFILL_COMPUTE_DECODE_MS", "30")
    config = SchedulerConfig(max_model_len=1024, is_encoder_decoder=False)
    assert config.prefill_compute_decode_ms == 30.0


def test_env_switch_sets_the_default(monkeypatch):
    from vllm import envs

    monkeypatch.setattr(envs, "VLLM_PREFILL_COMPUTE_SHARE", "0.4")
    monkeypatch.setattr(envs, "VLLM_PREFILL_COMPUTE_HALF_LIFE", "")
    config = SchedulerConfig(max_model_len=1024, is_encoder_decoder=False)
    assert config.prefill_compute_share == 0.4


def test_env_switch_auto_and_half_life(monkeypatch):
    from vllm import envs

    monkeypatch.setattr(envs, "VLLM_PREFILL_COMPUTE_SHARE", "auto")
    monkeypatch.setattr(envs, "VLLM_PREFILL_COMPUTE_HALF_LIFE", "responsive")
    config = SchedulerConfig(max_model_len=1024, is_encoder_decoder=False)
    assert config.prefill_compute_share == "auto"
    assert config.prefill_compute_half_life == "responsive"


def test_scheduler_defers_prefill_while_decode_is_selected(tmp_path, monkeypatch):
    from tests.v1.core.utils import create_requests
    from vllm import envs
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.request import RequestStatus

    monkeypatch.setattr(envs, "VLLM_PREFILL_COMPUTE_SHARE", "0.4")
    monkeypatch.setattr(envs, "VLLM_PREFILL_COMPUTE_HALF_LIFE", "")
    scheduler = _make_scheduler(
        tmp_path,
        max_num_seqs=2,
        max_num_batched_tokens=64,
        max_model_len=128,
    )
    assert scheduler.compute_share_controller is not None

    # Admit one short request and run its prefill to completion.
    (decode_req,) = create_requests(num_requests=1, num_tokens=8, max_tokens=100)
    scheduler.add_request(decode_req)
    output = scheduler.schedule()
    scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            req_ids=[decode_req.request_id],
            sampled_token_ids=[[0]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )
    assert decode_req.status == RequestStatus.RUNNING
    assert not decode_req.is_prefill_chunk

    # A long prefill arrives while the decode is runnable. Both classes start
    # at zero virtual runtime, so decode takes the first contended step and the
    # prefill is deferred.
    (prefill_req,) = create_requests(
        num_requests=1, num_tokens=64, max_tokens=100, req_ids=["prefill"]
    )
    scheduler.add_request(prefill_req)
    output = scheduler.schedule()
    assert output.compute_contention
    assert output.compute_service_class == "decode"
    assert prefill_req.request_id not in output.num_scheduled_tokens

    # Charge the decode quantum; prefill is behind and takes the next step.
    scheduler.record_compute_time("decode", 0.01, contended=True)
    output = scheduler.schedule()
    assert output.compute_service_class == "prefill"
    assert prefill_req.request_id in output.num_scheduled_tokens


def test_scheduler_without_compute_share_keeps_default_scheduling(tmp_path):
    from tests.v1.core.utils import create_requests
    from vllm.v1.outputs import ModelRunnerOutput

    scheduler = _make_scheduler(
        tmp_path,
        max_num_seqs=2,
        max_num_batched_tokens=64,
        max_model_len=128,
    )
    assert scheduler.compute_share_controller is None

    (decode_req,) = create_requests(num_requests=1, num_tokens=8, max_tokens=100)
    # The feature is off: the output carries no compute-fairness fields.
    scheduler.add_request(decode_req)
    output = scheduler.schedule()
    scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            req_ids=[decode_req.request_id],
            sampled_token_ids=[[0]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )

    (prefill_req,) = create_requests(
        num_requests=1, num_tokens=64, max_tokens=100, req_ids=["prefill"]
    )
    scheduler.add_request(prefill_req)
    output = scheduler.schedule()
    assert output.compute_service_class is None
    assert not output.compute_contention
    assert prefill_req.request_id in output.num_scheduled_tokens


def test_scheduler_keeps_prefill_when_decode_is_fast(tmp_path, monkeypatch):
    from tests.v1.core.utils import create_requests
    from vllm import envs
    from vllm.v1.outputs import ModelRunnerOutput

    monkeypatch.setattr(envs, "VLLM_PREFILL_COMPUTE_SHARE", "0.4")
    monkeypatch.setattr(envs, "VLLM_PREFILL_COMPUTE_HALF_LIFE", "")
    monkeypatch.setattr(envs, "VLLM_PREFILL_COMPUTE_DECODE_MS", "10000")
    scheduler = _make_scheduler(
        tmp_path,
        max_num_seqs=2,
        max_num_batched_tokens=64,
        max_model_len=128,
    )
    assert scheduler.compute_share_controller is not None
    assert not scheduler.compute_share_controller.share_active()

    (decode_req,) = create_requests(num_requests=1, num_tokens=8, max_tokens=100)
    scheduler.add_request(decode_req)
    output = scheduler.schedule()
    scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            req_ids=[decode_req.request_id],
            sampled_token_ids=[[0]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )

    (prefill_req,) = create_requests(
        num_requests=1, num_tokens=64, max_tokens=100, req_ids=["prefill"]
    )
    scheduler.add_request(prefill_req)
    output = scheduler.schedule()
    # The gate is closed, so the prefill is admitted instead of deferred; the
    # mixed step is still charged to decode so the gate can measure it.
    assert output.compute_service_class == "decode"
    assert prefill_req.request_id in output.num_scheduled_tokens
