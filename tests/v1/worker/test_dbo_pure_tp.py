# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DBO under tensor parallelism on one DP rank (with or without EP), without GPUs."""

import dataclasses
import threading
from types import SimpleNamespace

import pytest
import torch

import vllm.distributed.parallel_state as parallel_state
import vllm.v1.worker.ubatching as ubatching
import vllm.v1.worker.workspace as workspace
from vllm.config import CUDAGraphMode, ParallelConfig, VllmConfig
from vllm.config.kernel import bind_passthrough_all2all_backend
from vllm.sequence import IntermediateTensors
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    CudaGraphManager,
)
from vllm.v1.worker.gpu.dp_utils import dispatch_cg_and_sync_dp
from vllm.v1.worker.gpu.ubatch_utils import adjacent_rows, merge_ubatch_outputs


def test_merge_tensors_concatenates_along_tokens():
    a, b = torch.arange(6.0).view(3, 2), torch.arange(6.0, 10.0).view(2, 2)
    assert torch.equal(merge_ubatch_outputs([a, b]), torch.cat([a, b]))


def test_merge_recurses_into_tuples_and_lists():
    # EAGLE3 returns (hidden, aux); DSpark returns (hidden, [aux, ...]).
    h = [torch.full((2, 4), float(i)) for i in range(2)]
    aux = [
        [torch.full((2, 3), 10.0 + i), torch.full((2, 5), 20.0 + i)] for i in range(2)
    ]
    merged = merge_ubatch_outputs([(h[0], aux[0]), (h[1], aux[1])])
    assert isinstance(merged, tuple) and isinstance(merged[1], list)
    assert torch.equal(merged[0], torch.cat(h))
    assert torch.equal(merged[1][0], torch.cat([aux[0][0], aux[1][0]]))
    assert torch.equal(merged[1][1], torch.cat([aux[0][1], aux[1][1]]))


def test_merge_keeps_none_and_intermediate_tensors():
    assert merge_ubatch_outputs([None, None]) is None
    parts = [
        IntermediateTensors({"hidden_states": torch.ones(2, 4) * i}) for i in range(2)
    ]
    merged = merge_ubatch_outputs(parts)
    assert merged["hidden_states"].shape == (4, 4)


def test_adjacent_rows_is_a_view_only_for_consecutive_rows():
    """A model that writes each micro-batch's rows in place into one buffer
    gets that buffer back from the merge; anything else is concatenated."""
    buf = torch.arange(24.0).reshape(6, 4)
    merged = adjacent_rows([buf[:2], buf[2:5]])
    assert merged is not None
    assert merged.data_ptr() == buf.data_ptr()
    assert torch.equal(merged, buf[:5])
    assert adjacent_rows([buf[:2], buf[3:5]]) is None  # gap
    assert adjacent_rows([buf[2:4], buf[:2]]) is None  # out of order
    assert adjacent_rows([buf[:2], torch.zeros(2, 4)]) is None  # other buffer
    split = merge_ubatch_outputs([buf[:2], buf[3:]])
    assert torch.equal(split, torch.cat([buf[:2], buf[3:]]))


def _parallel_config(tp=4, dp=1, ep=False, dbo=True, schedule=None, sp_moe=False, pp=1):
    # An explicit backend skips the GPU count check: CI may run this on one GPU.
    return ParallelConfig(
        tensor_parallel_size=tp,
        data_parallel_size=dp,
        pipeline_parallel_size=pp,
        enable_expert_parallel=ep,
        enable_dbo=dbo,
        dbo_schedule=schedule,
        distributed_executor_backend="mp",
        **(
            dict(
                all2all_backend="allgather_reducescatter",
                enable_sequence_parallel_moe=True,
            )
            if sp_moe
            else {}
        ),
    )


@pytest.mark.parametrize(
    ("tp", "dp", "ep", "schedule"),
    [
        (4, 1, False, "all-reduce-overlap"),
        (4, 2, False, "dispatch-combine-overlap"),
        (4, 1, True, "dispatch-combine-overlap"),
        (4, 2, True, "dispatch-combine-overlap"),
        (1, 1, False, "dispatch-combine-overlap"),
    ],
)
def test_default_dbo_schedule(tp, dp, ep, schedule):
    assert _parallel_config(tp, dp, ep).dbo_schedule == schedule


@pytest.mark.parametrize(
    "kwargs",
    [dict(dp=2), dict(dp=2, ep=True), dict(ep=True, sp_moe=True), dict(tp=1)],
)
def test_all_reduce_overlap_rejected_outside_single_dp_rank_tp(kwargs):
    with pytest.raises(ValueError, match="all-reduce-overlap"):
        _parallel_config(schedule="all-reduce-overlap", **kwargs)


@pytest.mark.parametrize(
    ("ep", "schedule"),
    [
        (False, "dispatch-combine-overlap"),
        (True, "all-reduce-overlap"),
    ],
)
def test_explicit_dbo_schedule_is_kept(ep, schedule):
    config = _parallel_config(ep=ep, schedule=schedule)
    assert config.dbo_schedule == schedule


@pytest.mark.parametrize("dbo", [False, True])
def test_dflash_draft_at_tp1_reresolves_dbo_schedule(dbo):
    """A TP-1 DFlash draft under a pure-TP target re-resolves the schedule for
    its own topology; the target keeps all-reduce-overlap."""
    from vllm.v1.worker.gpu.spec_decode.dflash.utils import draft_parallel_config

    target = _parallel_config(tp=8, dbo=dbo)
    assert target.dbo_schedule == "all-reduce-overlap"
    draft = draft_parallel_config(target, 1)
    assert draft.tensor_parallel_size == 1
    assert draft.dbo_schedule == "dispatch-combine-overlap"
    assert target.dbo_schedule == "all-reduce-overlap"
    assert draft_parallel_config(target, 8) is target


def _config(
    tp=4,
    dp=1,
    ep=False,
    spec=False,
    mm=False,
    enc_dec=False,
    schedule=None,
    pp=1,
):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            is_multimodal_model=mm,
            is_encoder_decoder=enc_dec,
            is_hybrid=False,
            architecture="ErgoForCausalLM",
            hf_text_config=SimpleNamespace(enable_ihc=False),
        ),
        kernel_config=SimpleNamespace(moe_backend="auto"),
        parallel_config=_parallel_config(tp, dp, ep, schedule=schedule, pp=pp),
        lora_config=None,
        speculative_config=object() if spec else None,
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL),
        is_mm_encoder_only=False,
    )


@pytest.mark.parametrize(
    ("kwargs", "rejected"),
    [
        # non-EP TP on one DP rank: the vision encoder runs outside the split
        (dict(mm=True), None),
        (dict(spec=True, mm=True), None),
        # text-only TP+EP on one DP rank opting into all-reduce-overlap
        (dict(ep=True, schedule="all-reduce-overlap"), None),
        (dict(ep=True, spec=True, schedule="all-reduce-overlap"), None),
        # each pipeline stage splits on its own under all-reduce-overlap
        (dict(pp=2), None),
        (dict(pp=2, ep=True, schedule="all-reduce-overlap"), None),
        # multimodal + EP, DP>1, or TP=1 stay rejected
        (dict(mm=True, dp=2), "multimodal"),
        (dict(mm=True, ep=True), "multimodal"),
        (dict(mm=True, ep=True, schedule="all-reduce-overlap"), "multimodal"),
        (dict(mm=True, dp=2, ep=True), "multimodal"),
        (dict(pp=2, dp=2), "pipeline parallelism"),
        (dict(pp=2, ep=True), "pipeline parallelism"),
        (dict(mm=True, tp=1), "multimodal"),
        # encoder-decoder models stay out under pure TP too
        (dict(enc_dec=True), "multimodal"),
    ],
)
def test_dbo_unsupported_features(kwargs, rejected):
    unsupported = VllmConfig._get_dbo_unsupported_features(_config(**kwargs))
    if rejected is None:
        assert unsupported == []
    else:
        assert any(rejected in u for u in unsupported), unsupported


@pytest.mark.parametrize("backend", ["flashinfer_moe_ep_cutedsl", "deep_gemm_mega_moe"])
def test_tp_ep_dbo_rejects_backend_owned_communication(backend):
    cfg = _config(ep=True, schedule="all-reduce-overlap")
    cfg.kernel_config.moe_backend = backend
    cfg.parallel_config.all2all_backend = "allgather_reducescatter"
    bind_passthrough_all2all_backend(backend, cfg.parallel_config)
    unsupported = VllmConfig._get_dbo_unsupported_features(cfg)
    assert any("megakernels" in reason for reason in unsupported)


@pytest.mark.parametrize("ep", [False, True])
@pytest.mark.parametrize("arch", ["HYV4ForCausalLM", "HYV4VLForConditionalGeneration"])
def test_all_reduce_overlap_rejects_ihc_sequence_parallel(ep, arch):
    cfg = _config(
        ep=ep,
        mm=(arch == "HYV4VLForConditionalGeneration" and not ep),
        schedule="all-reduce-overlap" if ep else None,
    )
    cfg.model_config.architecture = arch
    assert not VllmConfig._get_dbo_unsupported_features(cfg)
    cfg.model_config.hf_text_config.enable_ihc = True
    unsupported = VllmConfig._get_dbo_unsupported_features(cfg)
    assert any("sequence parallelism" in reason for reason in unsupported)


@pytest.mark.parametrize("ep", [False, True])
@pytest.mark.parametrize("arch", ["DeepseekV32ForCausalLM", "GlmMoeDsaForCausalLM"])
def test_all_reduce_overlap_rejects_cuda_residual_sequence_parallel(
    monkeypatch, ep, arch
):
    from vllm import envs
    from vllm.platforms import current_platform

    cfg = _config(ep=ep, schedule="all-reduce-overlap" if ep else None)
    cfg.model_config.architecture = arch
    monkeypatch.setattr(type(current_platform), "is_cuda", lambda self: True)
    monkeypatch.setattr(envs, "VLLM_RESIDUAL_SP_MIN_TOKENS", 1024)
    unsupported = VllmConfig._get_dbo_unsupported_features(cfg)
    assert any("sequence parallelism" in reason for reason in unsupported)
    monkeypatch.setattr(envs, "VLLM_RESIDUAL_SP_MIN_TOKENS", 0)
    assert not VllmConfig._get_dbo_unsupported_features(cfg)


def _parallel(threshold_prefill=8192, threshold_decode=32768):
    return SimpleNamespace(
        use_ubatching=True,
        dbo_schedule="all-reduce-overlap",
        num_ubatches=2,
        dbo_prefill_token_threshold=threshold_prefill,
        dbo_decode_token_threshold=threshold_decode,
    )


@pytest.mark.parametrize(
    (
        "num_tokens",
        "uniform_decode",
        "allow",
        "need_eager",
        "expected_mode",
        "expected_ubatches",
    ),
    [
        # prefill above its threshold: split
        (16384, False, True, True, CUDAGraphMode.NONE, 2),
        # below: whole
        (4096, False, True, True, CUDAGraphMode.NONE, 1),
        # a decode step uses the decode threshold
        (16384, True, True, True, CUDAGraphMode.NONE, 1),
        # the caller did not allow a split
        (16384, False, False, True, CUDAGraphMode.NONE, 1),
        # decode at/above threshold with a FULL graph: its microbatched twin
        (32768, True, True, False, CUDAGraphMode.FULL, 2),
        # decode below threshold with FULL graph candidate: keep FULL graph
        (16384, True, True, False, CUDAGraphMode.FULL, 1),
    ],
)
def test_single_dp_rank_splits_on_its_own(
    num_tokens,
    uniform_decode,
    allow,
    need_eager,
    expected_mode,
    expected_ubatches,
):
    cg_manager = None
    if not need_eager:
        full_desc = BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.FULL,
            num_tokens=num_tokens,
            num_reqs=num_tokens,
            uniform_token_count=1,
        )
        cg_manager = SimpleNamespace(
            dispatch=lambda *args, num_ubatches=1, **kwargs: dataclasses.replace(
                full_desc, num_ubatches=num_ubatches
            )
        )
    desc, sync = dispatch_cg_and_sync_dp(
        cg_manager,  # type: ignore[arg-type]
        num_reqs=2 if need_eager else num_tokens,
        num_tokens=num_tokens,
        uniform_token_count=None if need_eager else 1,
        dp_size=1,
        dp_rank=0,
        need_eager=need_eager,
        parallel_config=_parallel(),
        allow_ubatching=allow,
        uniform_decode=uniform_decode,
    )
    assert sync is None
    assert desc.num_ubatches == expected_ubatches
    assert desc.cg_mode == expected_mode


def test_single_dp_rank_full_decode_stays_whole_without_a_twin():
    full_desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL,
        num_tokens=32768,
        num_reqs=32768,
        uniform_token_count=1,
    )

    def dispatch(num_reqs, num_tokens, *args, num_ubatches=1, **kwargs):
        if num_ubatches == 1:
            return full_desc
        return BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.NONE,
            num_tokens=num_tokens,
            num_reqs=num_reqs,
            num_ubatches=num_ubatches,
        )

    desc, _ = dispatch_cg_and_sync_dp(
        SimpleNamespace(dispatch=dispatch),  # type: ignore[arg-type]
        num_reqs=32768,
        num_tokens=32768,
        uniform_token_count=1,
        dp_size=1,
        dp_rank=0,
        need_eager=False,
        parallel_config=_parallel(),
        allow_ubatching=True,
        uniform_decode=True,
    )
    assert desc == full_desc


@pytest.mark.parametrize("schedule", ["all-reduce-overlap", "dispatch-combine-overlap"])
@pytest.mark.parametrize("dp_size", [1, 2])
def test_ubatch_twin_is_captured_under_every_schedule(schedule, dp_size):
    # On one DP rank, all-reduce-overlap dispatches FULL decode batches to it.
    full_desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL,
        num_tokens=32,
        num_reqs=32,
        uniform_token_count=1,
    )
    mgr = CudaGraphManager.__new__(CudaGraphManager)
    mgr.ubatch_runner = object()  # type: ignore[assignment]
    mgr.vllm_config = SimpleNamespace(  # type: ignore[assignment]
        parallel_config=SimpleNamespace(
            use_ubatching=True,
            dbo_schedule=schedule,
            data_parallel_size=dp_size,
            num_ubatches=2,
            dbo_decode_token_threshold=32,
            dbo_prefill_token_threshold=256,
        )
    )
    twin = mgr._maybe_ubatch_twin(full_desc)
    assert twin is not None and twin.num_ubatches == 2


@pytest.mark.parametrize(("num_ubatches", "expected"), [(1, 0), (2, 1)])
def test_workspace_id_shared_across_microbatches(monkeypatch, num_ubatches, expected):
    # TP-only DBO on the V2 runner keeps one workspace set.
    monkeypatch.setattr(workspace, "dbo_current_ubatch_id", lambda: 1)
    manager = workspace.WorkspaceManager(
        torch.device("cpu"), num_ubatches=num_ubatches, num_lanes=1
    )
    assert manager._get_workspace_id() == expected


def _ubatch_contexts(schedule):
    return ubatching.make_ubatch_contexts(
        num_micro_batches=2,
        compute_stream=object(),
        comm_stream=object(),
        forward_contexts=[object(), object()],  # type: ignore[list-item]  # stand-ins
        ready_barrier=threading.Barrier(3),
        schedule=schedule,
    )


def test_dbo_enabled_for_a_schedule(monkeypatch):
    # Checks that belong to one schedule (the MoE all-to-all hand-off) must
    # not fire under another.
    monkeypatch.setattr(ubatching, "_SCHEDULE", None)
    _ubatch_contexts("all-reduce-overlap")
    assert not ubatching.dbo_enabled("all-reduce-overlap")
    monkeypatch.setattr(ubatching, "_THREAD_ID_TO_CONTEXT", {0: 0})
    assert ubatching.dbo_enabled()
    assert ubatching.dbo_enabled("all-reduce-overlap")
    assert not ubatching.dbo_enabled("dispatch-combine-overlap")


def test_all_reduce_hand_off_is_a_no_op_under_another_schedule(monkeypatch):
    monkeypatch.setattr(ubatching, "_SCHEDULE", None)
    ctx = _ubatch_contexts("dispatch-combine-overlap")[0]
    # The streams are stand-ins: a hand-off that ran would raise.
    ctx.switch_to_comm_sync("all-reduce-overlap")
    ctx.yield_and_switch_from_comm_to_compute("all-reduce-overlap")
    assert ctx.current_stream is ctx.compute_stream


@pytest.mark.parametrize("is_tp_group", [True, False])
def test_all_reduce_uses_device_communicator_outside_a_microbatch(
    monkeypatch, is_tp_group
):
    # A step that is not split takes the normal all-reduce.
    monkeypatch.setattr(ubatching, "_THREAD_ID_TO_CONTEXT", {})
    group = parallel_state.GroupCoordinator.__new__(parallel_state.GroupCoordinator)
    group.device_communicator = SimpleNamespace(all_reduce=lambda x: x + 1)
    monkeypatch.setattr(parallel_state, "_TP", group if is_tp_group else None)
    x = torch.ones(2)
    assert torch.equal(group._all_reduce_out_place(x), x + 1)


def test_failing_microbatch_stops_its_sibling(monkeypatch):
    # A microbatch that raises must not leave its sibling parked on a hand-off
    # (the step would hang); the sibling fails at its next hand-off instead.
    stream = object()
    monkeypatch.setattr(ubatching, "current_stream", lambda: stream)
    monkeypatch.setattr(ubatching.forward_context, "_forward_context", None)
    barrier = threading.Barrier(3)
    ctxs = ubatching.make_ubatch_contexts(
        num_micro_batches=2,
        compute_stream=stream,
        comm_stream=stream,
        forward_contexts=[object(), object()],  # type: ignore[list-item]  # stand-ins
        ready_barrier=barrier,
        schedule="all-reduce-overlap",
    )
    errors: dict[int, BaseException] = {}

    def run(ctx):
        try:
            with ctx:
                if ctx.id == 1:
                    raise ValueError("out of memory")
                ctx.yield_()
        except BaseException as e:  # noqa: BLE001
            errors[ctx.id] = e

    threads = [threading.Thread(target=run, args=(ctx,)) for ctx in ctxs]
    for thread in threads:
        thread.start()
    barrier.wait()
    ctxs[0].cpu_wait_event.set()
    for thread in threads:
        thread.join(timeout=10)
    assert not any(thread.is_alive() for thread in threads)
    assert isinstance(errors[1], ValueError)
    assert isinstance(errors[0], RuntimeError)
    assert not ubatching.dbo_enabled()
