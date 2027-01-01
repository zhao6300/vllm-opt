# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator
from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator


class _DefaultSpeculator(BaseSpeculator):
    def init_cudagraph_manager(self, cudagraph_mode):
        pass

    def capture(self):
        pass

    def propose(self, *args, **kwargs):
        raise NotImplementedError


class _StopDummyRun(Exception):
    pass


def _run_dummy_batch(
    speculator,
    *,
    max_num_reqs=512,
    is_profile=False,
    skip_attn=False,
):
    captured = {}

    def execute_model(scheduler_output, **kwargs):
        captured["scheduler_output"] = scheduler_output
        raise _StopDummyRun

    runner = SimpleNamespace(
        max_num_reqs=max_num_reqs,
        max_num_tokens=2048,
        max_model_len=2048,
        decode_query_len=1,
        num_speculative_steps=4,
        speculator=speculator,
        speculative_config=SimpleNamespace(max_num_new_slots_for_drafting=0),
        kv_connector=SimpleNamespace(set_disabled=lambda disabled: None),
        is_first_pp_rank=True,
        lora_config=None,
        maybe_dummy_run_with_lora=lambda *args, **kwargs: nullcontext(),
        execute_model=execute_model,
    )

    with pytest.raises(_StopDummyRun):
        GPUModelRunner._dummy_run(
            runner,
            num_tokens=2048,
            skip_attn=skip_attn,
            is_profile=is_profile,
        )

    return captured["scheduler_output"]


def test_default_speculator_query_width_is_one():
    assert _DefaultSpeculator().num_query_per_req == 1


@pytest.mark.parametrize("speculator_cls", [DFlashSpeculator, DSparkSpeculator])
@pytest.mark.parametrize(
    ("is_profile", "skip_attn"),
    [(False, False), (True, False), (True, True)],
)
def test_dummy_run_caps_parallel_draft_requests(speculator_cls, is_profile, skip_attn):
    speculator = speculator_cls.__new__(speculator_cls)
    speculator.num_query_per_req = 5

    scheduler_output = _run_dummy_batch(
        speculator,
        is_profile=is_profile,
        skip_attn=skip_attn,
    )
    assert len(scheduler_output.num_scheduled_tokens) == 409
    assert scheduler_output.total_num_scheduled_tokens == 2048


def test_dummy_run_keeps_already_fitting_parallel_draft_batch():
    speculator = DFlashSpeculator.__new__(DFlashSpeculator)
    speculator.num_query_per_req = 5

    scheduler_output = _run_dummy_batch(speculator, max_num_reqs=128)
    assert len(scheduler_output.num_scheduled_tokens) == 128


def test_dummy_run_keeps_default_speculator_batch():
    scheduler_output = _run_dummy_batch(_DefaultSpeculator())
    assert len(scheduler_output.num_scheduled_tokens) == 512


@pytest.mark.parametrize("dummy_run", [False, True])
def test_dummy_draft_does_not_address_request_slots(dummy_run):
    """A dummy batch reuses live slots, whose draft logits await verification."""
    sample_idx_mapping = torch.full((12,), -1, dtype=torch.int64)

    def prepare_draft_inputs(shared, groups):
        shared["sample_idx_mapping"][:3] = 2
        return True

    draft = SimpleNamespace(
        context_kv_only=False,
        max_model_len=128,
        num_query_per_req=3,
        pcp_manager=None,
        draft_kv_cache_group_id=0,
        draft_kv_cache_group_ids=[0],
        attn_groups=[[SimpleNamespace(kernel_block_stride=0)]],
        block_tables=SimpleNamespace(
            slot_mappings=[None],
            input_block_tables=[None],
            block_sizes=[4],
            cp_rank=0,
            cp_interleave=1,
        ),
        _context_slot_mappings=[None],
        sample_idx_mapping=sample_idx_mapping,
        model_state=SimpleNamespace(prepare_draft_inputs=prepare_draft_inputs),
        input_buffers=None,
        context_positions=None,
        sample_indices=None,
        sample_pos=None,
        temperature=None,
        seeds=None,
        dcp_size=1,
        parallel_drafting_token_id=0,
        num_speculative_steps=3,
        max_num_reqs=4,
        max_num_tokens=16,
        sample_from_anchor=True,
        query_cudagraph_manager=None,
        dp_size=1,
        dp_rank=0,
        vllm_config=SimpleNamespace(parallel_config=None),
    )
    input_batch = SimpleNamespace(
        num_reqs=1,
        num_tokens=4,
        seq_lens_cpu_upper_bound=torch.from_numpy(np.array([8])),
    )

    class _Dispatched(Exception):
        pass

    with (
        patch(
            "vllm.v1.worker.gpu.spec_decode.dflash.speculator.dispatch_cg_and_sync_dp",
            side_effect=_Dispatched,
        ),
        pytest.raises(_Dispatched),
    ):
        DFlashSpeculator.propose(
            draft,
            input_batch,
            {},
            {},
            torch.empty(0),
            None,
            torch.empty(0),
            torch.empty(0),
            torch.empty(0),
            torch.empty(0),
            torch.empty(0),
            torch.empty(0),
            dummy_run=dummy_run,
        )

    assert sample_idx_mapping[:3].tolist() == ([-1] * 3 if dummy_run else [2] * 3)
