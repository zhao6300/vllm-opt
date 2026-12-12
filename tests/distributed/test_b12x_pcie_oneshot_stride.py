# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The b12x oneshot wrapper keeps one-row tensors on their prepared plan.

`is_contiguous()` ignores a size-1 dim's stride, so `(1, H)` can arrive with
stride `(H, 1)` or `(1, 1)` (a transposed `(H, 1)` matmul output, as DP dummy
batches produce). b12x binds a plan's graph resources by shape and stride and
raises "oneshot graph resources were not bound during preparation" when the
other variant runs on it.
"""

import pytest
import torch

from vllm.distributed.device_communicators import b12x_pcie_all_reduce as b12x

pytestmark = pytest.mark.cpu_test

HIDDEN = 64


class _FakeState:
    """b12x's `_OneshotExecutionState`: `require_prepared` returns it with the
    launchers compiled, and only `bind_input` installs the graph resources."""

    def __init__(self, runtime):
        self.runtime = runtime

    def bind_input(self, inp):
        self.runtime.bound.add((tuple(inp.shape), inp.stride()))


class _FakeRuntime:
    """Mirrors b12x: a run needs (shape, stride) bound on its channel."""

    def __init__(self):
        self.bound: set[tuple] = set()
        self.plans = 0

    def plan(self, inp, channel_id=None):
        self.plans += 1
        return _FakeState(self)

    def all_reduce(self, inp, plan, channel_id=None):
        if (tuple(inp.shape), inp.stride()) not in self.bound:
            raise RuntimeError(
                "oneshot graph resources were not bound during preparation"
            )
        return inp.clone()


def _wrapper(monkeypatch) -> b12x.B12xPcieAllReduce:
    ar = object.__new__(b12x.B12xPcieAllReduce)
    ar.disabled = False
    ar.group = None
    ar.device = torch.device("cpu")
    ar.max_bytes = 1 << 20
    ar._runtime = _FakeRuntime()
    # The plan stands in for its prepared state, as `require_prepared` returns.
    ar._require_prepared = lambda plan, component, device: plan
    ar._plans = {}
    ar._failed = set()
    ar._capture_index = 0
    ar._capture_key = None
    # A CPU stand-in: the eager stream is only recorded, never compared here.
    ar._eager_stream = object()
    ar._allowed_rows = frozenset({1, 2, 4})
    ar._capture_rows = set()
    monkeypatch.setattr(b12x, "_agree", lambda group, ok: ok)
    return ar


def _one_row_variants() -> tuple[torch.Tensor, torch.Tensor]:
    standard = torch.randn(1, HIDDEN)
    transposed = torch.randn(HIDDEN, 1).t()
    assert standard.is_contiguous() and transposed.is_contiguous()
    assert standard.stride() != transposed.stride()
    return standard, transposed


def test_both_one_row_strides_share_one_prepared_plan(monkeypatch):
    ar = _wrapper(monkeypatch)
    standard, transposed = _one_row_variants()
    out = ar.all_reduce(standard)
    assert torch.equal(out, standard)
    # The variant that used to raise inside b12x now runs on the same plan.
    out = ar.all_reduce(transposed)
    assert torch.equal(out, transposed)
    assert out.shape == transposed.shape
    assert ar._runtime.plans == 1
    assert len(ar._plans) == 1


def test_a_prepared_plan_binds_its_graph_resources(monkeypatch):
    """`require_prepared` alone leaves the graph resources unbound; the wrapper
    binds the declared input so the first eager run (a DP dummy batch) works."""
    ar = _wrapper(monkeypatch)
    batch = torch.randn(4, HIDDEN)
    assert torch.equal(ar.all_reduce(batch), batch)
    assert ((4, HIDDEN), (HIDDEN, 1)) in ar._runtime.bound


def test_canonical_view_keeps_memory_and_leaves_canonical_tensors_alone():
    standard, transposed = _one_row_variants()
    assert b12x._canonical(standard) is standard
    view = b12x._canonical(transposed)
    assert view.data_ptr() == transposed.data_ptr()
    assert view.stride() == (HIDDEN, 1)
    batch = torch.randn(4, HIDDEN)
    assert b12x._canonical(batch) is batch
    flat = torch.randn(HIDDEN)
    assert b12x._canonical(flat) is flat


def test_row_whitelist_waits_for_the_capture_sizes(monkeypatch):
    # A call before the config's capture sizes are known must not leave the
    # oneshot rejecting every row for the rest of the run.
    ar = _wrapper(monkeypatch)
    ar._allowed_rows = None
    import vllm.config as config_module

    monkeypatch.setattr(config_module, "get_current_vllm_config_or_none", lambda: None)
    assert not ar._rows_allowed(4)
    resolved = type(
        "Config",
        (),
        {"compilation_config": type("C", (), {"cudagraph_capture_sizes": [4, 8]})},
    )
    monkeypatch.setattr(
        config_module, "get_current_vllm_config_or_none", lambda: resolved
    )
    assert ar._rows_allowed(4) and not ar._rows_allowed(5)


def test_reject_reason_names_the_check(monkeypatch):
    # The reasons VLLM_B12X_PCIE_LOG_REJECTS logs: each check names itself.
    ar = _wrapper(monkeypatch)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    bf16 = torch.bfloat16
    assert "rows not a capture size" in ar._reject_reason(
        torch.randn(3, HIDDEN, dtype=bf16)
    )
    assert "bytes" in ar._reject_reason(torch.randn(4, 1 << 18, dtype=bf16))
    assert "dtype" in ar._reject_reason(torch.randn(4, HIDDEN))
    ar.disabled = True
    assert ar._reject_reason(torch.randn(4, HIDDEN, dtype=bf16)) == "disabled"


def test_rows_met_in_a_capture_scope_take_the_oneshot(monkeypatch):
    # A rank whose config shows no capture sizes still serves the rows of the
    # graphs it captured, in the capture and in later eager calls.
    ar = _wrapper(monkeypatch)
    ar._allowed_rows = None
    import vllm.config as config_module

    monkeypatch.setattr(config_module, "get_current_vllm_config_or_none", lambda: None)
    assert not ar._rows_allowed(96)
    ar._capture_key = "vllm_graph_1"
    assert ar._rows_allowed(96)
    ar._capture_key = None
    assert ar._rows_allowed(96) and not ar._rows_allowed(97)
