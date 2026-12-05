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


class _FakeRuntime:
    """Mirrors b12x: preparation binds (shape, stride); a run needs it bound."""

    def __init__(self):
        self.bound: set[tuple] = set()
        self.plans = 0

    def plan(self, inp, channel_id=None):
        self.plans += 1
        self.bound.add((tuple(inp.shape), inp.stride()))
        return object()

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
    ar._require_prepared = lambda *args: None
    ar._plans = {}
    ar._failed = set()
    ar._capture_index = 0
    ar._capture_key = None
    # A CPU stand-in: the eager stream is only recorded, never compared here.
    ar._eager_stream = object()
    ar._allowed_rows = frozenset({1, 2, 4})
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
