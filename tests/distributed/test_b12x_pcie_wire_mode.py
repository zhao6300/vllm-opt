# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The b12x DMA all-reduce wire-mode switch and eager size gate."""

import pytest
import torch

from vllm.distributed.device_communicators import b12x_pcie_all_reduce as ar


def _fake_dma(
    eager_min_bytes: int,
    *,
    min_bytes: int = 1 << 20,
    max_bytes: int = 1 << 26,
    world_size: int = 4,
) -> ar.B12xPcieDmaAllReduce:
    dma = ar.B12xPcieDmaAllReduce.__new__(ar.B12xPcieDmaAllReduce)
    dma.disabled = False
    dma.device = torch.device("cuda")
    dma.world_size = world_size
    dma.min_bytes = min_bytes
    dma.max_bytes = max_bytes
    dma.eager_min_bytes = eager_min_bytes
    dma._eager_stream = None
    return dma


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_eager_min_bytes_keeps_small_messages_on_nccl():
    small = torch.empty((256, 5120), dtype=torch.bfloat16, device="cuda")
    large = torch.empty((4096, 5120), dtype=torch.bfloat16, device="cuda")
    assert _fake_dma(0).should_use(small)
    gated = _fake_dma(24 << 20)
    assert not gated.should_use(small)
    assert gated.should_use(large)


def test_unset_keeps_the_lossless_wire(monkeypatch):
    monkeypatch.setattr(ar.envs, "VLLM_ALLREDUCE_B12X_PCIE_DMA_FP8", "")
    monkeypatch.delenv("B12X_PCIE_DMA_FP8", raising=False)
    assert ar._dma_wire_mode() == "0"


def test_vllm_variable_selects_the_mode(monkeypatch):
    monkeypatch.setattr(ar.envs, "VLLM_ALLREDUCE_B12X_PCIE_DMA_FP8", "i8_ring")
    monkeypatch.delenv("B12X_PCIE_DMA_FP8", raising=False)
    assert ar._dma_wire_mode() == "i8_ring"


def test_b12x_variable_is_honored_when_the_vllm_one_is_unset(monkeypatch):
    monkeypatch.setattr(ar.envs, "VLLM_ALLREDUCE_B12X_PCIE_DMA_FP8", "")
    monkeypatch.setenv("B12X_PCIE_DMA_FP8", "mx_a2a")
    assert ar._dma_wire_mode() == "mx_a2a"


def test_vllm_variable_wins_over_the_b12x_one(monkeypatch):
    monkeypatch.setattr(ar.envs, "VLLM_ALLREDUCE_B12X_PCIE_DMA_FP8", "i8_a2a")
    monkeypatch.setenv("B12X_PCIE_DMA_FP8", "mx_ring")
    assert ar._dma_wire_mode() == "i8_a2a"


def test_off_and_zero_keep_the_lossless_wire(monkeypatch):
    monkeypatch.delenv("B12X_PCIE_DMA_FP8", raising=False)
    for value in ("off", "0"):
        monkeypatch.setattr(ar.envs, "VLLM_ALLREDUCE_B12X_PCIE_DMA_FP8", value)
        assert ar._dma_wire_mode() == value
