# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.distributed.device_communicators import cuda_communicator
from vllm.distributed.device_communicators import (
    flashinfer_pcie_ipc_all_reduce as pcie_ipc,
)
from vllm.distributed.parallel_state import GroupCoordinator


def _uninitialized_comm() -> pcie_ipc.FlashInferPcieIpcAllReduce:
    comm = pcie_ipc.FlashInferPcieIpcAllReduce.__new__(
        pcie_ipc.FlashInferPcieIpcAllReduce
    )
    comm.disabled = False
    comm.group = object()
    comm.tune_group = object()
    comm.device = torch.device("cuda:0")
    comm.world_size = 4
    comm.rank = 0
    comm.workspace = None
    comm.hidden_dim = 0
    comm.dtype = None
    return comm


def test_setup_uses_exact_graph_capacity(monkeypatch, tmp_path):
    workspace = Mock()
    factory = Mock(return_value=workspace)
    monkeypatch.setattr(
        pcie_ipc,
        "flashinfer_comm",
        SimpleNamespace(PcieIpcAllReduceWorkspace=factory),
    )
    monkeypatch.setattr(torch.accelerator, "synchronize", Mock())

    comm = _uninitialized_comm()
    cache = tmp_path / "tp4.json"
    comm.setup(
        hidden_dim=4096,
        dtype=torch.bfloat16,
        capture_sizes=[32, 8, 16, 32],
        tune_cache=cache,
    )

    factory.assert_called_once_with(
        group=comm.group,
        max_numel=32 * 4096,
        dtype=torch.bfloat16,
        tune_batches=(8, 16, 32),
        tune_cache=str(cache),
    )
    workspace.tune.assert_called_once_with(
        [4096], dtype=torch.bfloat16, tune_group=comm.tune_group
    )
    workspace.prepare.assert_called_once_with(
        [(8, 4096), (16, 4096), (32, 4096)], dtype=torch.bfloat16
    )
    assert workspace.rebind_stream.call_count == 2


@pytest.mark.parametrize(
    ("shape", "dtype", "contiguous", "expected"),
    [
        ((16, 4096), torch.bfloat16, True, True),
        ((16, 2048), torch.bfloat16, True, False),
        ((16, 4096), torch.float16, True, False),
        ((16, 4096), torch.bfloat16, False, False),
    ],
)
def test_should_use_only_prepared_hidden_shape(shape, dtype, contiguous, expected):
    comm = _uninitialized_comm()
    comm.hidden_dim = 4096
    comm.dtype = torch.bfloat16
    comm.workspace = Mock()
    comm.workspace.supports.return_value = True
    inp = SimpleNamespace(
        is_cuda=True,
        is_contiguous=lambda: contiguous,
        dim=lambda: len(shape),
        shape=shape,
        dtype=dtype,
    )

    assert comm.should_use(inp) is expected


def test_capture_rebinds_workspace_even_on_error(monkeypatch):
    comm = _uninitialized_comm()
    comm.workspace = Mock()
    synchronize = Mock()
    monkeypatch.setattr(torch.accelerator, "synchronize", synchronize)

    with pytest.raises(RuntimeError, match="capture failed"), comm.capture():
        raise RuntimeError("capture failed")

    assert synchronize.call_count == 2
    assert comm.workspace.rebind_stream.call_count == 2


def _dispatch_comm(monkeypatch, side_stream: bool):
    """A TP2+ communicator with just the backends dispatch chooses between."""
    communicator = cuda_communicator.CudaCommunicator.__new__(
        cuda_communicator.CudaCommunicator
    )
    communicator.pynccl_comm = Mock(world_size=4, disabled=False)
    communicator.pynccl_comm.on_bound_stream.return_value = side_stream
    communicator.qr_comm = None
    communicator.b12x_pcie_ar_comm = None
    communicator.b12x_pcie_dma_ar_comm = None
    communicator.fi_pcie_ipc_ar_comm = Mock()
    communicator.fi_pcie_ipc_ar_comm.should_use.return_value = True
    communicator.fi_ar_comm = Mock()
    communicator.use_aiter_allreduce = False
    communicator.aiter_ar_comm = None
    communicator.ca_comm = None
    communicator.symm_mem_comm = None
    monkeypatch.setattr(
        cuda_communicator, "should_nccl_symm_mem_allreduce", lambda *_: False
    )
    return communicator


@pytest.mark.parametrize("side_stream", [False, True])
def test_cuda_dispatch_prefers_pcie_ipc_before_existing_flashinfer(
    monkeypatch, side_stream
):
    """The single-stream PCIe IPC workspace leaves side streams to NCCL."""
    communicator = _dispatch_comm(monkeypatch, side_stream)
    backend = (
        communicator.pynccl_comm if side_stream else communicator.fi_pcie_ipc_ar_comm
    )

    assert communicator.all_reduce(object()) is backend.all_reduce.return_value
    communicator.fi_ar_comm.should_use_fi_ar.assert_not_called()


@pytest.mark.parametrize(
    ("side_only", "side_stream", "backend"),
    [
        (False, False, "b12x_pcie_dma_ar_comm"),
        (False, True, "b12x_pcie_dma_ar_comm"),
        (True, False, "fi_pcie_ipc_ar_comm"),
        (True, True, "b12x_pcie_dma_ar_comm"),
    ],
)
def test_dma_side_stream_only_leaves_the_main_stream_alone(
    monkeypatch, side_only, side_stream, backend
):
    monkeypatch.setattr(
        cuda_communicator.envs,
        "VLLM_ALLREDUCE_B12X_PCIE_DMA_SIDE_STREAM_ONLY",
        side_only,
    )
    communicator = _dispatch_comm(monkeypatch, side_stream)
    communicator.b12x_pcie_dma_ar_comm = Mock()
    communicator.b12x_pcie_dma_ar_comm.should_use.return_value = True
    expected = getattr(communicator, backend).all_reduce.return_value

    assert communicator.all_reduce(object()) is expected


def test_group_destroy_releases_communicator_before_process_groups(monkeypatch):
    events = []
    coordinator = GroupCoordinator.__new__(GroupCoordinator)
    coordinator.device_communicator = SimpleNamespace(
        destroy=lambda: events.append("communicator")
    )
    coordinator.device_group = object()
    coordinator.cpu_group = object()
    coordinator.mq_broadcaster = None
    monkeypatch.setattr(
        torch.distributed,
        "destroy_process_group",
        lambda _group: events.append("process_group"),
    )

    coordinator.destroy()

    assert events == ["communicator", "process_group", "process_group"]
