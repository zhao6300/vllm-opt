# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PP transport on CUDA copy engines, synchronized on the GPU (one NVLink
domain, or PCIe on one node).

Each rank shares one buffer holding its flags and a receive region
laid out like its persistent intermediate tensors. Per stage boundary, step N:

- sender: once the previous peer copy is done, pack the outputs into a local
  send buffer; on a side stream, wait `empty >= N - 1`, peer-copy into the
  receiver's region and write `full = N`.
- receiver: wait `full >= N`, copy the region into the persistent tensors
  and write `empty = N`.

Each flag lives on the GPU that waits on it and the peer writes it with stream
memory ops, so neither SMs nor the CPU wait on the transfer. Metadata goes over
the CPU group.

The waits omit CU_STREAM_WAIT_VALUE_FLUSH, which x86 hosts do not support. As
in NCCL's zero-SM copy-engine path, this relies on NVLink delivering the peer
copy before the flag write that follows it.

Without NVLink, on one node and only under `VLLM_PP_TRANSPORT=copy_engine`, an
interprocess CUDA event publishes each step's copy instead of the `full` flag,
and `empty` is written as across nodes.
The receiver waits on it as soon as the step's metadata arrives, so the sender
records it again only once the next stage has received a later step. Such a
chain carries the broadcasts only under DP > 1, by events too
(`CopyEngineBroadcast`), and each TP rank sends one of tp equal chunks of every
whole tensor, which the next stage all-gathers over TP. With
`VLLM_PP_COPY_ENGINE_TP_GATHER=1` that all-gather runs on copy engines too
(`_TpGather`), so it holds no SM and overlaps the stage's previous step, for
steps of `VLLM_PP_COPY_ENGINE_TP_GATHER_MIN_TOKENS` or more; smaller steps keep
NCCL, as the extra synchronization can cost them more than it saves.

With TP or PCP > 1, each (PCP, TP) position's PP chain is its own transport,
sending to the same position in the next stage: each TP rank sends its own rows
of sequence-parallel tensors and all rows of the others, and each PCP rank
sends its own tokens.

The platform's flag ops and peer copy come from `_CudaCopyEngines`, or on ROCm
(gfx950) from `rocm_sdma.SdmaCopyEngines`, which uses HIP's stream memory ops
and SDMA engines.

A chain on one node shares its receive buffers through CUDA (or HIP) IPC. A
chain that spans nodes (multi-node NVLink, e.g. GB200/GB300 NVL72; CUDA only)
shares them through FABRIC handles, which need an IMEX channel; mapping a peer's
FABRIC memory only succeeds within its NVLink domain. Stream memory ops cannot
write another node's memory, so there a flag is written to local staging and
peer-copied, after the data on the same stream.

A transport on CUDA copy engines also carries the last stage's broadcasts to
the other stages (`CopyEngineBroadcast`).
"""

import contextlib
import ctypes
import math
from collections import deque
from collections.abc import Callable, Iterable
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NamedTuple

import torch

import vllm.envs as envs
from vllm.distributed.parallel_state import get_tp_group
from vllm.distributed.pp_transport import (
    AsyncIntermediateTensors,
    BroadcastSpec,
    IntermediateTensorSpec,
    PPBroadcast,
    PPTransport,
    check_intermediate_tensors,
)
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.parallel_state import GroupCoordinator
    from vllm.distributed.pp_transport.rocm_sdma import SdmaCopyEngines

# Flags at bytes 0 (full) and 8 (empty) of each shared buffer, and at 16 the
# local staging for the flag this rank writes to its previous stage's empty when
# that stage is on another node; the copy engines' own words from
# _ENGINE_OFFSET, data from _DATA_OFFSET.
_ENGINE_OFFSET = 64
_DATA_OFFSET = 256
# Events per boundary without NVLink.
_NUM_EVENTS = 8


def _check(result) -> Any:
    err, *rest = result if isinstance(result, tuple) else (result,)
    if int(err) != 0:
        raise RuntimeError(f"CUDA call failed: {err}")
    return rest[0] if len(rest) == 1 else rest


class _Region(NamedTuple):
    """One tensor's region in a send or receive buffer."""

    offset: int
    row_bytes: int
    max_rows: int
    dtype: torch.dtype
    row_shape: tuple[int, ...]


def _layout(persistent: dict[str, torch.Tensor]) -> dict[str, _Region]:
    layout, offset = {}, 0
    for key, t in persistent.items():
        row_bytes = t[0].numel() * t.element_size()
        layout[key] = _Region(
            offset, row_bytes, t.shape[0], t.dtype, tuple(t.shape[1:])
        )
        offset += (t.shape[0] * row_bytes + 255) // 256 * 256
    return layout


def _nbytes(layout: dict[str, _Region]) -> int:
    return max(
        (r.offset + r.max_rows * r.row_bytes for r in layout.values()), default=0
    )


def _views(
    buf: torch.Tensor, layout: dict[str, _Region], rows: dict[str, int]
) -> dict[str, torch.Tensor]:
    """The first `rows[key]` rows of each key's region of `buf`."""
    out = {}
    for key, n in rows.items():
        r = layout[key]
        region = buf[r.offset : r.offset + n * r.row_bytes]
        out[key] = region.view(r.dtype).view(n, *r.row_shape)
    return out


def _tp_chunked(
    specs: dict[str, IntermediateTensorSpec], whole_keys: frozenset[str], tp_size: int
) -> frozenset[str]:
    """The whole tensors of which each TP rank can send one of `tp_size` equal
    chunks, for any number of rows."""
    if tp_size == 1:
        return frozenset()
    return frozenset(
        k
        for k, s in specs.items()
        if not s.sequence_parallel
        and k not in whole_keys
        and math.prod(s.row_shape) % tp_size == 0
    )


def _flatten(layout: dict[str, _Region], keys: frozenset[str]) -> dict[str, _Region]:
    """`layout` with the regions of `keys` one-dimensional, to hold chunks."""
    return {
        k: _Region(
            r.offset,
            r.dtype.itemsize,
            r.max_rows * math.prod(r.row_shape),
            r.dtype,
            (),
        )
        if k in keys
        else r
        for k, r in layout.items()
    }


def _device_bytes(ptr: int, nbytes: int) -> torch.Tensor:
    cai = dict(shape=(nbytes,), typestr="|u1", data=(ptr, False), version=3)
    return torch.as_tensor(SimpleNamespace(__cuda_array_interface__=cai), device="cuda")


class CopyEngineUnavailable(RuntimeError):
    """Copy engines are not usable. Raised on every rank alike."""


def _close_peer(ptr: int) -> None:
    # CudaRTLibrary calls HIP's IPC close on ROCm.
    from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

    CudaRTLibrary().cudaIpcCloseMemHandle(ctypes.c_void_p(ptr))


class _CudaCopyEngines:
    """CUDA's flag ops (stream memory ops) and, for a sender, its peer copy to
    the next stage (memcpys on copy engines)."""

    @staticmethod
    def check_device(device: int) -> None:
        import cuda.bindings.driver as cu

        attr = cu.CUdevice_attribute
        memops = attr.CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS
        dev = _check(cu.cuDeviceGet(device))
        if not _check(cu.cuDeviceGetAttribute(memops, dev)):
            raise RuntimeError(f"GPU {device} lacks 64-bit stream memory ops")

    @staticmethod
    def wait_flag(stream: torch.cuda.Stream, addr: int, at_least: int) -> None:
        from cuda.bindings import driver as cu

        result = cu.cuStreamWaitValue64(
            cu.CUstream(stream.cuda_stream),
            cu.CUdeviceptr(addr),
            cu.cuuint64_t(at_least),
            int(cu.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_GEQ),
        )
        _check(result)

    @staticmethod
    def write_flag(stream: torch.cuda.Stream, addr: int, value: int) -> None:
        from cuda.bindings import driver as cu

        # Default flags: a system-scope fence orders the stream's earlier writes
        # (the peer copies) before this one.
        result = cu.cuStreamWriteValue64(
            cu.CUstream(stream.cuda_stream),
            cu.CUdeviceptr(addr),
            cu.cuuint64_t(value),
            0,
        )
        _check(result)

    @classmethod
    def write_remote_flag(
        cls, stream: torch.cuda.Stream, addr: int, value: int, staging: int
    ) -> None:
        """As `write_flag`, for `addr` on another node, which stream memory ops
        cannot write: through `staging` (local) and a peer copy."""
        from cuda.bindings import runtime as cudart

        cls.write_flag(stream, staging, value)
        kind = cudart.cudaMemcpyKind.cudaMemcpyDefault
        _check(cudart.cudaMemcpyAsync(addr, staging, 8, kind, stream.cuda_stream))

    def __init__(
        self,
        send_buf: int,
        peer_recv_buf: int,
        peer_full: int,
        words: int,
        peer_pci: tuple[int, int, int] | None,
        cross_node: bool,
    ) -> None:
        """`words`: this rank's shared-buffer bytes for the staging of `full`
        when the peer is on another node (`cross_node`); `peer_pci` is for SDMA
        and unused here."""
        self.send_buf = send_buf
        self.peer_recv_buf = peer_recv_buf
        self.peer_full = peer_full
        self.staging = words if cross_node else None
        # Set without NVLink, to publish the copies instead of `full`.
        self.events: list[torch.cuda.Event] = []

    def copy(
        self, stream: torch.cuda.Stream, layout: dict, rows: dict, seq: int
    ) -> None:
        """Queue on `stream` the copy of each key's first `rows` rows into the
        peer's receive region, then the write of `full = seq` or the record of
        step `seq`'s event."""
        from cuda.bindings import runtime as cudart

        for key, n in rows.items():
            r = layout[key]
            if n:
                result = cudart.cudaMemcpyAsync(
                    self.peer_recv_buf + r.offset,
                    self.send_buf + r.offset,
                    n * r.row_bytes,
                    cudart.cudaMemcpyKind.cudaMemcpyDefault,
                    stream.cuda_stream,
                )
                _check(result)
        if self.events:
            self.events[seq % len(self.events)].record(stream)
        elif self.staging is None:
            self.write_flag(stream, self.peer_full, seq)
        else:
            self.write_remote_flag(stream, self.peer_full, seq, self.staging)


def _ipc_share(nbytes: int) -> tuple[int, Any, Callable[[], None]]:
    """A zeroed buffer on this GPU: its pointer, the handle a peer opens it
    with, and its release."""
    from vllm import _custom_ops as ops

    ptr, handle = ops.allocate_shared_buffer_and_handle(nbytes)
    return ptr, handle, lambda: ops.free_shared_buffer(ptr)


def _ipc_open(handle: Any, nbytes: int) -> tuple[int, Callable[[], None]]:
    from vllm import _custom_ops as ops

    ptr = ops.open_mem_handle(handle)
    return ptr, lambda: _close_peer(ptr)


def _fabric_map(handle: Any, size: int) -> int:
    """Map a cuMem allocation for this GPU to a new address."""
    from cuda.bindings import driver as cu

    ptr = int(_check(cu.cuMemAddressReserve(size, 0, 0, 0)))
    try:
        _check(cu.cuMemMap(ptr, size, 0, handle, 0))
        access = cu.CUmemAccessDesc()
        access.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        access.location.id = torch.accelerator.current_device_index()
        access.flags = cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        _check(cu.cuMemSetAccess(ptr, size, [access], 1))
    except Exception:
        _fabric_unmap(ptr, size)
        raise
    return ptr


def _fabric_unmap(ptr: int, size: int) -> None:
    from cuda.bindings import driver as cu

    # Not checked: also undoes a partial `_fabric_map`.
    cu.cuMemUnmap(ptr, size)
    cu.cuMemAddressFree(ptr, size)


def _fabric_share(nbytes: int) -> tuple[int, Any, Callable[[], None]]:
    """As `_ipc_share`, through a FABRIC handle."""
    from cuda.bindings import driver as cu

    from vllm.utils.vmm_driver import imex_channel_available

    if not imex_channel_available():
        raise RuntimeError("no IMEX channel for FABRIC handles")
    fabric = cu.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
    prop = cu.CUmemAllocationProp()
    prop.type = cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    prop.location.id = torch.accelerator.current_device_index()
    prop.requestedHandleTypes = fabric
    granularity = _check(cu.cuMemGetAllocationGranularity(prop, 0))
    size = -(-nbytes // granularity) * granularity
    handle = _check(cu.cuMemCreate(size, prop, 0))
    try:
        ptr = _fabric_map(handle, size)
    except Exception:
        cu.cuMemRelease(handle)
        raise

    def release() -> None:
        _fabric_unmap(ptr, size)
        _check(cu.cuMemRelease(handle))

    try:
        exported = _check(cu.cuMemExportToShareableHandle(handle, fabric, 0))
        _check(cu.cuMemsetD8(ptr, 0, size))
        torch.accelerator.synchronize()
    except Exception:
        release()
        raise
    return ptr, (bytes(exported.data), size), release


def _fabric_open(handle: Any, nbytes: int) -> tuple[int, Callable[[], None]]:
    """As `_ipc_open`, for a buffer from `_fabric_share`."""
    from cuda.bindings import driver as cu

    exported, size = handle
    fabric = cu.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
    imported = _check(cu.cuMemImportFromShareableHandle(exported, fabric))
    try:
        ptr = _fabric_map(imported, size)
    finally:
        # The mapping keeps the memory alive.
        cu.cuMemRelease(imported)
    return ptr, lambda: _fabric_unmap(ptr, size)


class _ChainSetup:
    """Collective setup of buffers shared over a PP chain.

    Anything that can differ between ranks runs inside `step`, and the ranks
    share its outcome before going on, so they all agree. That includes the
    other chains over TP (a stage's TP ranks must all use copy engines or none,
    since NCCL's receive all-gathers over TP) and PCP, so every rank makes the
    same choice."""

    def __init__(self, pp_group: "GroupCoordinator") -> None:
        from vllm.distributed.parallel_state import (
            get_pcp_group,
            get_tp_group,
            in_the_same_node_as,
        )

        self.pp_group = pp_group
        self.other_chains = [
            g for g in (get_tp_group(), get_pcp_group()) if g.world_size > 1
        ]
        self.one_node = all(in_the_same_node_as(pp_group.cpu_group, source_rank=0))
        self.share, self.open_peer = _ipc_share, _ipc_open
        if not self.one_node:
            self.share, self.open_peer = _fabric_share, _fabric_open
        # Releases this rank's buffers and peer mappings, in setup order.
        self.releases: list[Callable[[], None]] = []

    def all_chains(self, value: bool) -> bool:
        """Whether `value` holds for every TP and PCP rank's chain."""
        for group in self.other_chains:
            values: list[Any] = [None] * group.world_size
            torch.distributed.all_gather_object(values, value, group=group.cpu_group)
            value = all(values)
        return value

    def step(self, fn: Callable[[], Any]) -> list[Any]:
        """Every PP rank's result of `fn`. Raises `CopyEngineUnavailable` on
        every rank alike, after releasing everything, if `fn` raised on any
        rank of any chain."""
        out = error = None
        try:
            out = fn()
        except Exception as e:
            error = repr(e)
        gathered: list[Any] = [None] * self.pp_group.world_size
        torch.distributed.all_gather_object(
            gathered, (out, error), group=self.pp_group.cpu_group
        )
        errors = [e for _, e in gathered if e]
        # In turn over TP then PCP, so each rank sees every chain's errors.
        for group in self.other_chains:
            group_errors: list[Any] = [None] * group.world_size
            torch.distributed.all_gather_object(
                group_errors, errors[0] if errors else None, group=group.cpu_group
            )
            errors = errors or [e for e in group_errors if e]
        if errors:
            # Best effort: every rank must still raise the same error.
            for release in reversed(self.releases):
                with contextlib.suppress(Exception):
                    release()
            raise CopyEngineUnavailable(f"PP copy engines are not usable: {errors[0]}")
        return [o for o, _ in gathered]

    def allocate(self, nbytes: int) -> tuple[int, Any]:
        """A zeroed buffer on this GPU to share: its pointer and handle."""
        ptr, handle, release = self.share(nbytes)
        self.releases.append(release)
        return ptr, handle

    def allocate_local(self, nbytes: int) -> int:
        """A buffer on this GPU outside the torch allocator, so memory profiling
        counts it."""
        ptr, _, release = _ipc_share(nbytes)
        self.releases.append(release)
        return ptr

    def open(self, handle: Any, nbytes: int) -> int:
        """Map a peer's shared buffer."""
        ptr, release = self.open_peer(handle, nbytes)
        self.releases.append(release)
        return ptr


def _large_step(rows: dict[str, int], chunked: frozenset[str]) -> bool:
    """Whether to gather a step's chunks on copy engines, which both stages
    decide from the sender's row counts."""
    num_tokens = max((rows[k] for k in chunked), default=0)
    return num_tokens >= envs.VLLM_PP_COPY_ENGINE_TP_GATHER_MIN_TOKENS


class _TpGather:
    """All-gathers over TP, on copy engines, the chunks a stage received.

    Each rank copies its chunks into every TP peer's receive region, publishes
    them by an interprocess event, and waits for the peers' events. The ranks
    meet on the host in between, so that each waits only on a recorded event.
    A rank writes into a peer's region again once the peer flagged the previous
    step as read.
    """

    def __init__(
        self,
        setup: _ChainSetup,
        tp: "GroupCoordinator | None",
        handle: Any,
        nbytes: int,
    ) -> None:
        """Part of a `CopyEngineTransport`'s collective setup. `handle` and
        `nbytes` describe this rank's receive buffer; `tp` is None on the ranks
        of a stage with nothing to gather."""
        self.tp = tp
        # Steps gathered here, which every TP rank counts alike.
        self.seq = 0
        flags_nbytes = 0 if tp is None else 8 * tp.world_size + 8

        def share() -> tuple[Any, ...] | None:
            if tp is None:
                return None
            # The last step each peer read, then the staging word to write one.
            self.flags, flags_handle = setup.allocate(flags_nbytes)
            self.events = [
                torch.cuda.Event(interprocess=True) for _ in range(_NUM_EVENTS)
            ]
            return handle, flags_handle, [e.ipc_handle() for e in self.events]

        shared = setup.step(share)[setup.pp_group.rank_in_group]
        if tp is not None:
            peers: list[Any] = [None] * tp.world_size
            torch.distributed.all_gather_object(peers, shared, group=tp.cpu_group)

        def connect() -> None:
            if tp is None:
                return
            device = torch.device("cuda", torch.accelerator.current_device_index())
            # Per peer: its rank, receive region, flags and events.
            self.peers = [
                (
                    r,
                    setup.open(buf_handle, nbytes) + _DATA_OFFSET,
                    setup.open(flags_handle, flags_nbytes),
                    [torch.cuda.Event.from_ipc_handle(device, h) for h in events],
                )
                for r, (buf_handle, flags_handle, events) in enumerate(peers)
                if r != tp.rank_in_group
            ]

        setup.step(connect)

    def run(
        self,
        stream: torch.cuda.Stream,
        region: int,
        chunks: list[tuple[int, int]],
    ) -> int:
        """Queue on `stream` the copy of this rank's `chunks` (offset, bytes) of
        its receive `region` into every peer's, then the wait for theirs.
        Returns the gathered step's number, for `release`."""
        from cuda.bindings import runtime as cudart

        self.seq += 1
        seq = self.seq
        kind = cudart.cudaMemcpyKind.cudaMemcpyDefault
        for r, peer_region, _, _ in self.peers:
            _CudaCopyEngines.wait_flag(stream, self.flags + 8 * r, seq - 1)
            for offset, nbytes in chunks:
                src, dst = region + offset, peer_region + offset
                _check(
                    cudart.cudaMemcpyAsync(dst, src, nbytes, kind, stream.cuda_stream)
                )
        self.events[seq % _NUM_EVENTS].record(stream)
        assert self.tp is not None
        torch.distributed.barrier(group=self.tp.cpu_group)
        for *_, events in self.peers:
            stream.wait_event(events[seq % _NUM_EVENTS])
        return seq

    def release(self, stream: torch.cuda.Stream, seq: int) -> None:
        """Flag step `seq` as read, after `stream` read it from the region."""
        assert self.tp is not None
        rank, staging = self.tp.rank_in_group, self.flags + 8 * self.tp.world_size
        for _, _, flags, _ in self.peers:
            _CudaCopyEngines.write_remote_flag(stream, flags + 8 * rank, seq, staging)


class CopyEngineTransport(PPTransport):
    def __init__(
        self,
        vllm_config: "VllmConfig",
        pp_group: "GroupCoordinator",
        persistent: IntermediateTensors | None,
        recv_specs: dict[str, IntermediateTensorSpec],
        broadcast_specs: dict[str, dict[str, BroadcastSpec]],
        whole_keys: Iterable[str] = (),
        allow_events: bool = False,
    ) -> None:
        """Collective over the PP, TP and PCP groups. Raises `CopyEngineUnavailable`
        on every rank alike, with nothing left allocated, if copy engines are
        not usable on some rank. `allow_events` admits GPUs without NVLink,
        where `whole_keys` are never chunked across TP ranks."""
        # The same on every rank, so this raises before any collective.
        engines: type[_CudaCopyEngines] | type[SdmaCopyEngines]
        if current_platform.is_cuda():
            engines = _CudaCopyEngines
        elif current_platform.is_rocm():
            from vllm.distributed.pp_transport import rocm_sdma

            engines = rocm_sdma.SdmaCopyEngines
        else:
            raise CopyEngineUnavailable("PP copy engines need CUDA or ROCm")
        self.engines = engines

        setup = _ChainSetup(pp_group)
        rank = pp_group.rank_in_group
        allow_events = allow_events and engines is _CudaCopyEngines
        # This rank's events and the previous stage's; events cannot be pickled.
        self.events: list[torch.cuda.Event] = []
        self.peer_events: list[torch.cuda.Event] = []

        def allocate_recv() -> tuple[Any, ...]:
            if not setup.one_node and engines is not _CudaCopyEngines:
                raise RuntimeError("PP SDMA copies need one node")
            layout = _layout(persistent.tensors) if persistent is not None else {}
            device = torch.accelerator.current_device_index()
            engines.check_device(device)
            # Zeroed before the handle is shared.
            ptr, handle = setup.allocate(_DATA_OFFSET + _nbytes(layout))
            phys = current_platform.visible_device_id_to_physical_device_id(device)
            props = torch.cuda.get_device_properties(device)
            pci = (props.pci_domain_id, props.pci_bus_id, props.pci_device_id)
            if allow_events and not pp_group.is_last_rank:
                self.events = [
                    torch.cuda.Event(interprocess=True) for _ in range(_NUM_EVENTS)
                ]
            event_handles = [e.ipc_handle() for e in self.events]
            return ptr, handle, layout, phys, pci, recv_specs, event_handles

        ranks = setup.step(allocate_recv)
        ptr, _, layout = ranks[rank][:3]
        # Across nodes, only GPUs in one NVLink domain map each other's FABRIC
        # memory, so mapping it checks the same.
        nvlink = setup.step(
            lambda: (
                not setup.one_node
                or current_platform.is_fully_connected([r[3] for r in ranks])
            )
        )[rank]
        self.use_events = use_events = allow_events and not setup.all_chains(nvlink)
        if not use_events:
            self.events = []

        def open_rank(r: int) -> int:
            return setup.open(ranks[r][1], _DATA_OFFSET + _nbytes(ranks[r][2]))

        def connect() -> tuple[Any, ...]:
            if not (nvlink or use_events):
                raise RuntimeError("PP GPUs are not all directly connected")
            prev_ptr = next_ptr = send_ptr = None
            copier: _CudaCopyEngines | SdmaCopyEngines | None = None
            if not pp_group.is_first_rank:
                prev_ptr = open_rank(rank - 1)
                if use_events:
                    device = torch.device(
                        "cuda", torch.accelerator.current_device_index()
                    )
                    self.peer_events = [
                        torch.cuda.Event.from_ipc_handle(device, handle)
                        for handle in ranks[rank - 1][6]
                    ]
            if not pp_group.is_last_rank:
                next_ptr = open_rank(rank + 1)
                send_ptr = setup.allocate_local(_nbytes(ranks[rank + 1][2]))
                copier = engines(
                    send_ptr,
                    next_ptr + _DATA_OFFSET,
                    next_ptr,
                    ptr + _ENGINE_OFFSET,
                    ranks[rank + 1][4],
                    not setup.one_node,
                )
            return prev_ptr, send_ptr, copier

        prev_ptr, send_ptr, self.copier = setup.step(connect)[rank]
        if use_events and self.copier is not None:
            self.copier.events = self.events
        # With SDMA engines (ROCm) the broadcasts stay on NCCL. With events
        # they move to copy engines only under DP > 1, where an NCCL broadcast
        # holding SMs can deadlock a cooperative kernel.
        self.broadcasts: dict[str, PPBroadcast] = {}
        if engines is _CudaCopyEngines and (
            not use_events or vllm_config.parallel_config.data_parallel_size > 1
        ):
            self.broadcasts = {
                name: CopyEngineBroadcast(setup, specs, use_events)
                for name, specs in broadcast_specs.items()
            }

        # Local staging for the empty flag written to another node, or over PCIe.
        direct = setup.one_node and not use_events
        self.stage_empty = None if direct else ptr + 16
        tp_size = get_tp_group().world_size
        whole_keys = frozenset(whole_keys)
        if not pp_group.is_first_rank:
            assert persistent is not None and prev_ptr is not None
            self.src = rank - 1
            self.persistent = persistent
            self.recv_chunked = (
                _tp_chunked(recv_specs, whole_keys, tp_size)
                if use_events
                else frozenset()
            )
            self.recv_layout = _flatten(layout, self.recv_chunked)
            self.ready_stream = torch.cuda.Stream() if use_events else None
            self.recv_ptr = ptr + _DATA_OFFSET
            self.recv_buf = _device_bytes(ptr + _DATA_OFFSET, _nbytes(layout))
            self.full = ptr
            self.peer_empty = prev_ptr + 8
        if not pp_group.is_last_rank:
            assert send_ptr is not None and self.copier is not None
            self.dst = rank + 1
            self.send_specs = ranks[rank + 1][5]
            self.send_chunked = (
                _tp_chunked(self.send_specs, whole_keys, tp_size)
                if use_events
                else frozenset()
            )
            next_layout = ranks[rank + 1][2]
            self.send_layout = _flatten(next_layout, self.send_chunked)
            self.send_buf = _device_bytes(send_ptr, _nbytes(next_layout))
            self.empty = ptr + 8
            self.stream = torch.cuda.Stream()
            self.seq = 0
            # The send buffer's last peer copy.
            self.peer_done: torch.cuda.Event | None = None
            # Metadata sends with their step's peer_done and number.
            self.pending: deque[tuple[Any, torch.cuda.Event, int]] = deque()

        # Whether the next stage, and this one, gather on copy engines.
        gathers = use_events and envs.VLLM_PP_COPY_ENGINE_TP_GATHER and tp_size > 1
        self.gather_next = (
            gathers and not pp_group.is_last_rank and bool(self.send_chunked)
        )
        self.gather: _TpGather | None = None
        if gathers:
            receives = not pp_group.is_first_rank and bool(self.recv_chunked)
            gather = _TpGather(
                setup,
                get_tp_group() if receives else None,
                ranks[rank][1],
                _DATA_OFFSET + _nbytes(layout),
            )
            if receives:
                self.gather = gather

    def recv(self, pp_group: "GroupCoordinator") -> IntermediateTensors:
        """This step's tensors, as views of the persistent tensors. The wait
        for the previous stage and the copy are queued on the current stream
        when `.tensors` is first read, so GPU work queued before then (input
        preparation) overlaps the transfer, as with NCCL."""
        meta = pp_group.recv_object(src=self.src)
        seq = meta["seq"]
        out = {k: self.persistent[k][:n] for k, n in meta["rows"].items()}
        tp = get_tp_group()
        gather = self.gather
        if gather is not None and not _large_step(meta["rows"], self.recv_chunked):
            gather = None
        # Without it, this rank's region holds only its own chunks.
        parts = tp.world_size if gather is None else 1
        numel = {k: out[k].numel() // parts for k in self.recv_chunked}
        src = _views(self.recv_buf, self.recv_layout, meta["rows"] | numel)
        ready, gather_seq = None, 0
        if self.ready_stream is not None:
            # Before the next receive, which lets the sender record it again.
            self.ready_stream.wait_event(self.peer_events[seq % _NUM_EVENTS])
            if gather is not None:
                chunks = []
                for key in self.recv_chunked:
                    r = self.recv_layout[key]
                    nbytes = numel[key] // tp.world_size * r.row_bytes
                    chunks.append((r.offset + tp.rank_in_group * nbytes, nbytes))
                gather_seq = gather.run(self.ready_stream, self.recv_ptr, chunks)
            ready = self.ready_stream.record_event()

        def copy_in() -> None:
            stream = torch.cuda.current_stream()
            if ready is None:
                self.engines.wait_flag(stream, self.full, seq)
            else:
                stream.wait_event(ready)
            for key, view in src.items():
                if key in self.recv_chunked:
                    if gather is None:
                        view = tp.all_gather(view, 0)
                    view = view.view_as(out[key])
                out[key].copy_(view)
            if self.stage_empty is None:
                self.engines.write_flag(stream, self.peer_empty, seq)
            else:
                _CudaCopyEngines.write_remote_flag(
                    stream, self.peer_empty, seq, self.stage_empty
                )
            if gather is not None:
                gather.release(stream, gather_seq)

        return AsyncIntermediateTensors(out, comm_postprocess=[copy_in])

    def send(self, tensors: dict, pp_group: "GroupCoordinator") -> None:
        check_intermediate_tensors(tensors, self.send_specs)
        rows = {k: t.shape[0] for k, t in tensors.items()}
        self.seq += 1
        if self.events:
            # The next stage waits on step s's event before it receives s + 1.
            while self.pending and self.pending[0][2] <= self.seq - _NUM_EVENTS + 1:
                self.pending.popleft()[0].wait()
        if self.send_chunked:
            tp = get_tp_group()
            tensors = tensors | {
                k: tensors[k].reshape(
                    tp.world_size, tensors[k].numel() // tp.world_size
                )[tp.rank_in_group]
                for k in self.send_chunked
            }
        sent_rows = {k: t.shape[0] for k, t in tensors.items()}
        layout = self.send_layout
        if self.gather_next and _large_step(rows, self.send_chunked):
            # Each rank's chunk lands at its own place in the next stage's region.
            tp_rank = get_tp_group().rank_in_group
            layout = layout | {
                k: layout[k]._replace(
                    offset=layout[k].offset
                    + tp_rank * sent_rows[k] * layout[k].row_bytes
                )
                for k in self.send_chunked
            }

        # Main stream: pack once the previous peer copy is done.
        main = torch.cuda.current_stream()
        if self.peer_done is not None:
            main.wait_event(self.peer_done)
        for key, dst in _views(self.send_buf, layout, sent_rows).items():
            dst.copy_(tensors[key])
        packed = torch.cuda.Event()
        packed.record(main)

        # Side stream: peer copy once the receive region is empty, then publish.
        self.stream.wait_event(packed)
        self.engines.wait_flag(self.stream, self.empty, self.seq - 1)
        self.copier.copy(self.stream, layout, sent_rows, self.seq)
        self.peer_done = torch.cuda.Event()
        self.peer_done.record(self.stream)

        # After the step's event is recorded, which the next stage waits on.
        meta_work = pp_group.isend_object(dict(seq=self.seq, rows=rows), dst=self.dst)
        # gloo sends complete only in wait(), which blocks until the peer
        # receives. Step k+1's copy waited for empty >= k, so k was received.
        self.pending.append((meta_work, self.peer_done, self.seq))
        while len(self.pending) > 1 and self.pending[1][1].query():
            self.pending.popleft()[0].wait()


class CopyEngineBroadcast(PPBroadcast):
    """`PPBroadcast` on CUDA copy engines.

    Each receiver shares a buffer with its `full` flag and a receive region;
    the last rank shares one with an `empty` flag per receiver. Step N:

    - last rank: pack the tensors into its send buffer; per receiver, wait
      `empty >= N - 1`, peer-copy into its region and write its `full = N`.
    - receiver: wait `full >= N`, copy the region out and write `empty = N`.

    Receivers enqueue the wait at step N, well before the last rank samples
    that step; as a stream memory op it occupies no SM, unlike an NCCL receive
    kernel.

    Without NVLink (`use_events`), an interprocess event per receiver publishes
    step N instead of `full`: the last rank records it after the copy and then
    sends N over the CPU group, which the receiver awaits before it enqueues
    the wait. So `recv` blocks the host until the last rank has queued step N.
    All broadcasts of a chain share these messages, so every rank must call
    them in one order.
    """

    def __init__(
        self,
        setup: _ChainSetup,
        specs: dict[str, BroadcastSpec],
        use_events: bool = False,
    ) -> None:
        """Part of a `CopyEngineTransport`'s collective setup."""
        rank, last = setup.pp_group.rank_in_group, setup.pp_group.world_size - 1
        is_last = rank == last
        self.pp_group, self.use_events = setup.pp_group, use_events
        # The last rank's event ring per receiver; a receiver's own, opened.
        self.events: list[list[torch.cuda.Event]] = []
        self.peer_events: list[torch.cuda.Event] = []
        # The last rank's messages that a receiver may not have taken yet.
        self.pending: deque[Any] = deque()
        self.layout = _layout(
            {k: torch.empty(n, dtype=d, device="meta") for k, (d, n) in specs.items()}
        )
        recv_nbytes = _DATA_OFFSET + _nbytes(self.layout)
        last_nbytes = _DATA_OFFSET + 8 * last

        def allocate() -> tuple[Any, ...]:
            ptr, handle = setup.allocate(last_nbytes if is_last else recv_nbytes)
            if use_events and is_last:
                self.events = [
                    [torch.cuda.Event(interprocess=True) for _ in range(_NUM_EVENTS)]
                    for _ in range(last)
                ]
            handles = [[e.ipc_handle() for e in ring] for ring in self.events]
            return ptr, handle, handles

        ranks = setup.step(allocate)
        ptr = ranks[rank][0]

        def connect() -> tuple[Any, ...]:
            if not is_last:
                if use_events:
                    device = torch.device(
                        "cuda", torch.accelerator.current_device_index()
                    )
                    self.peer_events = [
                        torch.cuda.Event.from_ipc_handle(device, handle)
                        for handle in ranks[last][2][rank]
                    ]
                return setup.open(ranks[last][1], last_nbytes), None, []
            send_ptr = setup.allocate_local(_nbytes(self.layout))
            copiers = []
            for r in range(last):
                peer = setup.open(ranks[r][1], recv_nbytes)
                copiers.append(
                    _CudaCopyEngines(
                        send_ptr,
                        peer + _DATA_OFFSET,
                        peer,
                        ptr + _ENGINE_OFFSET,
                        None,
                        not setup.one_node,
                    )
                )
            return None, send_ptr, copiers

        last_ptr, send_ptr, self.copiers = setup.step(connect)[rank]
        if use_events and is_last:
            for r, copier in enumerate(self.copiers):
                copier.events = self.events[r]
        self.seq = 0
        if is_last:
            self.send_buf = _device_bytes(send_ptr, _nbytes(self.layout))
            self.empty = [ptr + _DATA_OFFSET + 8 * r for r in range(last)]
        else:
            self.recv_buf = _device_bytes(ptr + _DATA_OFFSET, _nbytes(self.layout))
            self.full = ptr
            self.peer_empty = last_ptr + _DATA_OFFSET + 8 * rank
            # Local staging for the empty flag written to another node, or over
            # PCIe.
            direct = setup.one_node and not use_events
            self.stage_empty = None if direct else ptr + 16

    def send(self, tensors: dict[str, torch.Tensor]) -> None:
        stream = torch.cuda.current_stream()
        self.seq += 1
        numel = {k: t.numel() for k, t in tensors.items()}
        assert all(n <= self.layout[k].max_rows for k, n in numel.items()), numel
        # Packing is stream-ordered after the previous step's peer copies.
        for key, dst in _views(self.send_buf, self.layout, numel).items():
            dst.copy_(tensors[key].reshape(-1))
        # A receiver enqueues its wait on a step's event before it takes the
        # next message, so this bound keeps events from being recorded under it.
        while len(self.pending) > (_NUM_EVENTS - 2) * len(self.copiers):
            self.pending.popleft().wait()
        for empty, copier in zip(self.empty, self.copiers):
            _CudaCopyEngines.wait_flag(stream, empty, self.seq - 1)
            copier.copy(stream, self.layout, numel, self.seq)
        if self.use_events:
            message = (*self.layout, self.seq)
            for r in range(len(self.copiers)):
                self.pending.append(self.pp_group.isend_object(message, dst=r))

    def can_defer_recv(self) -> bool:
        # Posted later, a receive blocks the host for less long.
        return self.use_events

    def recv(self, shapes: dict[str, tuple[int, ...]]) -> dict[str, torch.Tensor]:
        stream = torch.cuda.current_stream()
        self.seq += 1
        if self.use_events:
            message = self.pp_group.recv_object(src=self.pp_group.world_size - 1)
            assert message == (*self.layout, self.seq), message
            stream.wait_event(self.peer_events[self.seq % _NUM_EVENTS])
        else:
            _CudaCopyEngines.wait_flag(stream, self.full, self.seq)
        numel = {k: math.prod(shape) for k, shape in shapes.items()}
        out = {
            k: view.clone().view(shapes[k])
            for k, view in _views(self.recv_buf, self.layout, numel).items()
        }
        if self.stage_empty is None:
            _CudaCopyEngines.write_flag(stream, self.peer_empty, self.seq)
        else:
            _CudaCopyEngines.write_remote_flag(
                stream, self.peer_empty, self.seq, self.stage_empty
            )
        return out
