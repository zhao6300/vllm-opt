# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in b12x PCIe all-reduces for tensor parallelism on SM12x boxes.

`B12xPcieAllReduce` (oneshot, small messages) is described below;
`B12xPcieDmaAllReduce` (copy-engine ring, prefill sizes) at its class.

`VLLM_ALLREDUCE_USE_B12X_PCIE=1` routes small TP all-reduces through
FlashInfer's embedded b12x `comm.pcie.AllReduce` (the all-peer oneshot
runtime for TP2/4/6/8) over CUDA-IPC peer buffers, for PCIe-only boxes where
vLLM's custom all-reduce is unavailable and NCCL pays its latency floor.

b12x compiles one launcher per input shape and channel, so only shapes whose
row count is a CUDA graph capture size and whose size is at most
`VLLM_ALLREDUCE_B12X_PCIE_MAX_BYTES` take it; everything else keeps the next
backend (NCCL). Eager calls use one logical channel bound to the first eager
stream; each `graph_capture()` scope owns its own graph channel, as b12x
requires one per independently replayable graph set. A shape's plan is
prepared on its first eager call (graph capture warmups run eagerly inside
the capture scope); a capture that meets an unprepared shape keeps NCCL.
Every decision depends only on values all ranks share (shape, dtype, the
order of capture scopes, agreed preparation results), because a rank that
takes a different collective than its peers would hang them.
"""

import os
import threading
from contextlib import contextmanager
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)

_SUPPORTED_WORLD_SIZES = (2, 4, 6, 8)
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
_EAGER_CHANNEL = "vllm_eager"


def _dma_wire_mode() -> str:
    """Resolve the DMA wire mode, defaulting to the lossless BF16/FP16 wire.

    The vLLM variable wins over b12x's own `B12X_PCIE_DMA_FP8`; an empty value
    keeps the lossless wire. b12x validates the mode and raises for an
    unrecognized one, which the setup below reports and falls back from.
    """
    raw = envs.VLLM_ALLREDUCE_B12X_PCIE_DMA_FP8.strip()
    if not raw:
        raw = os.getenv("B12X_PCIE_DMA_FP8", "").strip()
    return raw or "0"


def _canonical(inp: torch.Tensor) -> torch.Tensor:
    """`inp` with the row-major strides of its shape.

    `is_contiguous()` ignores the stride of a size-1 dim, so a contiguous
    one-row tensor can be `(1, H)` with stride `(1, 1)` (e.g. a transposed
    `(H, 1)` matmul output, as DP dummy batches and single-token steps
    produce). b12x keys the graph resources it binds when preparing a plan by
    shape and stride, so running a plan prepared for `(H, 1)` strides on
    `(1, 1)` raises "oneshot graph resources were not bound during
    preparation". A view with canonical strides addresses the same memory.
    """
    if inp.dim() <= 1:
        return inp
    stride, expected = inp.stride(), 1
    canonical = True
    for size, step in zip(reversed(inp.shape), reversed(stride)):
        if step != expected:
            canonical = False
            break
        expected *= size
    return inp if canonical else inp.view(-1).view(inp.shape)


def _agree(group: ProcessGroup, ok: bool) -> bool:
    """Whether every rank of `group` reports success."""
    flag = torch.tensor([1 if ok else 0], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
    return int(flag.item()) == 1


class B12xPcieAllReduce:
    """vLLM lifecycle wrapper for b12x's PCIe oneshot all-reduce."""

    def __init__(self, group: ProcessGroup, device: int | str | torch.device):
        self.disabled = True
        self.group = group
        self.device = torch.device(device)
        self.world_size = dist.get_world_size(group)
        self.max_bytes = max(16, envs.VLLM_ALLREDUCE_B12X_PCIE_MAX_BYTES)
        self._runtime: Any = None
        self._require_prepared: Any = None
        # (channel key, shape, stride, dtype) -> prepared plan
        self._plans: dict[tuple, Any] = {}
        self._failed: set[tuple] = set()
        self._capture_index = 0
        self._capture_key: str | None = None
        self._eager_stream: torch.cuda.Stream | None = None
        self._allowed_rows: frozenset[int] | None = None
        # Row counts of the all-reduces met inside graph_capture scopes.
        self._capture_rows: set[int] = set()

        if not current_platform.is_cuda() or not (
            current_platform.is_device_capability_family(120)
        ):
            logger.warning_once(
                "VLLM_ALLREDUCE_USE_B12X_PCIE is set but the device is not SM12x; "
                "keeping the other all-reduce backends."
            )
            return
        if self.world_size not in _SUPPORTED_WORLD_SIZES:
            logger.warning_once(
                "b12x PCIe all-reduce does not support world_size=%d (supported "
                "%s); keeping the other all-reduce backends.",
                self.world_size,
                _SUPPORTED_WORLD_SIZES,
            )
            return
        from vllm.distributed.parallel_state import in_the_same_node_as

        if not all(in_the_same_node_as(group, source_rank=0)):
            logger.warning_once(
                "b12x PCIe all-reduce needs every rank on one node; keeping the "
                "other all-reduce backends."
            )
            return

        runtime = None
        error: Exception | None = None
        try:
            from b12x.comm import pcie
            from b12x.preparation import require_prepared

            if not pcie.is_supported(self.device):
                raise RuntimeError("b12x comm.pcie reports unsupported")
            runtime = pcie.AllReduce.from_exchange_group(
                exchange_group=group,
                device=self.device,
                eager_buffer_bytes=self.max_bytes,
                max_size=self.max_bytes,
            )
            if runtime.algorithm != "oneshot":
                raise RuntimeError(f"unexpected b12x algorithm {runtime.algorithm}")
            runtime.prepare_channels((_EAGER_CHANNEL,))
            self._require_prepared = require_prepared
        except Exception as e:  # noqa: BLE001 - agree below, then fall back
            error = e
        if not _agree(group, error is None):
            logger.warning(
                "b12x PCIe all-reduce setup failed on %s; keeping the other "
                "all-reduce backends: %s",
                "this rank" if error is not None else "a peer rank",
                error,
            )
            if runtime is not None:
                try:
                    runtime.close()
                except Exception:  # noqa: BLE001
                    logger.debug("b12x PCIe all-reduce close failed", exc_info=True)
            return
        self._runtime = runtime
        self.disabled = False
        logger.info_once(
            "Initialized b12x PCIe all-reduce for TP%d (up to %d bytes per call).",
            self.world_size,
            self.max_bytes,
        )

    def _rows_allowed(self, rows: int) -> bool:
        """Rows of a CUDA graph's batch: met inside a `graph_capture` scope
        (warmup and capture, which every rank runs alike), or a capture size of
        the current config."""
        if self._capture_key is not None:
            self._capture_rows.add(rows)
            return True
        if rows in self._capture_rows:
            return True
        if self._allowed_rows is None:
            from vllm.config import get_current_vllm_config_or_none

            config = get_current_vllm_config_or_none()
            sizes = (
                getattr(config.compilation_config, "cudagraph_capture_sizes", None)
                if config is not None
                else None
            ) or ()
            allowed = frozenset(int(size) for size in sizes if size > 0)
            if not allowed:
                if envs.VLLM_B12X_PCIE_LOG_REJECTS:
                    compilation = getattr(config, "compilation_config", None)
                    logger.info_once(
                        "b12x PCIe all-reduce found no capture sizes in the "
                        "current config (config=%s, thread=%s, "
                        "cudagraph_capture_sizes=%s, cudagraph_mode=%s).",
                        None if config is None else type(config).__name__,
                        threading.current_thread().name,
                        getattr(compilation, "cudagraph_capture_sizes", None),
                        getattr(compilation, "cudagraph_mode", None),
                    )
                # A call before the capture sizes are known (no current config,
                # or one not yet resolved) must not turn the oneshot off for
                # good: look again on the next call.
                return False
            self._allowed_rows = allowed
        return rows in self._allowed_rows

    def _channel_key(self) -> str:
        return self._capture_key if self._capture_key is not None else _EAGER_CHANNEL

    def should_use(self, inp: torch.Tensor) -> bool:
        reason = self._reject_reason(inp)
        if reason is not None and envs.VLLM_B12X_PCIE_LOG_REJECTS:
            # One line per reason and shape: says why an all-reduce keeps NCCL.
            logger.info_once(
                "b12x PCIe all-reduce keeps NCCL for shape %s stride %s "
                "(capturing=%s, channel=%s): %s",
                tuple(inp.shape),
                inp.stride(),
                torch.cuda.is_current_stream_capturing(),
                self._channel_key(),
                reason,
            )
        return reason is None

    def _reject_reason(self, inp: torch.Tensor) -> str | None:
        """Why `inp` cannot take the oneshot, or None when it can."""
        if self.disabled:
            return "disabled"
        if not inp.is_cuda or inp.dtype not in _SUPPORTED_DTYPES:
            return f"device/dtype {inp.device}/{inp.dtype}"
        if inp.dim() == 0 or not inp.is_contiguous():
            return "0-dim or non-contiguous"
        nbytes = inp.numel() * inp.element_size()
        if nbytes == 0 or nbytes > self.max_bytes or nbytes % 16:
            return f"{nbytes} bytes (max {self.max_bytes}, multiple of 16)"
        rows = inp.numel() // int(inp.shape[-1])
        if not self._rows_allowed(rows):
            allowed = sorted((self._allowed_rows or set()) | self._capture_rows)
            return f"{rows} rows not a capture size (allowed: {allowed or 'none yet'})"
        key = self._key(_canonical(inp))
        if key in self._failed:
            return "plan preparation failed earlier"
        capturing = torch.cuda.is_current_stream_capturing()
        if self._capture_key is None and not capturing:
            # The eager channel is stream-affine; other streams keep NCCL.
            stream = torch.cuda.current_stream(self.device)
            if self._eager_stream is not None and stream != self._eager_stream:
                return "eager call on a stream other than the eager channel's"
        if key in self._plans:
            return None
        if capturing:
            logger.warning_once(
                "b12x PCIe all-reduce met a shape without a prepared plan during "
                "CUDA graph capture; that all-reduce keeps NCCL."
            )
            return "no prepared plan during capture"
        return None

    def _plan(self, inp: torch.Tensor, key: tuple) -> Any | None:
        plan = self._plans.get(key)
        if plan is not None:
            return plan
        channel_id = None if self._capture_key is not None else _EAGER_CHANNEL
        error: Exception | None = None
        try:
            plan = self._runtime.plan(inp, channel_id=channel_id)
            state = self._require_prepared(plan, "comm.pcie", inp.device)
            # `require_prepared` only compiles the launchers. The graph
            # resources a prepared run looks up (b12x's per-channel
            # `plain_graph_plans[shape, stride]`) are installed by binding an
            # input of the declared metadata, which b12x otherwise does only in
            # a preparation session. Without it every run of the plan raises
            # "oneshot graph resources were not bound during preparation".
            # This path never runs during CUDA graph capture (`should_use`
            # keeps NCCL for an unprepared shape there), as binding requires.
            bind_input = getattr(state, "bind_input", None)
            if bind_input is not None:
                bind_input(inp)
        except Exception as e:  # noqa: BLE001 - agree below, then fall back
            error = e
        if not _agree(self.group, error is None):
            logger.warning_once(
                "b12x PCIe all-reduce could not prepare shape %s (%s); it keeps "
                "NCCL: %s",
                tuple(inp.shape),
                "this rank" if error is not None else "a peer rank",
                error,
            )
            self._failed.add(key)
            return None
        self._plans[key] = plan
        return plan

    def _key(self, inp: torch.Tensor) -> tuple:
        # b12x binds a plan's graph resources to the exact shape and stride.
        return (self._channel_key(), tuple(inp.shape), inp.stride(), inp.dtype)

    def all_reduce(self, inp: torch.Tensor) -> torch.Tensor | None:
        """The reduced tensor, or None to fall through to the next backend."""
        inp = _canonical(inp)
        key = self._key(inp)
        plan = self._plan(inp, key)
        if plan is None:
            return None
        if (
            self._capture_key is None
            and self._eager_stream is None
            and not torch.cuda.is_current_stream_capturing()
        ):
            self._eager_stream = torch.cuda.current_stream(self.device)
        return self._runtime.all_reduce(
            inp,
            plan=plan,
            channel_id=_EAGER_CHANNEL if self._capture_key is None else None,
        )

    @contextmanager
    def capture(self):
        """Own one b12x graph channel for this graph-capture scope.

        Entered by `GroupCoordinator.graph_capture` before CUDA capture
        starts; every rank enters its scopes in the same order, so the
        counter gives every rank the same channel id.
        """
        if self.disabled:
            yield
            return
        self._capture_index += 1
        channel_id = f"vllm_graph_{self._capture_index}"
        with self._runtime.capture(channel_id=channel_id):
            previous = self._capture_key
            self._capture_key = channel_id
            try:
                yield
            finally:
                self._capture_key = previous

    def destroy(self) -> None:
        runtime, self._runtime = self._runtime, None
        self.disabled = True
        self._plans.clear()
        if runtime is not None:
            runtime.close()


_DMA_SUPPORTED_WORLD_SIZES = (2, 4, 6, 8)


class B12xPcieDmaAllReduce:
    """vLLM lifecycle wrapper for b12x's PCIe copy-engine ring all-reduce.

    `VLLM_ALLREDUCE_USE_B12X_PCIE_DMA=1` sends TP all-reduces of
    `VLLM_ALLREDUCE_B12X_PCIE_DMA_MIN_BYTES` up to `..._MAX_BYTES` (prefill
    sizes) through `comm.pcie.DmaAllReduce`: a reduce-scatter + all-gather
    ring whose data plane is copy-engine peer copies, with the SMs only
    synchronizing and reducing. The wire is lossless BF16/FP16 by default;
    `VLLM_ALLREDUCE_B12X_PCIE_DMA_FP8` (or b12x's `B12X_PCIE_DMA_FP8`) selects
    a compressed mode (`i8_ring`, `i8_a2a`, `mx_ring`, ...), which is lossy
    and applies only to BF16 calls whose per-rank shard is a multiple of 128
    elements. b12x compiles its launchers per world size and wire mode only,
    so one plan serves every shape and CUDA graphs capture it directly. Eager
    lossless calls up to `VLLM_ALLREDUCE_B12X_PCIE_DMA_REPLAY_MAX_BYTES`
    replay b12x's pre-captured power-of-two rings (BF16 prepared at init,
    other dtypes on their first eager call); larger or compressed calls
    launch the ring directly. All calls share one ring scratch, so an eager
    call on a new stream first waits for the previous stream, and each
    `graph_capture()` scope synchronizes the device on entry and exit.
    """

    def __init__(self, group: ProcessGroup, device: int | str | torch.device):
        self.disabled = True
        self.group = group
        self.device = torch.device(device)
        self.world_size = dist.get_world_size(group)
        self.wire_mode = _dma_wire_mode()
        alignment = self.world_size * 8 * 2
        self.max_bytes = envs.VLLM_ALLREDUCE_B12X_PCIE_DMA_MAX_BYTES
        self.max_bytes -= self.max_bytes % alignment
        self.min_bytes = max(1, envs.VLLM_ALLREDUCE_B12X_PCIE_DMA_MIN_BYTES)
        self.eager_min_bytes = max(0, envs.VLLM_ALLREDUCE_B12X_PCIE_DMA_EAGER_MIN_BYTES)
        self._runtime: Any = None
        self._plan: Any = None
        self._replays: dict[torch.dtype, bool] = {}
        # Stream of the last eager call; a call on another stream waits for it
        # because every call shares one ring scratch.
        self._last_stream: torch.cuda.Stream | None = None

        if not current_platform.is_cuda() or not (
            current_platform.is_device_capability_family(120)
        ):
            logger.warning_once(
                "VLLM_ALLREDUCE_USE_B12X_PCIE_DMA is set but the device is not "
                "SM12x; keeping the other all-reduce backends."
            )
            return
        if self.world_size not in _DMA_SUPPORTED_WORLD_SIZES:
            logger.warning_once(
                "b12x PCIe DMA all-reduce does not support world_size=%d; keeping "
                "the other all-reduce backends.",
                self.world_size,
            )
            return
        if self.max_bytes < self.min_bytes:
            logger.warning_once(
                "b12x PCIe DMA all-reduce max_bytes=%d is below min_bytes=%d; "
                "keeping the other all-reduce backends.",
                self.max_bytes,
                self.min_bytes,
            )
            return
        from vllm.distributed.parallel_state import in_the_same_node_as

        if not all(in_the_same_node_as(group, source_rank=0)):
            logger.warning_once(
                "b12x PCIe DMA all-reduce needs every rank on one node; keeping "
                "the other all-reduce backends."
            )
            return

        runtime = None
        error: Exception | None = None
        try:
            from b12x.comm import pcie
            from b12x.comm.pcie._dma_preparation import query_from_metadata
            from b12x.preparation import require_prepared

            if not pcie.is_supported(self.device):
                raise RuntimeError("b12x comm.pcie reports unsupported")
            runtime = pcie.DmaAllReduce(
                exchange_group=group,
                device=self.device,
                max_bytes=self.max_bytes,
                fp8=self.wire_mode,
            )
            elements = self.max_bytes // torch.bfloat16.itemsize
            query = query_from_metadata(
                runtime, shape=(elements,), dtype=torch.bfloat16
            )
            plan = pcie.plan(query, runtime=runtime)
            state = require_prepared(plan, "comm.pcie", self.device)
            # Load the kernels now rather than inside a later CUDA capture.
            runtime._prime_prepared(state)
            self._plan = plan
        except Exception as e:  # noqa: BLE001 - agree below, then fall back
            error = e
        if not _agree(group, error is None):
            logger.warning(
                "b12x PCIe DMA all-reduce setup failed on %s; keeping the other "
                "all-reduce backends: %s",
                "this rank" if error is not None else "a peer rank",
                error,
            )
            if runtime is not None:
                try:
                    runtime.close()
                except Exception:  # noqa: BLE001
                    logger.debug("b12x PCIe DMA close failed", exc_info=True)
            self._plan = None
            return
        self._runtime = runtime
        self.disabled = False
        logger.info_once(
            "Initialized b12x PCIe DMA all-reduce for TP%d (%d to %d bytes per "
            "call, wire mode %s).",
            self.world_size,
            self.min_bytes,
            self.max_bytes,
            self.wire_mode,
        )
        self._maybe_prepare_replay(torch.bfloat16)

    def should_use(self, inp: torch.Tensor) -> bool:
        if self.disabled or not inp.is_cuda or inp.dtype not in _SUPPORTED_DTYPES:
            return False
        if not inp.is_contiguous() or inp.numel() % (self.world_size * 8):
            return False
        nbytes = inp.numel() * inp.element_size()
        if (
            not torch.cuda.is_current_stream_capturing()
            and nbytes < self.eager_min_bytes
        ):
            # The eager launch has a fixed floor; small messages keep the
            # next backend (NCCL).
            return False
        return self.min_bytes <= nbytes <= self.max_bytes

    def _maybe_prepare_replay(self, dtype: torch.dtype) -> None:
        """Pre-capture b12x's eager replay rings for `dtype`, collectively."""
        if dtype in self._replays:
            return
        # Replay rings are lossless only; compressed wires launch directly.
        compressed = getattr(self._runtime, "_fp8", self.wire_mode not in ("0", "off"))
        limit = min(
            self.max_bytes, max(0, envs.VLLM_ALLREDUCE_B12X_PCIE_DMA_REPLAY_MAX_BYTES)
        )
        elements = limit // dtype.itemsize
        elements -= elements % (self.world_size * 8)
        if compressed or elements <= 0 or limit < self.min_bytes:
            self._replays[dtype] = False
            return
        error: Exception | None = None
        try:
            self._runtime.prepare_eager_replay(dtype, max_elements=elements)
        except Exception as e:  # noqa: BLE001 - eager calls still run unreplayed
            error = e
        ok = _agree(self.group, error is None)
        self._replays[dtype] = ok
        if not ok:
            logger.warning_once(
                "b12x PCIe DMA eager replay for %s is unavailable (%s); eager "
                "all-reduces launch the ring directly: %s",
                dtype,
                "this rank" if error is not None else "a peer rank",
                error,
            )

    def all_reduce(self, inp: torch.Tensor) -> torch.Tensor:
        if not torch.cuda.is_current_stream_capturing():
            stream = torch.cuda.current_stream(self.device)
            last = self._last_stream
            if last is not None and last != stream:
                # Order this call after the previous stream's ring traffic.
                stream.wait_stream(last)
            self._last_stream = stream
            self._maybe_prepare_replay(inp.dtype)
        out = torch.empty_like(inp)
        return self._runtime.all_reduce(inp, plan=self._plan, out=out)

    @contextmanager
    def capture(self):
        """Fence eager ring traffic around a `graph_capture()` scope.

        The captured graphs and eager calls share one ring scratch, so the
        device is synchronized before capture starts and after it ends.
        """
        if self.disabled:
            yield
            return
        torch.cuda.synchronize(self.device)
        self._last_stream = None
        try:
            yield
        finally:
            torch.cuda.synchronize(self.device)
            self._last_stream = None

    def destroy(self) -> None:
        runtime, self._runtime = self._runtime, None
        self.disabled = True
        self._plan = None
        if runtime is not None:
            runtime.close()
