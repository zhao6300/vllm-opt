# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import contextlib
import functools
import importlib
import importlib.util
import math
import os
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

import torch

import vllm.envs as envs
from vllm.config import get_current_vllm_config
from vllm.config.kernel import (
    FLASHINFER_MOE_EP_BACKENDS,
    FLASHINFER_MOE_EP_CUTEDSL,
    FLASHINFER_MOE_EP_DEEP_GEMM,
)
from vllm.distributed import get_ep_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.config import RoutingMethodType
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8Dynamic128Sym,
    kFp8Static128BlockSym,
    kMxfp4Static,
    kNvfp4Static,
)
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import _import_deep_gemm

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEQuantConfig,
    )
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

logger = init_logger(__name__)

FlashInferMoeEpKernel = Literal["cutedsl", "deep_gemm"]
FlashInferMoeEpWeightFormat = Literal["nvfp4", "mxfp4", "fp8_block"]
Sm90WeightFormat = Literal["fp8_block", "mxfp4"]
_WEIGHT_FORMATS: dict[QuantKey | None, FlashInferMoeEpWeightFormat] = {
    kNvfp4Static: "nvfp4",
    kMxfp4Static: "mxfp4",
    kFp8Static128BlockSym: "fp8_block",
}

# FP4 weights run on the Blackwell megakernels (SM107 included). Block FP8 and
# MXFP4 weights run on the Hopper pull-style CuTeDSL megakernels with FP8
# activations.
_SM90_CAPABILITY = (9, 0)
_BLACKWELL_CAPABILITIES = frozenset({(10, 0), (10, 3)})
_SM107_CAPABILITY = (10, 7)
_FORMAT_CAPABILITIES: dict[FlashInferMoeEpWeightFormat, frozenset[tuple[int, int]]] = {
    "nvfp4": _BLACKWELL_CAPABILITIES | {_SM107_CAPABILITY},
    "mxfp4": _BLACKWELL_CAPABILITIES | {_SM107_CAPABILITY, _SM90_CAPABILITY},
    "fp8_block": frozenset({_SM90_CAPABILITY}),
}
# SM120 (RTX PRO 6000 Blackwell): FlashInfer's MXFP4 x MXFP8 and NVFP4 x NVFP4
# CuTeDSL megakernels, which dispatch and combine over PCIe P2P inside the
# kernel. Opt-in (VLLM_FLASHINFER_MOE_EP_SM120); off, SM120 stays unsupported.
_SM120_CAPABILITY = (12, 0)
if envs.VLLM_FLASHINFER_MOE_EP_SM120:
    for _format in ("mxfp4", "nvfp4"):
        _FORMAT_CAPABILITIES[_format] = _FORMAT_CAPABILITIES[_format] | {
            _SM120_CAPABILITY
        }


def _sm120_workspace_capacities() -> tuple[int, ...]:
    """Extra per-rank workspace capacities for the SM120 megakernel.

    The kernel runs its whole workspace, so smaller batches get their own;
    every EP rank selects by the same (rank-uniform) token count. FlashInfer
    pools a capacity's workspace and compiles its kernels once across layers,
    but builds and graph-captures a frontend per layer and capacity, so each
    extra capacity adds one such setup per MoE layer at startup. The default,
    128, covers DSpark decode on TP4 (384 rows / 4 ranks); larger batches use
    the full workspace.
    """
    raw = envs.VLLM_FLASHINFER_MOE_EP_SM120_WORKSPACE_TOKENS
    capacities = sorted(
        {int(value) for value in raw.replace(" ", "").split(",") if value}
    )
    return tuple(capacity for capacity in capacities if capacity > 0)


_SUPPORTED_CAPABILITIES = frozenset().union(*_FORMAT_CAPABILITIES.values())
_SM107_ROUTE_CHECK_ENV = "FLASHINFER_SM107_MEGA_CHECK_ROUTES"


def _current_capability() -> tuple[int, int] | None:
    capability = current_platform.get_device_capability()
    if capability is None:
        return None
    return capability.major, capability.minor


def supports_current_device() -> bool:
    return _current_capability() in _SUPPORTED_CAPABILITIES


def is_sm107_device() -> bool:
    return _current_capability() == _SM107_CAPABILITY


def is_sm120_moe_ep_device() -> bool:
    """SM120 with the opt-in megakernels enabled."""
    return (
        _current_capability() == _SM120_CAPABILITY
        and _SM120_CAPABILITY in _FORMAT_CAPABILITIES["mxfp4"]
    )


@functools.cache
def sm120_moe_ep_kernel() -> str:
    """SM120 MXFP4 megakernel variant selected by env."""
    value = envs.VLLM_FLASHINFER_DSV41_SM120_MOE_EP_KERNEL.strip().lower()
    value = value or "cutedsl"
    if value not in ("cutedsl", "cake", "nosync"):
        raise ValueError(
            "VLLM_FLASHINFER_DSV41_SM120_MOE_EP_KERNEL must be cutedsl, cake or "
            f"nosync, got {value!r}"
        )
    return value


def _cake_transport_table() -> str | tuple[int, ...]:
    raw = envs.VLLM_FLASHINFER_DSV41_SM120_MOE_EP_TRANSPORT_TABLE.strip()
    if "," not in raw:
        return raw or "all_gin"
    return tuple(int(cell) for cell in raw.split(","))


def _cake_swiglu_limit(moe: FusedMoEConfig) -> int:
    limit = moe.swiglu_limit
    if limit is None or not math.isfinite(limit):
        return 0
    if float(limit) != int(limit):
        raise ValueError(
            f"the SM120 cake megakernel takes an integer swiglu_limit, got {limit}"
        )
    return int(limit)


@functools.cache
def _has_sm120_nvfp4_megakernel() -> bool:
    """Whether FlashInfer ships the SM120 NVFP4 megakernel (0.7.7 or newer)."""
    try:
        module = importlib.import_module("flashinfer.moe_ep")
    except ImportError:
        return False
    return hasattr(module, "Sm120_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig")


@functools.cache
def _has_sm120_cake_megamoe() -> bool:
    """Whether FlashInfer's SM120 cake megakernel can build against NCCL 2.30.7."""
    try:
        from flashinfer.moe_ep.shims.sm120.cake_mxfp4 import (
            cake_sm120_megamoe_available,
        )
    except ImportError:
        return False
    return bool(cake_sm120_megamoe_available())


def sm90_weight_format(quant_config: FusedMoEQuantConfig) -> Sm90WeightFormat | None:
    """Weight format for the current Hopper device, if supported."""
    if _current_capability() != _SM90_CAPABILITY:
        return None
    if quant_config.use_fp8_w8a8 and quant_config.is_block_quantized:
        return "fp8_block"
    if quant_config.weight_quant_dtype == "mxfp4":
        return "mxfp4"
    return None


_E2M1_LUT = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


@dataclass(frozen=True, slots=True)
class FlashInferMoeEpBackendSpec:
    kernel: FlashInferMoeEpKernel
    weight_formats: frozenset[FlashInferMoeEpWeightFormat]


@dataclass(frozen=True, slots=True)
class FlashInferMoeEpWeights:
    w13: torch.Tensor
    w2: torch.Tensor
    w13_scale: torch.Tensor | None = None
    w2_scale: torch.Tensor | None = None


@dataclass(frozen=True, slots=True)
class FlashInferMoeEpEpilogue:
    input_norm_const: float = 1.0
    fc1_alpha: torch.Tensor | None = None
    fc2_alpha: torch.Tensor | None = None
    fc1_norm_const: torch.Tensor | None = None


_BACKEND_SPECS = {
    FLASHINFER_MOE_EP_CUTEDSL: FlashInferMoeEpBackendSpec(
        kernel="cutedsl",
        weight_formats=frozenset({"nvfp4", "mxfp4", "fp8_block"}),
    ),
    FLASHINFER_MOE_EP_DEEP_GEMM: FlashInferMoeEpBackendSpec(
        kernel="deep_gemm",
        weight_formats=frozenset({"mxfp4"}),
    ),
}

assert frozenset(_BACKEND_SPECS) == FLASHINFER_MOE_EP_BACKENDS


def flashinfer_moe_ep_backend_spec(
    moe_backend: str,
) -> FlashInferMoeEpBackendSpec:
    try:
        return _BACKEND_SPECS[moe_backend]
    except KeyError:
        raise ValueError(
            f"{moe_backend!r} is not a FlashInfer MoE-EP backend; expected "
            f"one of {sorted(_BACKEND_SPECS)}"
        ) from None


def flashinfer_moe_ep_unsupported_reasons(
    moe: FusedMoEConfig,
    weight_key: QuantKey | None,
    activation_key: QuantKey | None,
) -> tuple[str, ...]:
    """Deployment constraints of the megakernel beyond the framework's checks.

    `activation_key` is `None` for MXFP4 checkpoints (the kernel quantizes
    bf16 activations itself) but marks a W4A16 recipe for NVFP4 weights.
    """
    spec = flashinfer_moe_ep_backend_spec(moe.moe_backend)
    capability = _current_capability()
    unsupported: list[str] = []
    weight_format = _WEIGHT_FORMATS.get(weight_key)
    if weight_format is None:
        unsupported.append(f"weight scheme {weight_key}")
    elif weight_format not in spec.weight_formats:
        unsupported.append(f"{weight_format.upper()} weights")
    elif capability not in _FORMAT_CAPABILITIES[weight_format]:
        unsupported.append(f"{weight_format.upper()} weights on this GPU")
    elif spec.kernel == "deep_gemm" and capability == _SM90_CAPABILITY:
        unsupported.append("FlashInfer DeepGEMM kernel on Hopper")
    elif spec.kernel == "deep_gemm" and capability not in _BLACKWELL_CAPABILITIES:
        unsupported.append(f"{weight_format.upper()} weights on this GPU")
    if weight_key == kNvfp4Static and activation_key is None:
        unsupported.append("A16 activations with NVFP4 weights")
    if weight_key == kFp8Static128BlockSym and activation_key != kFp8Dynamic128Sym:
        unsupported.append(f"activation scheme {activation_key} with block FP8")
    if moe.skip_final_all_reduce:
        unsupported.append("skip_final_all_reduce")
    if moe.in_dtype != torch.bfloat16:
        unsupported.append(f"activation dtype {moe.in_dtype}")
    if moe.swiglu_alpha is not None or moe.swiglu_beta is not None:
        unsupported.append("custom SwiGLU alpha or beta")
    if (
        spec.kernel == "deep_gemm"
        and moe.routing_method is not RoutingMethodType.DeepseekV4
    ):
        unsupported.append(f"routing method {moe.routing_method.name}")

    vllm_config = get_current_vllm_config()
    if vllm_config.weight_transfer_config is not None:
        unsupported.append("runtime weight transfer")
    if vllm_config.parallel_config.enable_dbo:
        unsupported.append("dual batch overlap")
    # NVSHMEM bootstrap needs global ranks, which stateless EP groups lack.
    if (
        spec.kernel == "cutedsl"
        and (capability == _SM107_CAPABILITY or is_sm120_moe_ep_device())
        and vllm_config.parallel_config.enable_elastic_ep
    ):
        sm = "SM107" if capability == _SM107_CAPABILITY else "SM120"
        unsupported.append(f"Elastic EP on {sm}")
    # FlashInfer keeps a per-expert scale of the Hopper MXFP4 weights outside
    # the layer parameters, where EPLB cannot move it.
    if vllm_config.parallel_config.enable_eplb and (
        spec.kernel == "deep_gemm"
        or (weight_format == "mxfp4" and capability == _SM90_CAPABILITY)
    ):
        unsupported.append("EPLB")
    elif is_sm120_moe_ep_device() and vllm_config.parallel_config.enable_eplb:
        unsupported.append("EPLB on SM120")
    if (
        is_sm120_moe_ep_device()
        and weight_format == "nvfp4"
        and not _has_sm120_nvfp4_megakernel()
    ):
        unsupported.append(
            "NVFP4 weights on SM120 without FlashInfer's SM120 NVFP4 megakernel "
            "(FlashInfer 0.7.7 or newer)"
        )
    if (
        is_sm120_moe_ep_device()
        and sm120_moe_ep_kernel() in ("cake", "nosync")
        and weight_format is not None
        and weight_format != "mxfp4"
    ):
        unsupported.append(
            f"{weight_format.upper()} weights with the SM120 cake/nosync megakernel "
            "(MXFP4 only)"
        )
    if (
        is_sm120_moe_ep_device()
        and sm120_moe_ep_kernel() in ("cake", "nosync")
        and not _has_sm120_cake_megamoe()
    ):
        unsupported.append(
            "SM120 cake/nosync megakernel without NCCL 2.30.7 headers and "
            "libnccl.so.2 (set NCCL_HOME or install nvidia-nccl-cu13==2.30.7)"
        )
    if (
        is_sm120_moe_ep_device()
        and spec.kernel == "cutedsl"
        and weight_format == "mxfp4"
        and sm120_moe_ep_kernel() == "cutedsl"
        and importlib.util.find_spec("nvshmem") is None
    ):
        # The SM120 CuTeDSL megakernel bootstraps NVSHMEM through nvshmem4py.
        unsupported.append(
            "SM120 without the nvshmem4py package (pip install nvshmem4py-cu13, "
            "or nvshmem4py-cu12 to match a CUDA 12 torch)"
        )
    return tuple(unsupported)


def validate_flashinfer_moe_ep_layer(layer: RoutedExperts) -> None:
    if layer.expert_map_manager.placement_strategy != "linear":
        raise ValueError(
            f"{layer.moe_config.moe_backend} requires contiguous linear "
            "expert placement"
        )


def apply_topk_in_fc1(
    moe: FusedMoEConfig,
    *,
    apply_router_weight_on_input: bool = False,
) -> bool:
    return (
        apply_router_weight_on_input
        or moe.routing_method is RoutingMethodType.DeepseekV4
    )


def _dequant_mxfp4_ue8m0_gran32(
    packed: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    raw = packed.view(torch.uint8)
    lut = torch.tensor(_E2M1_LUT, dtype=torch.float32, device=raw.device)
    values = torch.empty(
        raw.shape[0],
        raw.shape[1] * 2,
        dtype=torch.float32,
        device=raw.device,
    )
    values[:, ::2] = lut[(raw & 0x0F).to(torch.int64)]
    values[:, 1::2] = lut[(raw >> 4).to(torch.int64)]
    encoded_scale = (
        scale
        if scale.dtype == torch.float8_e8m0fnu
        else scale.view(torch.float8_e8m0fnu)
    )
    decoded_scale = encoded_scale.float()
    return (values * decoded_scale.repeat_interleave(32, dim=-1)).to(torch.bfloat16)


def _dequant_mxfp4_experts(
    weight: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    num_experts, output_size, packed_input_size = weight.shape
    result = torch.empty(
        num_experts,
        output_size,
        packed_input_size * 2,
        dtype=torch.bfloat16,
        device=weight.device,
    )
    for expert_id in range(num_experts):
        result[expert_id] = _dequant_mxfp4_ue8m0_gran32(
            weight[expert_id], scale[expert_id]
        )
    return result


def mxfp4_moe_ep_weights(
    moe_backend: str,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
) -> FlashInferMoeEpWeights:
    spec = flashinfer_moe_ep_backend_spec(moe_backend)
    if (
        spec.kernel == "deep_gemm"
        or is_sm107_device()
        or is_sm120_moe_ep_device()
        or _current_capability() == _SM90_CAPABILITY
    ):
        # The SM120 kernel also takes the MXFP4 pack as loaded.
        return FlashInferMoeEpWeights(w13, w2, w13_scale, w2_scale)
    return FlashInferMoeEpWeights(
        w13=_dequant_mxfp4_experts(w13, w13_scale),
        w2=_dequant_mxfp4_experts(w2, w2_scale),
    )


# The SM90 FP8 megakernel folds SwiGLU over FC1 rows ordered
# [pair, {gate, up}, _SM90_GATE_UP_INTERLEAVE].
_SM90_GATE_UP_INTERLEAVE = 8
_FP8_BLOCK = 128
# The SM90 FP8 megakernel runs its whole token buffer, with a launch geometry
# picked for that size, so small batches get small buffers of their own.
_SM90_WORKSPACE_CAPACITIES = (64, 256, 1024)


def sm90_fp8_block_moe_ep_weights(
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reorder block-FP8 `w13` (gate rows, then up rows) for the SM90 kernel.

    After the gate/up interleave a 128-row scale block holds 64 gate and 64 up
    rows from two checkpoint blocks. Both take the larger of the two scales and
    the other half is rescaled. Power-of-two scales make that an exponent
    shift, so only values that drop out of the E4M3 normal range round.

    Args:
        w13: `(E, 2 * I, H)` E4M3 weights.
        w13_scale: `(E, 2 * I / 128, H / 128)` float32 dequantization scales.

    Returns:
        The `(E, 2 * I, H)` weights in kernel row order and their
        `(E, 2 * I / 128, H / 128)` scales.

    """
    num_experts, two_i, hidden = w13.shape
    intermediate = two_i // 2
    num_blocks = intermediate // _FP8_BLOCK
    assert intermediate % _FP8_BLOCK == 0 and hidden % _FP8_BLOCK == 0, w13.shape
    assert w13_scale.shape == (num_experts, 2 * num_blocks, hidden // _FP8_BLOCK)
    gate_scale, up_scale = w13_scale.split(num_blocks, dim=1)
    shared_scale = torch.maximum(gate_scale, up_scale)
    out = torch.empty_like(w13)
    # One expert at a time bounds the float32 temporaries.
    for expert in range(num_experts):
        scale = torch.stack((gate_scale[expert], up_scale[expert]))
        ratio = (scale / shared_scale[expert]).repeat_interleave(_FP8_BLOCK, 1)
        ratio = ratio.repeat_interleave(_FP8_BLOCK, 2)
        halves = w13[expert].view(2, intermediate, hidden).float() * ratio
        out[expert] = (
            halves.to(w13.dtype)
            .view(2, intermediate // _SM90_GATE_UP_INTERLEAVE, -1, hidden)
            .transpose(0, 1)
            .reshape(two_i, hidden)
        )
    return out, shared_scale.repeat_interleave(2, dim=1).contiguous()


class _FlashInferMoeEpApi:
    def __init__(self) -> None:
        try:
            from flashinfer.moe_ep import (
                BootstrapConfig,
                DeepGemmMegaMoeConfig,
                FleetParams,
                MegaConfig,
                MoEEpMegaLayer,
                MoEEpTensors,
                MoEWeightPack,
                Nvfp4CutedslMegaMoeConfig,
                PrequantizedMoEWeights,
                Sm90_Fp8_Mxfp4_Bf16_PullCutedsl_MegaMoeConfig,
                Sm90PullFp8MegaMoeConfig,
                Sm107_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig,
                Sm107_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig,
            )
        except ImportError as err:
            raise RuntimeError(
                "FlashInfer MoE-EP requires the public API shipped with "
                "FlashInfer 0.7.3 or newer"
            ) from err

        self.BootstrapConfig = BootstrapConfig
        self.DeepGemmMegaMoeConfig = DeepGemmMegaMoeConfig
        self.FleetParams = FleetParams
        self.MegaConfig = MegaConfig
        self.MoEEpMegaLayer = MoEEpMegaLayer
        self.MoEEpTensors = MoEEpTensors
        self.MoEWeightPack = MoEWeightPack
        self.Nvfp4CutedslMegaMoeConfig = Nvfp4CutedslMegaMoeConfig
        self.PrequantizedMoEWeights = PrequantizedMoEWeights
        self.Sm90PullFp8MegaMoeConfig = Sm90PullFp8MegaMoeConfig
        self.Sm90Mxfp4MegaMoeConfig = Sm90_Fp8_Mxfp4_Bf16_PullCutedsl_MegaMoeConfig
        self.Sm107Nvfp4MegaMoeConfig = Sm107_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig
        self.Sm107Mxfp4MegaMoeConfig = Sm107_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig
        # Present from FlashInfer 0.7.6 (MXFP4) and 0.7.7 (NVFP4); only the
        # SM120 opt-in needs them.
        moe_ep = importlib.import_module("flashinfer.moe_ep")
        self.Sm120Mxfp4MegaMoeConfig = getattr(
            moe_ep, "Sm120_Mxfp4_Mxfp8_Bf16_Cutedsl_MegaMoeConfig", None
        )
        self.Sm120Nvfp4MegaMoeConfig = getattr(
            moe_ep, "Sm120_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig", None
        )
        self.Sm120Mxfp4CakeMegaMoeConfig = getattr(
            moe_ep, "Sm120_Mxfp4_Mxfp8_Bf16_Cake_MegaMoeConfig", None
        )
        self.MoEEpLayer = getattr(moe_ep, "MoEEpLayer", None)
        self.NosyncOptions = getattr(moe_ep, "NosyncOptions", None)


def _load_flashinfer_moe_ep_api() -> _FlashInferMoeEpApi:
    return _FlashInferMoeEpApi()


def _expose_deep_gemm_to_flashinfer() -> None:
    deep_gemm = _import_deep_gemm()
    if deep_gemm is None:
        raise RuntimeError(
            "FlashInfer MoE-EP DeepGEMM requires a usable DeepGEMM installation"
        )
    sys.modules.setdefault("deep_gemm", deep_gemm)


class FlashInferMoeEp:
    def __init__(
        self,
        moe: FusedMoEConfig,
        weights: FlashInferMoeEpWeights,
        epilogue: FlashInferMoeEpEpilogue | None = None,
        *,
        apply_topk_in_fc1: bool,
        weight_format: FlashInferMoeEpWeightFormat,
    ) -> None:
        spec = flashinfer_moe_ep_backend_spec(moe.moe_backend)
        if spec.kernel == "deep_gemm":
            _expose_deep_gemm_to_flashinfer()
        api = _load_flashinfer_moe_ep_api()
        if epilogue is None:
            epilogue = FlashInferMoeEpEpilogue()
        ep_group = get_ep_group()
        sm120 = is_sm120_moe_ep_device() and spec.kernel == "cutedsl"
        sm120_kernel = sm120_moe_ep_kernel() if sm120 else "cutedsl"
        sm120_cake_family = (
            sm120 and weight_format == "mxfp4" and sm120_kernel in ("cake", "nosync")
        )
        nosync_options = None
        # The CuTeDSL megakernels broadcast the NVSHMEM unique id over this group
        # once at start-up, which needs no NCCL communicator for the EP group.
        # The SM120 cake/nosync megakernels create their transport session from
        # the group's NCCL communicator. DeepGEMM gets the device group.
        process_group = (
            ep_group.cpu_group
            if spec.kernel == "cutedsl" and not sm120_cake_family
            else ep_group.device_group
        )
        bootstrap = api.BootstrapConfig(
            world_size=ep_group.world_size,
            rank=ep_group.rank_in_group,
            process_group=process_group,
            device=torch.accelerator.current_device_index(),
        )
        fleet_params = api.FleetParams(
            num_experts=moe.num_experts,
            max_tokens_per_rank=moe.max_num_tokens,
            token_hidden_size=moe.hidden_dim,
        )
        capability = _current_capability()
        sm107 = capability == _SM107_CAPABILITY
        sm90_format: Sm90WeightFormat | None = (
            "fp8_block"
            if weight_format == "fp8_block"
            else (
                "mxfp4"
                if capability == _SM90_CAPABILITY and weight_format == "mxfp4"
                else None
            )
        )
        sm107_mxfp4 = sm107 and weight_format == "mxfp4"
        sm120_mxfp4 = sm120 and weight_format == "mxfp4"
        sm120_nvfp4 = sm120 and weight_format == "nvfp4"
        if sm107 and moe.routing_method is RoutingMethodType.DeepseekV4:
            # The DeepSeek-V4 router can return non-finite scores on valid routes,
            # which FlashInfer 0.7.3's SM107 route check turns into a device assert.
            os.environ.setdefault(_SM107_ROUTE_CHECK_ENV, "0")
        if sm90_format == "fp8_block":
            megakernel = api.Sm90PullFp8MegaMoeConfig(
                intermediate_size=moe.intermediate_size,
                top_k=moe.experts_per_token,
                fp8_scale_mode="blockwise",
                gate_up_clamp=moe.swiglu_limit,
            )
        elif sm90_format == "mxfp4":
            megakernel = api.Sm90Mxfp4MegaMoeConfig(
                intermediate_size=moe.intermediate_size,
                top_k=moe.experts_per_token,
                gate_up_clamp=moe.swiglu_limit,
            )
        elif sm120_mxfp4 and sm120_cake_family:
            if api.Sm120Mxfp4CakeMegaMoeConfig is None:
                raise RuntimeError(
                    "VLLM_FLASHINFER_DSV41_SM120_MOE_EP_KERNEL=cake/nosync needs "
                    "FlashInfer's SM120 cake megakernel (FlashInfer 0.7.8 or newer)"
                )
            megakernel = api.Sm120Mxfp4CakeMegaMoeConfig(
                intermediate_size=moe.intermediate_size,
                top_k=moe.experts_per_token,
                swiglu_limit=_cake_swiglu_limit(moe),
                fast_math=True,
                knobs=None,
                transport_table=_cake_transport_table(),
            )
            if sm120_kernel == "nosync":
                if api.NosyncOptions is None:
                    raise RuntimeError(
                        "VLLM_FLASHINFER_DSV41_SM120_MOE_EP_KERNEL=nosync needs "
                        "FlashInfer's NosyncOptions (FlashInfer 0.7.8 or newer)"
                    )
                nosync_options = api.NosyncOptions(
                    max_tokens_per_rank=(
                        envs.VLLM_FLASHINFER_DSV41_SM120_MOE_EP_NOSYNC_MAX_TOKENS
                    ),
                    max_tokens_per_expert=(
                        envs.VLLM_FLASHINFER_DSV41_SM120_MOE_EP_NOSYNC_MAX_TOKENS_PER_EXPERT  # noqa: E501
                    ),
                    activation=(
                        envs.VLLM_FLASHINFER_DSV41_SM120_MOE_EP_NOSYNC_ACTIVATION
                    ),
                )
        elif sm120_mxfp4:
            if api.Sm120Mxfp4MegaMoeConfig is None:
                raise RuntimeError(
                    "VLLM_FLASHINFER_MOE_EP_SM120 needs FlashInfer's SM120 "
                    "MXFP4 megakernel (FlashInfer 0.7.6 or newer)"
                )
            # MXFP4 weights, MXFP8 activations quantized in the kernel. It has
            # no routing-weight placement knob: the top-k weights are applied
            # at the combine, which FC2's linearity makes equivalent to
            # applying them before FC2 up to rounding.
            megakernel = api.Sm120Mxfp4MegaMoeConfig(
                intermediate_size=moe.intermediate_size,
                top_k=moe.experts_per_token,
                gate_up_clamp=moe.swiglu_limit,
                fast_math=True,
                knobs=None,
            )
        elif sm120_nvfp4:
            if api.Sm120Nvfp4MegaMoeConfig is None:
                raise RuntimeError(
                    "VLLM_FLASHINFER_MOE_EP_SM120 with NVFP4 experts needs "
                    "FlashInfer's SM120 NVFP4 megakernel (FlashInfer 0.7.7 or newer)"
                )
            # NVFP4 activations quantized in the kernel with the static input
            # scale, like SM107 (`static_nvfp4_epilogue`). As on the MXFP4
            # kernel, the top-k weights are applied at the combine.
            megakernel = api.Sm120Nvfp4MegaMoeConfig(
                intermediate_size=moe.intermediate_size,
                top_k=moe.experts_per_token,
                gate_up_clamp=moe.swiglu_limit,
                fast_math=True,
                input_norm_const=epilogue.input_norm_const,
                knobs=None,
            )
        elif spec.kernel == "cutedsl":
            scale_kwargs: dict[str, Any] = {}
            if sm107_mxfp4:
                # MXFP4 weights with MXFP8 activations, which have no global scales.
                config_cls = api.Sm107Mxfp4MegaMoeConfig
            else:
                config_cls = (
                    api.Sm107Nvfp4MegaMoeConfig
                    if sm107
                    else api.Nvfp4CutedslMegaMoeConfig
                )
                scale_kwargs = {
                    "input_norm_const": epilogue.input_norm_const,
                    "fc1_alpha": None,
                    "fc2_alpha": None,
                    "fc1_norm_const": None,
                }
            # In-kernel fc2 reduce keeps its default (off).
            megakernel = config_cls(
                intermediate_size=moe.intermediate_size,
                top_k=moe.experts_per_token,
                gate_up_clamp=moe.swiglu_limit,
                fast_math=True,
                apply_routing_weights_before_fc2=apply_topk_in_fc1,
                combine_dtype="bf16",
                knobs=None,
                **scale_kwargs,
            )
        else:
            megakernel = api.DeepGemmMegaMoeConfig(
                intermediate_size=moe.intermediate_size,
                top_k=moe.experts_per_token,
                activation_clamp=moe.swiglu_limit,
                fast_math=True,
            )
        if sm90_format == "fp8_block":
            # The oracle already put w13 in the kernel's row order
            # (sm90_fp8_block_moe_ep_weights); the kernel reads (E, K, N) views
            # with K contiguous.
            assert weights.w13_scale is not None and weights.w2_scale is not None
            weight_pack = None
            backend = api.MegaConfig(
                megakernel=megakernel,
                quantize_input=True,
                preprocess_weights=False,
                transformed_weights=(
                    (weights.w13.transpose(1, 2), weights.w13_scale, None, None),
                    (weights.w2.transpose(1, 2), weights.w2_scale, None, None),
                ),
            )
        else:
            w13_scale, w2_scale = weights.w13_scale, weights.w2_scale
            if sm107_mxfp4:
                # FlashInfer takes the MXFP4 block scales typed as E8M0.
                assert w13_scale is not None and w2_scale is not None
                w13_scale = w13_scale.view(torch.float8_e8m0fnu)
                w2_scale = w2_scale.view(torch.float8_e8m0fnu)
            # Packed SM90 MXFP4 goes in as loaded: FlashInfer folds its E8M0
            # scales into the kernel layout instead of requantizing.
            weight_pack_cls = (
                api.PrequantizedMoEWeights
                if sm90_format == "mxfp4" or sm120_mxfp4
                else api.MoEWeightPack
            )
            weight_pack = weight_pack_cls(
                w13=weights.w13,
                w2=weights.w2,
                w13_scale=w13_scale,
                w2_scale=w2_scale,
            )
            backend = api.MegaConfig(
                megakernel=megakernel,
                quantize_input=True,
                preprocess_weights=True,
            )

        self._moe_ep_tensors_cls = api.MoEEpTensors
        if sm120_cake_family and sm120_kernel == "nosync":
            if api.MoEEpLayer is None:
                raise RuntimeError(
                    "VLLM_FLASHINFER_DSV41_SM120_MOE_EP_KERNEL=nosync needs "
                    "FlashInfer's MoEEpLayer factory (FlashInfer 0.7.8 or newer)"
                )
            self._mega_layer: Any | None = api.MoEEpLayer(
                bootstrap,
                fleet_params,
                weight_pack,
                backend=backend,
                nosync=nosync_options,
            )
        else:
            self._mega_layer = api.MoEEpMegaLayer(
                bootstrap,
                fleet_params,
                weight_pack,
                backend,
            )
        assert self._mega_layer is not None
        # Created collectively, in the same order on every EP rank.
        self._workspaces: list[tuple[int, Any]] = []
        if sm90_format is not None:
            self._workspaces = [
                (capacity, self._mega_layer.create_workspace(capacity))
                for capacity in _SM90_WORKSPACE_CAPACITIES
                if capacity < moe.max_num_tokens
            ]
        elif sm120:
            self._workspaces = [
                (capacity, self._mega_layer.create_workspace(capacity))
                for capacity in _sm120_workspace_capacities()
                if capacity < moe.max_num_tokens
            ]
        self._sm120 = sm120
        self._sm120_cake_family = sm120_cake_family
        self._device = weights.w13.device
        self._hidden_size = moe.hidden_dim
        self._max_num_tokens = moe.max_num_tokens
        self._num_experts = moe.num_experts
        self._top_k = moe.experts_per_token
        self._epilogue: FlashInferMoeEpEpilogue | None = epilogue
        # SM107 uses FlashInfer's owned output, which reduces only the live rows.
        self._return_workspace_view = (
            moe.routing_method is RoutingMethodType.DeepseekV4 and not sm107
        )
        self._sm90_format = sm90_format
        logger.info_once("FlashInfer MoE-EP megakernel: %s", type(megakernel).__name__)

    @property
    def can_overlap_shared_experts(self) -> bool:
        return False

    @property
    def output_is_reduced(self) -> bool:
        return True

    @property
    def topk_indices_dtype(self) -> torch.dtype:
        # The SM90 MXFP4 and SM120 kernels take int64 expert ids.
        if self._sm90_format == "mxfp4" or self._sm120:
            return torch.int64
        return torch.int32

    @property
    def is_monolithic(self) -> bool:
        return False

    def _tensors(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> Any:
        epilogue = cast(FlashInferMoeEpEpilogue, self._epilogue)
        return self._moe_ep_tensors_cls(
            hidden_states=hidden_states,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            fc1_alpha=epilogue.fc1_alpha,
            fc2_alpha=epilogue.fc2_alpha,
            fc1_norm_const=epilogue.fc1_norm_const,
        )

    def __call__(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self._mega_layer is None:
            raise RuntimeError("FlashInfer MoE-EP layer was destroyed")
        if hidden_states.shape[0] > self._max_num_tokens:
            raise ValueError(
                f"FlashInfer MoE-EP got {hidden_states.shape[0]} tokens, but "
                f"the workspace supports at most {self._max_num_tokens}"
            )
        tensors = self._tensors(
            hidden_states, topk_ids.to(self.topk_indices_dtype), topk_weights
        )
        workspace = self._workspace(hidden_states.shape[0])
        if self._sm120_cake_family:
            # A rank-uniform bound lets the cake kernel skip its host-side
            # routing all-gather and the nosync layer skip its token-count
            # all-reduce, and is required for CUDA graph capture.
            self._mega_layer.stage_inputs(
                tensors,
                workspace=workspace,
                compile_tokens_per_rank=self._token_bound(hidden_states.shape[0]),
            )
            return self._mega_layer.compute_staged(output=output)
        return self._mega_layer.forward(
            tensors,
            workspace=workspace,
            return_workspace_view=self._return_workspace_view
            and getattr(self._mega_layer, "supports_output_view", False),
        )

    def _token_bound(self, local_tokens: int) -> int:
        """Rank-uniform token bound for the SM120 megakernel."""
        if is_forward_context_available():
            dp_metadata = get_forward_context().dp_metadata
            if dp_metadata is not None:
                return int(dp_metadata.num_tokens_across_dp_cpu.max())
        return int(local_tokens)

    def _workspace(self, local_tokens: int) -> Any | None:
        """The smallest workspace that fits the batch on every EP rank.

        All ranks must use the same buffer, so without the DP-wide token
        counts this falls back to the default workspace. On SM120 without DP
        the EP group is the TP group, whose sequence-parallel shards are
        equal, so the local count is the same on every rank.
        """
        if not self._workspaces or not is_forward_context_available():
            return None
        dp_metadata = get_forward_context().dp_metadata
        if dp_metadata is None:
            if not self._sm120:
                return None
            num_tokens = int(local_tokens)
        else:
            num_tokens = int(dp_metadata.num_tokens_across_dp_cpu.max())
        for capacity, workspace in self._workspaces:
            if num_tokens <= capacity:
                return workspace
        return None

    @torch.inference_mode()
    def warmup(self) -> None:
        if self._mega_layer is None:
            return
        hidden_states = torch.zeros(
            1,
            self._hidden_size,
            dtype=torch.bfloat16,
            device=self._device,
        )
        topk_ids = (
            torch.arange(
                self._top_k, dtype=self.topk_indices_dtype, device=self._device
            )
            .mul_(self._num_experts // self._top_k)
            .view(1, self._top_k)
        )
        topk_weights = torch.full(
            (1, self._top_k),
            1.0 / self._top_k,
            dtype=torch.float32,
            device=self._device,
        )
        tensors = self._tensors(hidden_states, topk_ids, topk_weights)
        self._mega_layer.warmup(tensors)
        for _, workspace in self._workspaces:
            self._mega_layer.warmup(tensors, workspace=workspace)

    @property
    def supports_direct_output(self) -> bool:
        """Whether `__call__` can write into a caller-owned output buffer."""
        return self._sm120_cake_family

    @property
    def supports_weight_aliasing(self) -> bool:
        """Whether layer parameters can alias the kernel's weight buffers.

        The SM120 cake/nosync kernels keep a transformed weight layout that
        does not alias the layer parameters; EPLB is rejected there.
        """
        return not self._sm120_cake_family

    def kernel_weights(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Kernel-resident fc1 weight, fc1 scales, fc2 weight, fc2 scales.

        Contiguous per-expert views alias the memory read by the megakernel.
        FP4 data and scales use uint8. Block-FP8 weights keep FP8.
        """
        layer = self._mega_layer
        if layer is None:
            raise RuntimeError("FlashInfer MoE-EP layer was destroyed")
        if self._sm120_cake_family:
            raise RuntimeError(
                "the SM120 cake/nosync megakernel keeps transformed weights; "
                "layer weight aliasing is not supported"
            )
        get_weights = getattr(layer, "get_transformed_weights", None)
        # FlashInfer 0.7.3–0.7.5 predate the public accessor.
        weights = get_weights() if get_weights is not None else layer._transformed
        # The SM90 legs end in two scale slots: unused by blockwise FP8, while
        # MXFP4 keeps a per-expert scale there (hence no EPLB).
        (fc1_weight, fc1_sf, *_), (fc2_weight, fc2_sf, *_) = weights
        # Block-FP8 weights keep their dtype, so the layer holds the kernel's
        # FP8 runtime layout that preprocessed-weight loading rebuilds from.
        as_bytes = self._sm90_format != "fp8_block"
        return (
            _expert_major_bytes(fc1_weight, as_bytes),
            _expert_major_bytes(fc1_sf, as_bytes),
            _expert_major_bytes(fc2_weight, as_bytes),
            _expert_major_bytes(fc2_sf, as_bytes),
        )

    def expert_weight_views(self) -> tuple[torch.Tensor, ...]:
        """Kernel weight views and per-expert epilogue tensors."""
        epilogue = cast(FlashInferMoeEpEpilogue, self._epilogue)
        vectors = (epilogue.fc1_alpha, epilogue.fc2_alpha, epilogue.fc1_norm_const)
        return (*self.kernel_weights(), *(v for v in vectors if v is not None))

    def destroy(self) -> None:
        mega_layer = self._mega_layer
        if mega_layer is None:
            return
        mega_layer.destroy()
        self._mega_layer = None
        self._workspaces = []
        self._epilogue = None

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.destroy()


def _expert_major_bytes(tensor: torch.Tensor, as_bytes: bool = True) -> torch.Tensor:
    """Contiguous storage of a per-expert kernel tensor, 1-byte dtypes as uint8
    unless `as_bytes` is False.

    The CuTeDSL kernel keeps (E, K, N) transpose views over (E, N, K) storage.
    """
    if not tensor.is_contiguous():
        tensor = tensor.transpose(1, 2)
    if not tensor.is_contiguous():
        raise ValueError(f"expert tensor is not expert-major: {tensor.stride()}")
    if as_bytes and tensor.element_size() == 1:
        return tensor.view(torch.uint8)
    return tensor
