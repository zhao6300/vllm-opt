# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""b12x modular tensor-parallel fused MoE backend.

With `VLLM_FLASHINFER_DSV41_SM120_B12X_EP_MOE=1` the same experts class also
serves expert parallelism through b12x `moe.ep_moe` (W4A16 only), wherever
every EP rank sees the same BF16 tokens and global top-k: EP over DP with the
`allgather_reducescatter` backend (summed by its reduce-scatter) and EP over a
TP group without all2all kernels (summed by the MoE all-reduce). `moe.ep_moe`
computes this rank's weighted partial sum over its local experts (non-local
routes contribute zero).
Without the switch nothing here changes: EP configs are rejected as before.
"""

import importlib
from collections.abc import Iterable
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm import envs
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp4Static,
    kMxfp8Dynamic,
    kNvfp4Dynamic,
    kNvfp4Static,
)
from vllm.model_executor.utils import set_weight_attrs
from vllm.platforms import current_platform
from vllm.utils.b12x import (
    B12X_BLOCK_CODECS,
    B12X_PRQ_CODECS,
    B12xWarmupUnit,
    get_b12x_fused_moe,
    get_b12x_preparation,
    reuse_packed_weight_storage,
)

# Compact source formats that b12x prepares only for BF16 activations.
_B12X_A16_CODECS = (*B12X_BLOCK_CODECS, *B12X_PRQ_CODECS)

logger = init_logger(__name__)

_B12X_MOE_MODES: dict[
    tuple[torch.dtype | str | None, torch.dtype | str | None],
    tuple[str, str, str],
] = {
    **{(codec, None): ("w4a16", codec, "w31") for codec in _B12X_A16_CODECS},
    ("mxfp4", "mxfp8"): ("w4a8_mx", "fp4_e8m0_k32", "w31"),
    ("mxfp4", None): ("w4a16", "fp4_e8m0_k32", "w31"),
    ("nvfp4", "nvfp4"): ("nvfp4", "modelopt_nvfp4", "w13"),
    ("nvfp4", "mxfp8"): ("w4a8_nvfp4", "modelopt_nvfp4", "w13"),
    ("nvfp4", None): ("w4a16", "modelopt_nvfp4", "w13"),
}


# Replicated-input EP (`moe.ep_moe`): exact plans for 1..8 tokens (its direct
# decode routes), then power-of-two buckets up to the cap; larger calls run in
# cap-sized chunks.
_EP_EXACT_MAX_TOKENS = 8
_EP_MIN_BUCKET = 16


def b12x_ep_moe_requested(moe_parallel_config: FusedMoEParallelConfig) -> bool:
    """Whether the opt-in b12x EP MoE applies to this parallel config.

    Both EP layouts it takes hand every EP rank the same BF16 tokens and
    global top-k and sum the rank-local partials afterwards:

    - EP over DP (or SP) with `--all2all-backend allgather_reducescatter`:
      the naive DP/EP all-gather, then its reduce-scatter;
    - EP over a TP group without all2all kernels (DP 1): the no-DP/EP
      prepare/finalize on the replicated tokens, then the MoE runner's
      all-reduce (or the mHC boundary's fused all-reduce).
    """
    if not (
        bool(envs.VLLM_FLASHINFER_DSV41_SM120_B12X_EP_MOE)
        and moe_parallel_config.use_ep
        and moe_parallel_config.ep_size > 1
        and not moe_parallel_config.enable_eplb
    ):
        return False
    if moe_parallel_config.use_all2all_kernels:
        return moe_parallel_config.use_ag_rs_all2all_kernels
    return not moe_parallel_config.use_passthrough_all2all


def _ep_max_tokens() -> int:
    return max(1, envs.VLLM_FLASHINFER_DSV41_SM120_B12X_EP_MOE_MAX_TOKENS)


def _ep_buckets() -> tuple[int, ...]:
    cap = _ep_max_tokens()
    buckets = list(range(1, min(cap, _EP_EXACT_MAX_TOKENS) + 1))
    bucket = _EP_MIN_BUCKET
    while bucket < cap:
        buckets.append(bucket)
        bucket *= 2
    if cap > _EP_EXACT_MAX_TOKENS:
        buckets.append(cap)
    return tuple(buckets)


def _ep_bucket(tokens: int) -> int:
    for bucket in _ep_buckets():
        if tokens <= bucket:
            return bucket
    raise AssertionError("token chunk exceeds the b12x EP MoE cap")


# b12x 0.7.6 `moe.ep_moe` builds its W4A16 launcher from metadata that its
# `_prepared_metadata` re-derives, and gets two things wrong (it is a port the
# TP path does not exercise):
# - it passes `plan.w4a16_weight_layout`, a kernel layout name ("packed", ...),
#   as `w4a16_layout`, which takes a `PreparedWeightLayout` value
#   ("mma_packed", ...): "'packed' is not a valid PreparedWeightLayout";
# - `_compile_arguments` then reads `weight_layout`, `scale_format`,
#   `w13_layout` and `trellis_bits` off the returned weight plan, which has
#   none of the first two (so MXFP4 would compile with the NVFP4 default
#   "e4m3_k16" scales), the checkpoint's "w31" instead of the packed FC1
#   order, and `trellis_bits=None` (`int(None)` fails).
# `_fix_b12x_ep_moe_metadata` maps the layout name and hands
# `_compile_arguments` the values the TP path compiles with
# (`b12x/moe/fused_moe/_preparation.py`: weight layout, its scale format, and
# "packed" FC1 order unless the layout is "modelopt").
_EP_KERNEL_TO_PREPARED_LAYOUT = {
    "packed": "mma_packed",
    "modelopt": "source_native",
    "trellis_t256": "trellis_native",
    "iq2_xs": "iq2_xs_compact",
    "iq2_xxs": "iq2_xxs_compact",
    "q8_0": "q8_0_compact",
}


# id(fused launch) -> (launch, its route-pack programs); the launch is held so
# its id cannot be reused.
_EP_ROUTE_PACKS: dict[int, tuple[Any, Any]] = {}


def _register_ep_route_pack(state: Any, device: torch.device) -> None:
    """Compile the route packer a prepared packed ep_moe launch needs, with
    the geometry run_w4a16_moe packs with (launch block size, global experts,
    the plan's token capacity)."""
    launch = getattr(state, "launch", None)
    query = getattr(state, "query", None)
    if launch is None or query is None or launch.direct_topk_routes:
        return
    if id(launch) in _EP_ROUTE_PACKS:
        return
    from b12x.moe._shared.kernels.w4a16.route_pack import (
        compile_w4a16_route_pack_launches,
    )

    packs = compile_w4a16_route_pack_launches(
        tokens=int(query.num_tokens),
        topk=int(query.top_k),
        block_size=int(launch.moe_block_size),
        num_experts=int(query.num_experts),
        ordinal=int(device.index if device.index is not None else 0),
    )
    _EP_ROUTE_PACKS[id(launch)] = (launch, packs)


def _fix_b12x_ep_moe_metadata() -> None:
    """Install the metadata fix once; a b12x whose layout enum takes the
    kernel name and whose weight plan carries the compile fields is left
    untouched."""
    preparation = importlib.import_module("b12x.moe.ep_moe._preparation")
    original = preparation._prepared_metadata
    if getattr(original, "_vllm_metadata_fix", False):
        return
    from b12x.moe._shared.execution import PreparedWeightLayout

    try:
        PreparedWeightLayout("packed")
        map_layout = False
    except ValueError:
        map_layout = True

    def prepared_metadata(weight_payload):
        args = dict(weight_payload)
        layout = args.get("w4a16_layout")
        if map_layout and isinstance(layout, str):
            args["w4a16_layout"] = _EP_KERNEL_TO_PREPARED_LAYOUT.get(layout, layout)
        plan = original(args)
        if hasattr(plan, "scale_format") and hasattr(plan, "weight_layout"):
            return plan
        weight_layout = plan.w4a16_weight_layout or "packed"
        fields: dict[str, Any] = {
            "weight_layout": weight_layout,
            "scale_format": plan.w4a16_scale_format or "e4m3_k16",
            "w13_layout": plan.w13_layout if weight_layout == "modelopt" else "packed",
        }
        # Absent fields keep _compile_arguments' own defaults.
        for name in ("trellis_bits", "trellis_codebook"):
            value = getattr(plan, name, None)
            if value is not None:
                fields[name] = value
        return SimpleNamespace(**fields)

    prepared_metadata._vllm_metadata_fix = True  # type: ignore[attr-defined]
    preparation._prepared_metadata = prepared_metadata

    # ep_moe's runner never passes route-pack programs, which every packed
    # (more than 8 tokens) prepared W4A16 launch requires: "prepared W4A16
    # packed route execution is missing route-pack programs". Supply the ones
    # `_register_ep_route_pack` compiled for that launch; any other caller of
    # run_w4a16_moe (the TP path) is passed through unchanged.
    kernel = importlib.import_module("b12x.moe._shared.kernels.w4a16.kernel")
    run_w4a16_moe = kernel.run_w4a16_moe
    if not getattr(run_w4a16_moe, "_vllm_route_pack_fix", False):

        def run_with_route_pack(*args, **kwargs):
            if kwargs.get("route_pack_launches") is None:
                entry = _EP_ROUTE_PACKS.get(id(kwargs.get("fused_launch")))
                if entry is not None and entry[0] is kwargs.get("fused_launch"):
                    kwargs["route_pack_launches"] = entry[1]
            return run_w4a16_moe(*args, **kwargs)

        run_with_route_pack._vllm_route_pack_fix = True  # type: ignore[attr-defined]
        kernel.run_w4a16_moe = run_with_route_pack
    logger.info_once(
        "b12x EP MoE: fixing moe.ep_moe W4A16 launcher metadata (layout name, "
        "scale format, FC1 order) as the b12x TP path compiles it."
    )


@dataclass
class _B12xEpPlans:
    """One layer's prepared `moe.ep_moe` plans and its frozen expert map."""

    expert_map: Any
    # A global expert id this rank does not own: padded rows route to it, so
    # the kernel filters them out.
    pad_expert_id: int
    plans: dict[int, Any]
    scratch_nbytes: dict[int, int]


def _require_b12x_fused_moe() -> Any:
    fused_moe = get_b12x_fused_moe()
    assert fused_moe is not None
    return fused_moe


def _b12x_activation_name(activation: MoEActivation) -> str:
    if activation == MoEActivation.SILU:
        return "silu"
    if activation in (MoEActivation.RELU2, MoEActivation.RELU2_NO_MUL):
        return "relu2"
    return activation.value


def _b12x_scratch_nbytes(plan: Any) -> int:
    specs = plan.scratch_specs()
    if len(specs) != 1:
        raise RuntimeError(f"expected one b12x MoE scratch buffer, got {len(specs)}")
    spec = specs[0]
    if spec.dtype != torch.uint8:
        raise TypeError(f"expected b12x MoE scratch dtype uint8, got {spec.dtype}")
    return int(spec.shape[0])


def _b12x_moe_execution_plan(
    *,
    tokens: int,
    topk: int,
    prepared: Any,
    quant_mode: str,
    apply_router_weight_on_input: bool,
    swiglu_limit: float | None,
    swiglu_alpha: float | None,
    swiglu_beta: float | None,
) -> Any:
    fused_moe = _require_b12x_fused_moe()

    return fused_moe.plan_execution(
        num_tokens=max(int(tokens), 1),
        num_topk=int(topk),
        device=prepared.w1_fp4.device,
        weight_plan=prepared.plan,
        quant_mode=quant_mode,
        apply_router_weight_on_input=apply_router_weight_on_input,
        swiglu_limit=swiglu_limit,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
    )


def _run_b12x_moe_plan(
    *,
    plan: Any,
    scratch: torch.Tensor,
    hidden_states: torch.Tensor,
    prepared: Any,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    output: torch.Tensor,
    unit_scale_contract: bool,
    native: bool = False,
) -> None:
    fused_moe = _require_b12x_fused_moe()

    kwargs = (
        {}
        if native
        else {"experts": prepared, "unit_scale_contract": unit_scale_contract}
    )
    binding = fused_moe.bind(
        plan,
        scratch=(scratch,) if native else scratch,
        a=hidden_states,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        output=output,
        input_scales_static=True,
        **kwargs,
    )
    fused_moe.run(binding=binding)


def _is_current_stream_capturing() -> bool:
    is_capturing = getattr(torch.cuda, "is_current_stream_capturing", None)
    return bool(is_capturing is not None and is_capturing())


def _normalize_topk_ids(topk_ids: torch.Tensor) -> torch.Tensor:
    if topk_ids.dtype == torch.int32 and topk_ids.is_contiguous():
        return topk_ids
    if _is_current_stream_capturing():
        raise RuntimeError(
            "b12x MoE topk_ids normalization would allocate during CUDA capture"
        )
    return topk_ids.to(dtype=torch.int32).contiguous()


def _normalize_topk_weights(topk_weights: torch.Tensor) -> torch.Tensor:
    if topk_weights.dtype == torch.float32 and topk_weights.is_contiguous():
        return topk_weights
    if _is_current_stream_capturing():
        raise RuntimeError(
            "b12x MoE topk_weights normalization would allocate during CUDA capture"
        )
    return topk_weights.to(dtype=torch.float32).contiguous()


def _workspace_as_b12x_scratch(
    workspace: torch.Tensor | None,
    plan: Any,
) -> torch.Tensor:
    if workspace is None:
        raise RuntimeError("b12x MoE requires workspace2 scratch")
    if not workspace.is_contiguous():
        raise ValueError("b12x MoE workspace2 must be contiguous")
    scratch = workspace.view(-1).view(torch.uint8)
    required_nbytes = _b12x_scratch_nbytes(plan)
    if scratch.numel() < required_nbytes:
        raise ValueError(
            "b12x MoE workspace2 is too small: "
            f"have={scratch.numel()} bytes, need={required_nbytes} bytes"
        )
    return scratch


def _replace_parameter_with_empty(
    layer: torch.nn.Module,
    name: str,
) -> torch.Tensor | None:
    parameter = getattr(layer, name, None)
    if not isinstance(parameter, torch.Tensor):
        return None
    # The prepared experts may own this parameter object, so register a new
    # empty one instead of emptying it in place.
    empty = torch.nn.Parameter(
        torch.empty((0,), dtype=parameter.dtype, device=parameter.device),
        requires_grad=False,
    )
    weight_loader = getattr(parameter, "weight_loader", None)
    if weight_loader is not None:
        set_weight_attrs(empty, {"weight_loader": weight_loader})
    setattr(layer, name, empty)
    return empty


def _normalize_expert_scale(scale: torch.Tensor) -> torch.Tensor:
    if scale.ndim == 2:
        if scale.shape[1] not in (1, 2):
            raise ValueError(
                "expected an expert scale with one or two columns, got "
                f"{tuple(scale.shape)}"
            )
        scale = scale[:, 0]
    return scale.to(dtype=torch.float32).contiguous()


# Expansion targets of the compressed CSF scales, shared by all layers of one
# shape. b12x rewrites the routed experts' scales before each call, so sharing
# is safe while layers run one at a time on one stream. Like the other shared
# b12x scratch buffers, this assumes b12x MoE layers execute serially on one
# stream. Multi-stream MoE overlap would need separate buffers.
_CSF_SCALE_SCRATCH: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor]] = {}


def _csf_scale_scratch(
    w1_scale: torch.Tensor, w2_scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (w1_scale.device, w1_scale.dtype, w1_scale.shape, w2_scale.shape)
    if key not in _CSF_SCALE_SCRATCH:
        _CSF_SCALE_SCRATCH[key] = (
            torch.zeros_like(w1_scale),
            torch.zeros_like(w2_scale),
        )
    return _CSF_SCALE_SCRATCH[key]


def _csf_scale_planes(swizzled: torch.Tensor) -> Any:
    """Compress 128x4-swizzled expert block scales into b12x CSF planes."""
    from flashinfer.quantization import encode_csf_scales

    experts, rows, cols = swizzled.shape
    logical = (
        swizzled.view(experts, rows // 128, cols // 4, 32, 4, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .reshape(experts, rows, cols)
    )
    csf = encode_csf_scales(logical)
    bounds = csf.exc_offsets[:: rows // 16].tolist()
    exceptions = csf.exceptions.cpu()
    return _require_b12x_fused_moe().CsfScalePlanes(
        tuple(csf.fixed.cpu()),
        tuple(exceptions[a:b] for a, b in zip(bounds, bounds[1:])),
    )


def _canonicalize_fp4_zero_signs_(packed: torch.Tensor) -> None:
    """Clear sign bits from packed FP4 zero values in place."""
    packed = packed.view(torch.uint8)
    magnitude = packed & 0x77
    nonzero = (magnitude | (magnitude >> 1) | (magnitude >> 2)) & 0x11
    packed.bitwise_and_(0x77 | (nonzero << 3))


class B12xExperts(mk.FusedMoEExpertsModular):
    """FP4 MoE experts backed by the b12x SM12x planned API."""

    @staticmethod
    def prepare_mxfp4_weights(
        layer: torch.nn.Module,
        w13_weight: torch.Tensor,
        w2_weight: torch.Tensor,
        w13_weight_scale: torch.Tensor,
        w2_weight_scale: torch.Tensor,
        w13_bias: torch.Tensor | None,
        w2_bias: torch.Tensor | None,
        activation_key: QuantKey | None,
    ) -> mk.Mxfp4MoEWeights:
        return (
            w13_weight.data,
            w2_weight.data,
            w13_weight_scale.data,
            w2_weight_scale.data,
            w13_bias,
            w2_bias,
        )

    def __init__(
        self,
        moe_config: mk.FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
        csf_scales: bool = False,
    ):
        super().__init__(moe_config, quant_config)
        if quant_config.weight_quant_dtype not in (
            "mxfp4",
            "nvfp4",
            *_B12X_A16_CODECS,
        ):
            raise ValueError(
                f"unsupported b12x MoE weight format: {quant_config.weight_quant_dtype}"
            )
        scheme = (
            quant_config.weight_quant_dtype,
            quant_config.quant_dtype,
        )
        try:
            self._quant_mode, self._source_format, self._w13_layout = _B12X_MOE_MODES[
                scheme
            ]
        except KeyError as exc:
            raise ValueError(
                f"unsupported b12x MoE quantization scheme {scheme}"
            ) from exc
        # Keep block scales CSF-compressed; b12x expands them per call.
        self._csf_scales = csf_scales
        self._prepared_experts: Any | None = None
        self._native_experts: Any | None = None
        self._preparation_session: Any | None = None
        self._source_parameters_released = False
        self._unit_scales: dict[torch.device, torch.Tensor] = {}
        self._plans: dict[tuple[int, int, MoEActivation, bool], Any] = {}
        self._apply_router_weight_on_input = False
        # Opt-in replicated-input EP (VLLM_FLASHINFER_DSV41_SM120_B12X_EP_MOE).
        self._ep_moe = bool(
            envs.VLLM_FLASHINFER_DSV41_SM120_B12X_EP_MOE
        ) and b12x_ep_moe_requested(moe_config.moe_parallel_config)
        self._ep_plans: dict[tuple[int, int, MoEActivation, bool], Any] = {}
        if self._ep_moe and (self._quant_mode != "w4a16" or csf_scales):
            raise ValueError(
                "b12x EP MoE (VLLM_FLASHINFER_DSV41_SM120_B12X_EP_MOE) runs only "
                f"W4A16 experts, got {self._quant_mode}"
            )

    def _unit_scale(self, device: torch.device, num_experts: int) -> torch.Tensor:
        scale = self._unit_scales.get(device)
        if scale is None or scale.numel() != num_experts:
            scale = torch.ones(num_experts, dtype=torch.float32, device=device)
            self._unit_scales[device] = scale
        return scale

    def _weight_global_scale(
        self,
        device: torch.device,
        num_experts: int,
        scale: torch.Tensor | None,
        name: str,
    ) -> torch.Tensor:
        if self._source_format != "modelopt_nvfp4":
            return self._unit_scale(device, num_experts)
        if scale is None:
            raise ValueError(f"b12x NVFP4 MoE requires {name}")
        scale = _normalize_expert_scale(scale)
        if scale.numel() != num_experts:
            raise ValueError(
                f"b12x NVFP4 MoE expected {num_experts} {name} values, "
                f"got {scale.numel()}"
            )
        return scale.to(device=device)

    def _swiglu_params(
        self,
        activation: MoEActivation,
    ) -> tuple[float | None, float | None, float | None]:
        if activation in (
            MoEActivation.SITU,
            MoEActivation.RELU2,
            MoEActivation.RELU2_NO_MUL,
        ):
            return None, None, None

        limit = self.quant_config.gemm1_clamp_limit
        if limit is None:
            limit = self.moe_config.swiglu_limit
        if activation != MoEActivation.SWIGLUOAI_UNINTERLEAVE:
            return limit, None, None

        alpha = self.quant_config.gemm1_alpha
        if alpha is None:
            alpha = self.moe_config.swiglu_alpha
        beta = self.quant_config.gemm1_beta
        if beta is None:
            beta = self.moe_config.swiglu_beta
        return limit, alpha, beta

    def _prepare_experts(
        self,
        *,
        w1: torch.Tensor,
        w2: torch.Tensor,
        activation: MoEActivation,
        params_dtype: torch.dtype,
    ) -> Any:
        quant_mode = self._quant_mode
        if _is_current_stream_capturing():
            raise RuntimeError(
                "b12x MoE weights must be prepared before CUDA graph capture"
            )
        self._native_experts = None
        if self._source_format in _B12X_A16_CODECS:
            fused_moe = _require_b12x_fused_moe()
            if self._source_format in B12X_BLOCK_CODECS:
                source = fused_moe.PackedSource(
                    format=self._source_format, w13_layout=self._w13_layout
                )
                weights = fused_moe.BlockQuantWeights(
                    w13=w1, w2=w2, codec=self._source_format
                )
                block_size, _ = B12X_BLOCK_CODECS[self._source_format]
                intermediate_size = w2.shape[2] * block_size
            else:
                assert self.w1_scale is not None and self.w2_scale is not None
                group_size = w2.shape[1] // self.w1_scale.shape[2]
                source = fused_moe.PackedSource(
                    format="prq2",
                    prq2_group_size=group_size,
                    prq_codec=B12X_PRQ_CODECS[self._source_format],
                )
                weights = fused_moe.PRQ2Weights(
                    w13_seeds=w1,
                    w13_scales=self.w1_scale,
                    w2_seeds=w2,
                    w2_scales=self.w2_scale,
                    w13_weight_scale_2=_normalize_expert_scale(self.g1_alphas),
                    w2_weight_scale_2=_normalize_expert_scale(self.g2_alphas),
                )
                intermediate_size = self.w2_scale.shape[2] * group_size
            plan = fused_moe.plan_weights(
                source=source,
                activation=fused_moe.ActivationSpec(
                    mode="a16",
                    nonlinearity=_b12x_activation_name(activation),
                    io_dtype=params_dtype,
                ),
                geometry=fused_moe.MoEGeometry(
                    num_experts=w1.shape[0],
                    hidden_size=w2.shape[1],
                    intermediate_size=intermediate_size,
                ),
            )
            return fused_moe.prepare_weights(plan=plan, weights=weights)._impl
        if self.w1_scale is None or self.w2_scale is None:
            raise ValueError("b12x MoE requires w1 and w2 block scales")

        _canonicalize_fp4_zero_signs_(w1)
        _canonicalize_fp4_zero_signs_(w2)

        fused_moe = _require_b12x_fused_moe()

        num_experts = int(w1.shape[0])
        hidden_size = int(w2.shape[1])
        intermediate_size = int(w2.shape[2]) * 2
        unit_scale = self._unit_scale(w1.device, num_experts)
        w1_global_scale = self._weight_global_scale(
            w1.device, num_experts, self.g1_alphas, "w1 global scales"
        )
        w2_global_scale = self._weight_global_scale(
            w2.device, num_experts, self.g2_alphas, "w2 global scales"
        )

        if quant_mode in ("nvfp4", "w4a8_nvfp4"):
            if self.a1_gscale is None or self.a2_gscale is None:
                raise ValueError("b12x NVFP4 MoE requires activation global scales")
            a1_gscale = _normalize_expert_scale(self.a1_gscale).to(w1.device)
            a2_gscale = _normalize_expert_scale(self.a2_gscale).to(w2.device)
        else:
            a1_gscale = unit_scale
            a2_gscale = unit_scale

        mxfp4_csf = self._csf_scales and quant_mode == "w4a8_mx"
        if self._csf_scales and not mxfp4_csf:
            csf_plan = fused_moe.plan_weights(
                source=fused_moe.PackedSource(
                    format=self._source_format, w13_layout=self._w13_layout
                ),
                activation=fused_moe.ActivationSpec(
                    mode="a4",
                    nonlinearity=_b12x_activation_name(activation),
                    io_dtype=params_dtype,
                ),
                geometry=fused_moe.MoEGeometry(
                    num_experts=num_experts,
                    hidden_size=hidden_size,
                    intermediate_size=intermediate_size,
                ),
            )
            w1_scratch, w2_scratch = _csf_scale_scratch(self.w1_scale, self.w2_scale)
            weights = fused_moe.Nvfp4CsfWeights(
                packed=fused_moe.PackedWeights(
                    w13=w1,
                    w2=w2,
                    w13_block_scales=w1_scratch,
                    w2_block_scales=w2_scratch,
                    w13_global_scales=w1_global_scale,
                    w2_global_scales=w2_global_scale,
                    input_scale=a1_gscale,
                    intermediate_scale=a2_gscale,
                ),
                w13_scales=_csf_scale_planes(self.w1_scale),
                w2_scales=_csf_scale_planes(self.w2_scale),
            )
            return fused_moe.prepare_weights(plan=csf_plan, weights=weights)._impl

        # W4A8 MXFP4 runs through the prepared API. FlashInfer repacks some
        # sizes to compact N64 weights, and only that API builds the launchers
        # of their micro plans.
        if quant_mode == "w4a8_mx":
            limit, alpha, beta = self._swiglu_params(activation)
            prepared_plan = fused_moe.plan_weights(
                source=fused_moe.PackedSource(
                    format=self._source_format, w13_layout=self._w13_layout
                ),
                activation=fused_moe.ActivationSpec(
                    mode="a8",
                    nonlinearity=_b12x_activation_name(activation),
                    io_dtype=params_dtype,
                    swiglu_limit=limit,
                    swiglu_alpha=alpha,
                    swiglu_beta=beta,
                ),
                geometry=fused_moe.MoEGeometry(
                    num_experts=num_experts,
                    hidden_size=hidden_size,
                    intermediate_size=intermediate_size,
                ),
            )
            native_weights: Any
            if mxfp4_csf:
                from vllm.model_executor.layers.quantization.utils.mxfp4_csf import (
                    encode_mxfp4_csf_scales,
                )

                w1_scratch, w2_scratch = _csf_scale_scratch(
                    self.w1_scale, self.w2_scale
                )
                native_weights = fused_moe.Mxfp4CsfWeights(
                    w13=w1,
                    w2=w2,
                    w13_scales=fused_moe.CsfScalePlanes(
                        *encode_mxfp4_csf_scales(self.w1_scale)
                    ),
                    w2_scales=fused_moe.CsfScalePlanes(
                        *encode_mxfp4_csf_scales(self.w2_scale)
                    ),
                    w13_scale_scratch=w1_scratch,
                    w2_scale_scratch=w2_scratch,
                )
            else:
                native_weights = fused_moe.PackedWeights(
                    w13=w1,
                    w2=w2,
                    w13_block_scales=self.w1_scale,
                    w2_block_scales=self.w2_scale,
                    w13_global_scales=w1_global_scale,
                    w2_global_scales=w2_global_scale,
                )
            owner = fused_moe.prepare_weights(
                plan=prepared_plan, weights=native_weights
            )
            self._native_experts = owner
            return owner._impl

        weight_plan = fused_moe.plan_weights(
            quant_modes=quant_mode,
            source_format=self._source_format,
            activation=_b12x_activation_name(activation),
            params_dtype=params_dtype,
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            w13_layout=self._w13_layout,
        )
        return fused_moe.prepare_weights(
            plan=weight_plan,
            w1_fp4=w1,
            w1_blockscale=self.w1_scale,
            w1_global_scale=w1_global_scale,
            a1_gscale=a1_gscale,
            w2_fp4=w2,
            w2_blockscale=self.w2_scale,
            w2_global_scale=w2_global_scale,
            a2_gscale=a2_gscale,
            params_dtype=params_dtype,
        )

    def _refresh_quant_config(self, layer: torch.nn.Module) -> None:
        if self._source_format in B12X_BLOCK_CODECS:
            return
        self.quant_config._w1.scale = layer.w13_weight_scale
        self.quant_config._w2.scale = layer.w2_weight_scale
        if self._source_format != "modelopt_nvfp4":
            return

        self.quant_config._w1.alpha_or_gscale = layer.w13_weight_scale_2
        self.quant_config._w2.alpha_or_gscale = layer.w2_weight_scale_2
        if self._quant_mode in ("nvfp4", "w4a8_nvfp4"):
            self.quant_config._a1.alpha_or_gscale = 1.0 / layer.w13_input_scale
            self.quant_config._a2.alpha_or_gscale = 1.0 / layer.w2_input_scale

    def _release_source_parameters(
        self, layer: torch.nn.Module, weights: bool = True
    ) -> None:
        if self._source_parameters_released:
            return
        w1_scale = _replace_parameter_with_empty(layer, "w13_weight_scale")
        w2_scale = _replace_parameter_with_empty(layer, "w2_weight_scale")
        if w1_scale is not None:
            self.quant_config._w1.scale = w1_scale
        if w2_scale is not None:
            self.quant_config._w2.scale = w2_scale
        if weights:
            _replace_parameter_with_empty(layer, "w13_weight")
            _replace_parameter_with_empty(layer, "w2_weight")
        self._source_parameters_released = True

    def _reuse_prepared_storage(self, layer: torch.nn.Module, prepared: Any) -> Any:
        previous = getattr(layer, "_b12x_prepared_experts", None)
        prepared = reuse_packed_weight_storage(previous, prepared)
        if prepared is not previous:
            if self._preparation_session is not None:
                self._preparation_session.close()
                self._preparation_session = None
            self._plans.clear()
        if self._native_experts is not None:
            # Plans must execute against the reused storage.
            self._native_experts = replace(self._native_experts, _impl=prepared)
        self._prepared_experts = prepared
        layer._b12x_prepared_experts = prepared
        return prepared

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        self._apply_router_weight_on_input = layer.apply_router_weight_on_input
        if self._apply_router_weight_on_input and self._quant_mode != "w4a16":
            raise ValueError(
                "b12x MoE supports apply_router_weight_on_input only with W4A16"
            )
        if self._csf_scales and hasattr(layer, "_b12x_prepared_experts"):
            # Captured graphs read the compressed storage of the first load.
            raise NotImplementedError(
                "b12x MoE with compressed CSF scales does not support weight reloading"
            )
        self._source_parameters_released = False
        self._refresh_quant_config(layer)
        prepared = self._prepare_experts(
            w1=layer.w13_weight,
            w2=layer.w2_weight,
            activation=layer.activation,
            params_dtype=self.moe_config.in_dtype,
        )
        prepared = self._reuse_prepared_storage(layer, prepared)
        if self._native_experts is not None:
            # Plan every layer before warmup, which compiles only one layer per
            # shape, so that CUDA graph capture finds all plans.
            self._plan(
                tokens=1,
                topk=self.moe_config.experts_per_token,
                activation=layer.activation,
                apply_router_weight_on_input=self._apply_router_weight_on_input,
            )
        discards_weights = prepared.plan.discards_source_parameters
        if discards_weights or self._csf_scales:
            self._release_source_parameters(layer, weights=discards_weights)
        layer.b12x_warmup_provider = self

    @staticmethod
    def is_supported_config(
        cls: type[mk.FusedMoEExperts],
        moe_config: mk.FusedMoEConfig,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
        activation_format: mk.FusedMoEActivationFormat,
    ) -> tuple[bool, str | None]:
        if moe_config.in_dtype not in (torch.float16, torch.bfloat16):
            return (
                False,
                f"kernel does not support {moe_config.in_dtype} input/output dtype",
            )
        if moe_config.activation == MoEActivation.SITU and (
            moe_config.activation_situ_beta != 4.0
            or moe_config.activation_situ_linear_beta != 25.0
        ):
            return False, "kernel supports only SiTU beta=4 and linear_beta=25"
        if (
            cls.executed_activation_key(weight_key, activation_key) is not None
            and moe_config.activation == MoEActivation.SWIGLUOAI_UNINTERLEAVE
        ):
            return (
                False,
                "kernel does not support swigluoai_uninterleave with W4A8",
            )
        unpadded_intermediate_size = (
            moe_config.intermediate_size_per_partition_unpadded
            or moe_config.intermediate_size_per_partition
        )
        if weight_key == kMxfp4Static and unpadded_intermediate_size % 32 != 0:
            return (
                False,
                "MXFP4 requires the per-rank intermediate size to be divisible by 32",
            )
        if weight_key == kMxfp4Static and activation_key == kMxfp8Dynamic:
            if moe_config.activation not in (
                MoEActivation.SILU,
                MoEActivation.SITU,
            ):
                return False, "MXFP4 W4A8 supports only SiLU and SiTU"
            if (
                moe_config.hidden_dim % 256 != 0
                or moe_config.intermediate_size_per_partition % 32 != 0
            ):
                return (
                    False,
                    (
                        "MXFP4 W4A8 requires hidden size divisible by 256 and "
                        "per-rank intermediate size divisible by 32"
                    ),
                )
            # This size is repacked to compact N64 weights (see _prepare_experts).
            if moe_config.intermediate_size_per_partition % 128 == 64 and (
                moe_config.in_dtype != torch.bfloat16
                or moe_config.activation != MoEActivation.SILU
            ):
                return (
                    False,
                    (
                        "compact N64 MXFP4 W4A8 (per-rank intermediate size 64 "
                        "modulo 128) supports only BF16 input and SiLU"
                    ),
                )
        return mk.FusedMoEExperts.is_supported_config(
            cls, moe_config, weight_key, activation_key, activation_format
        )

    @staticmethod
    def _supports_current_device() -> bool:
        if not (
            current_platform.is_cuda()
            and current_platform.is_device_capability_family(120)
        ):
            return False
        fused_moe = get_b12x_fused_moe()
        if fused_moe is None:
            return False
        return fused_moe.is_supported()

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return True

    @staticmethod
    def supports_csf_scales(moe_config: mk.FusedMoEConfig) -> bool:
        """Whether NVFP4 W4A4 experts can keep `csf` scales compressed."""
        # b12x expands CSF scales into 128-row tiles of the hidden dimension.
        return moe_config.is_act_and_mul and moe_config.hidden_dim % 128 == 0

    @staticmethod
    def supports_mxfp4_csf_scales(moe_config: mk.FusedMoEConfig) -> bool:
        """Whether MXFP4 W4A8 can use CSF without padded scale storage."""
        hidden = moe_config.hidden_dim
        intermediate = moe_config.intermediate_size_per_partition
        return (
            moe_config.is_act_and_mul
            and hidden % 256 == 0
            and (
                intermediate % 128 == 0
                or (
                    intermediate % 128 == 64
                    and moe_config.activation == MoEActivation.SILU
                    and moe_config.in_dtype == torch.bfloat16
                )
            )
            and 1 <= hidden // 32 <= 255
            and 1 <= intermediate // 32 <= 255
        )

    @staticmethod
    def executed_activation_key(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> QuantKey | None:
        if weight_key == kNvfp4Static and envs.VLLM_B12X_MOE_FP4_FORCE_A16:
            return None
        return activation_key

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return (weight_key, activation_key) in (
            (kMxfp4Static, kMxfp8Dynamic),
            (kMxfp4Static, None),
            (kNvfp4Static, kNvfp4Dynamic),
            (kNvfp4Static, kMxfp8Dynamic),
            (kNvfp4Static, None),
        )

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation in (
            MoEActivation.SILU,
            MoEActivation.SITU,
            MoEActivation.SWIGLUOAI_UNINTERLEAVE,
            MoEActivation.RELU2_NO_MUL,
        )

    @staticmethod
    def _supports_parallel_config(
        moe_parallel_config: FusedMoEParallelConfig,
    ) -> bool:
        return (
            not moe_parallel_config.use_ep
            and moe_parallel_config.ep_size == 1
            and not moe_parallel_config.use_all2all_kernels
            and not moe_parallel_config.enable_eplb
        ) or b12x_ep_moe_requested(moe_parallel_config)

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @property
    def expects_unquantized_inputs(self) -> bool:
        return True

    def supports_expert_map(self) -> bool:
        return False

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    def _prepared(self) -> Any:
        if self._prepared_experts is None:
            raise RuntimeError(
                "b12x MoE weights must be prepared by process_weights_after_loading"
            )
        return self._prepared_experts

    def moe_problem_size(
        self,
        a1: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> tuple[int, int, int, int, int]:
        if w1.numel() and w2.numel() and self._source_format not in _B12X_A16_CODECS:
            return super().moe_problem_size(a1, w1, w2, topk_ids)
        prepared = self._prepared()
        tokens = int(a1.shape[0] if a1.ndim == 2 else a1.shape[1])
        return (
            int(prepared.num_experts),
            tokens,
            int(prepared.intermediate_size)
            * (2 if self.moe_config.activation.is_gated else 1),
            int(a1.shape[-1]),
            int(topk_ids.shape[1]),
        )

    def _prepare_native_plans(
        self, capacities: Iterable[int], plan_key: tuple[Any, ...]
    ) -> None:
        """Plan and prepare one native plan per capacity, cached under plan_key."""
        fused_moe = _require_b12x_fused_moe()
        preparation = get_b12x_preparation()
        if preparation is None:
            raise RuntimeError("b12x MoE native execution requires b12x.preparation")
        experts = self._native_experts
        if experts is None:
            raise RuntimeError("b12x MoE native plans require native experts")
        topk, _, apply_router_weight_on_input = plan_key
        plans = {
            count: fused_moe.plan_execution(
                experts=experts,
                capacity=fused_moe.ExecutionCapacity(
                    max_tokens=count, top_k=topk, route_num_experts=0
                ),
                routing=fused_moe.RoutingSpec(
                    apply_router_weight_on_input=apply_router_weight_on_input
                ),
            )
            for count in capacities
        }
        if self._preparation_session is None:
            self._preparation_session = preparation.PreparationSession(
                device=experts.device,
                autotune=False,
                compile_workers=0,
            )
        result = self._preparation_session.prepare(
            tuple(
                plan.request(
                    name=f"mxfp4-m{count}-k{topk}",
                    prepare_call=lambda state: preparation.PreparedCall(
                        run=lambda: None
                    ),
                )
                for count, plan in plans.items()
            )
        )
        result.close()
        self._plans.update(((count, *plan_key), plan) for count, plan in plans.items())

    def _plan(
        self,
        *,
        tokens: int,
        topk: int,
        activation: MoEActivation,
        apply_router_weight_on_input: bool = False,
    ) -> Any:
        fused_moe = _require_b12x_fused_moe()

        capacity = max(int(tokens), 1)
        if self._native_experts is not None:
            maximum = self.moe_config.max_num_tokens
            # Counts above the maximum (e.g. naive DP all-gather dispatch) get
            # their own exact-capacity plan instead of a power-of-two bucket.
            if capacity <= maximum:
                capacity = min(1 << (capacity - 1).bit_length(), maximum)
        key = (capacity, int(topk), activation, bool(apply_router_weight_on_input))
        plan = self._plans.get(key)
        if plan is not None:
            return plan
        if _is_current_stream_capturing():
            raise RuntimeError("b12x MoE plans must be created before CUDA capture")

        if self._native_experts is not None:
            maximum = self.moe_config.max_num_tokens
            if capacity > maximum:
                capacities = [capacity]
            else:
                capacities = sorted(
                    {maximum, *(1 << i for i in range(maximum.bit_length()))}
                )
            self._prepare_native_plans(capacities, key[1:])
            return self._plans[key]

        limit, alpha, beta = self._swiglu_params(activation)
        prepared = self._prepared()
        plan = fused_moe.plan(
            fused_moe.Caps(
                max_tokens=key[0],
                num_topk=key[1],
                device=prepared.w1_fp4.device,
                weight_plan=prepared.plan,
                core_token_counts=(key[0],),
                route_num_experts=0,
                quant_mode=self._quant_mode,
                apply_router_weight_on_input=key[3],
                swiglu_limit=limit,
                swiglu_alpha=alpha,
                swiglu_beta=beta,
                frozen=True,
            )
        )
        self._plans[key] = plan
        return plan

    def _ep_state(
        self,
        expert_map: torch.Tensor,
        *,
        topk: int,
        activation: MoEActivation,
        apply_router_weight_on_input: bool,
    ) -> _B12xEpPlans:
        """The layer's `moe.ep_moe` plans; every bucket is prepared on first
        use, because b12x cannot prepare under CUDA graph capture."""
        key = (
            int(expert_map.data_ptr()),
            int(topk),
            activation,
            bool(apply_router_weight_on_input),
        )
        state = self._ep_plans.get(key)
        if state is not None:
            return state
        if _is_current_stream_capturing():
            raise RuntimeError(
                "b12x EP MoE plans must be prepared before CUDA graph capture"
            )
        ep_moe = importlib.import_module("b12x.moe.ep_moe")
        _fix_b12x_ep_moe_metadata()
        from b12x.preparation import FrozenMapping, require_prepared

        prepared = self._prepared()
        device = prepared.w1_fp4.device
        map_i32 = expert_map
        if map_i32.dtype != torch.int32 or not map_i32.is_contiguous():
            # Converted once, outside capture; the copy is this state's owner.
            map_i32 = expert_map.to(device=device, dtype=torch.int32).contiguous()
        global_num_experts = int(map_i32.numel())
        ep_map = ep_moe.prepare_expert_map(
            map_i32,
            local_num_experts=int(prepared.num_experts),
            global_num_experts=global_num_experts,
        )
        values = map_i32.tolist()
        pad_expert_id = next((i for i, v in enumerate(values) if v < 0), 0)
        limit, alpha, beta = self._swiglu_params(activation)
        plans: dict[int, Any] = {}
        scratch_nbytes: dict[int, int] = {}
        for bucket in _ep_buckets():
            plan = ep_moe.plan(
                ep_moe.Caps(
                    max_tokens=bucket,
                    num_topk=int(topk),
                    global_num_experts=global_num_experts,
                    device=device,
                    weight_plan=prepared.plan,
                    apply_router_weight_on_input=bool(apply_router_weight_on_input),
                    swiglu_limit=limit,
                    swiglu_alpha=alpha,
                    swiglu_beta=beta,
                ),
                expert_map=ep_map,
                invocation=FrozenMapping({"route_ids_dtype": "int32"}),
            )
            _register_ep_route_pack(require_prepared(plan, "moe.ep_moe"), device)
            plans[bucket] = plan
            scratch_nbytes[bucket] = max(
                1, sum(int(spec.nbytes) for spec in plan.scratch_specs())
            )
        state = _B12xEpPlans(
            expert_map=ep_map,
            pad_expert_id=pad_expert_id,
            plans=plans,
            scratch_nbytes=scratch_nbytes,
        )
        self._ep_plans[key] = state
        logger.info_once(
            "b12x EP MoE: prepared moe.ep_moe plans for token counts %s "
            "(%d local of %d experts).",
            # *_once loggers key on their arguments, which must be hashable.
            str(list(plans)),
            int(prepared.num_experts),
            global_num_experts,
        )
        return state

    def _apply_ep(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        expert_map: torch.Tensor | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        """This rank's weighted partial sum over its local experts, `[M, K]`."""
        if expert_map is None:
            raise ValueError("b12x EP MoE requires the layer's expert map")
        if hidden_states.dtype != torch.bfloat16 or hidden_states.dim() != 2:
            raise ValueError("b12x EP MoE requires 2D BF16 activations")
        ep_moe = importlib.import_module("b12x.moe.ep_moe")
        prepared = self._prepared()
        topk = int(topk_ids.shape[1])
        state = self._ep_state(
            expert_map,
            topk=topk,
            activation=activation,
            apply_router_weight_on_input=apply_router_weight_on_input,
        )
        tokens, hidden = map(int, hidden_states.shape)
        cap = _ep_buckets()[-1]
        for start in range(0, tokens, cap):
            rows = min(cap, tokens - start)
            bucket = _ep_bucket(rows)
            end = start + rows
            a = hidden_states[start:end]
            ids = topk_ids[start:end]
            weights = topk_weights[start:end]
            out = output[start:end]
            if bucket == rows:
                a_run = a.contiguous()
                ids_run = ids.to(torch.int32).contiguous()
                weights_run = weights.to(torch.float32).contiguous()
                out_run = out if out.is_contiguous() else torch.empty_like(a_run)
            else:
                # Padded rows: zero inputs routed to a non-local expert.
                a_run = hidden_states.new_zeros((bucket, hidden))
                a_run[:rows].copy_(a)
                ids_run = torch.full(
                    (bucket, topk),
                    state.pad_expert_id,
                    dtype=torch.int32,
                    device=hidden_states.device,
                )
                ids_run[:rows].copy_(ids)
                weights_run = torch.zeros(
                    (bucket, topk), dtype=torch.float32, device=hidden_states.device
                )
                weights_run[:rows].copy_(weights)
                out_run = torch.empty_like(a_run)
            scratch = torch.empty(
                (state.scratch_nbytes[bucket],),
                dtype=torch.uint8,
                device=hidden_states.device,
            )
            binding = ep_moe.bind(
                state.plans[bucket],
                scratch=scratch,
                a=a_run,
                experts=prepared,
                topk_weights=weights_run,
                topk_ids=ids_run,
                output=out_run,
            )
            ep_moe.run(binding=binding)
            if out_run is not out:
                out.copy_(out_run[:rows])

    def get_b12x_warmup_unit(
        self,
        layer: torch.nn.Module,
        token_counts: tuple[int, ...],
        output_dtype: torch.dtype,
    ) -> B12xWarmupUnit:
        assert output_dtype == self.moe_config.in_dtype
        if self._ep_moe:
            expert_map = getattr(layer, "expert_map", None)
            ep_activation = layer.activation
            ep_topk = int(self.moe_config.experts_per_token)
            ep_router = bool(layer.apply_router_weight_on_input)

            def compile_ep() -> None:
                if isinstance(expert_map, torch.Tensor):
                    self._ep_state(
                        expert_map,
                        topk=ep_topk,
                        activation=ep_activation,
                        apply_router_weight_on_input=ep_router,
                    )

            # Plans bind each layer's expert map, so every layer warms its own.
            return B12xWarmupUnit(
                name="EP MoE", key=(type(self), "ep", id(layer)), compile=compile_ep
            )
        prepared = self._prepared()
        activation = layer.activation
        limit, alpha, beta = self._swiglu_params(activation)
        if self._native_experts is not None:
            # Counts above the maximum get exact-capacity plans. Plan them for
            # every layer here, as the warmup compiles only one per unit key.
            for tokens in sorted({int(c) for c in token_counts}):
                if tokens > self.moe_config.max_num_tokens:
                    self._plan(
                        tokens=tokens,
                        topk=int(self.moe_config.experts_per_token),
                        activation=activation,
                        apply_router_weight_on_input=bool(
                            layer.apply_router_weight_on_input
                        ),
                    )

        def compile() -> None:
            self.warmup_launches(layer, token_counts=token_counts)

        return B12xWarmupUnit(
            name="MoE",
            key=(
                type(self),
                prepared.w1_fp4.device,
                output_dtype,
                self._quant_mode,
                self._source_format,
                self._w13_layout,
                self._csf_scales,
                self._native_experts is not None,
                int(prepared.num_experts),
                int(prepared.hidden_size),
                int(prepared.intermediate_size),
                int(self.moe_config.experts_per_token),
                _b12x_activation_name(activation),
                bool(layer.apply_router_weight_on_input),
                limit,
                alpha,
                beta,
            ),
            compile=compile,
        )

    @torch.inference_mode()
    def warmup_launches(
        self,
        layer: torch.nn.Module,
        *,
        token_counts: Iterable[int],
    ) -> int:
        """Compile one representative launch for every planned regime."""
        activation = layer.activation
        dtype = self.moe_config.in_dtype
        topk = int(self.moe_config.experts_per_token)
        apply_router_weight_on_input = bool(layer.apply_router_weight_on_input)
        limit, alpha, beta = self._swiglu_params(activation)
        prepared = self._prepared()
        device = prepared.w1_fp4.device
        launch_tokens: dict[tuple[Any, ...], int] = {}
        for tokens in sorted({int(count) for count in token_counts if int(count) > 0}):
            if self._native_experts is not None:
                self._plan(
                    tokens=tokens,
                    topk=topk,
                    activation=activation,
                    apply_router_weight_on_input=apply_router_weight_on_input,
                )
                launch_tokens[(tokens,)] = tokens
                continue
            execution_plan = _b12x_moe_execution_plan(
                tokens=tokens,
                topk=topk,
                prepared=prepared,
                quant_mode=self._quant_mode,
                apply_router_weight_on_input=apply_router_weight_on_input,
                swiglu_limit=limit,
                swiglu_alpha=alpha,
                swiglu_beta=beta,
            )
            signature = (execution_plan.implementation, execution_plan.execution)
            launch_tokens.setdefault(signature, tokens)

        for tokens in launch_tokens.values():
            hidden_states = torch.zeros(
                (tokens, int(prepared.hidden_size)),
                dtype=dtype,
                device=device,
            )
            output = torch.empty_like(hidden_states)
            topk_ids = (
                torch.arange(topk, device=device, dtype=torch.int32)
                .unsqueeze(0)
                .expand(tokens, -1)
                .contiguous()
            )
            topk_ids.remainder_(int(prepared.num_experts))
            topk_weights = torch.full(
                (tokens, topk),
                1.0 / topk,
                dtype=torch.float32,
                device=device,
            )
            plan = self._plan(
                tokens=tokens,
                topk=topk,
                activation=activation,
                apply_router_weight_on_input=apply_router_weight_on_input,
            )
            scratch = torch.empty(
                (_b12x_scratch_nbytes(plan),),
                dtype=torch.uint8,
                device=device,
            )
            _run_b12x_moe_plan(
                plan=plan,
                scratch=scratch,
                hidden_states=hidden_states,
                prepared=prepared,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                output=output,
                unit_scale_contract=self._quant_mode == "w4a16",
                native=self._native_experts is not None,
            )
        return len(launch_tokens)

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        del N, global_num_experts, local_num_experts, expert_tokens_meta
        if self._ep_moe:
            # moe.ep_moe allocates its own bucket-sized scratch per call.
            return (0,), (0,), (M, K)
        plan = self._plan(
            tokens=M,
            topk=topk,
            activation=activation,
            apply_router_weight_on_input=self._apply_router_weight_on_input,
        )
        itemsize = self.moe_config.in_dtype.itemsize
        scratch_elements = max(
            1, (_b12x_scratch_nbytes(plan) + itemsize - 1) // itemsize
        )
        return (0,), (scratch_elements,), (M, K)

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor | None,
        workspace2: torch.Tensor | None,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool | None,
    ) -> None:
        del w1, w2, global_num_experts
        del a1q_scale, a2_scale, workspace13, expert_tokens_meta
        if self._ep_moe:
            if bool(apply_router_weight_on_input) != self._apply_router_weight_on_input:
                raise ValueError(
                    "apply_router_weight_on_input does not match the prepared "
                    "b12x MoE plan"
                )
            self._apply_ep(
                output,
                hidden_states,
                topk_weights,
                topk_ids,
                activation,
                expert_map,
                bool(apply_router_weight_on_input),
            )
            return
        if expert_map is not None:
            raise ValueError("b12x TP MoE does not support expert maps")
        if bool(apply_router_weight_on_input) != self._apply_router_weight_on_input:
            raise ValueError(
                "apply_router_weight_on_input does not match the prepared b12x MoE plan"
            )
        prepared = self._prepared()
        topk_ids = _normalize_topk_ids(topk_ids)
        topk_weights = _normalize_topk_weights(topk_weights)
        plan = self._plan(
            tokens=int(hidden_states.shape[0]),
            topk=int(topk_ids.shape[1]),
            activation=activation,
            apply_router_weight_on_input=bool(apply_router_weight_on_input),
        )
        scratch = _workspace_as_b12x_scratch(workspace2, plan)

        _run_b12x_moe_plan(
            plan=plan,
            scratch=scratch,
            hidden_states=hidden_states,
            prepared=prepared,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            output=output,
            unit_scale_contract=self._quant_mode == "w4a16",
            native=self._native_experts is not None,
        )

    def moe_sum(self, input: torch.Tensor, output: torch.Tensor) -> None:
        raise NotImplementedError("LoRA is not supported for B12xExperts")
