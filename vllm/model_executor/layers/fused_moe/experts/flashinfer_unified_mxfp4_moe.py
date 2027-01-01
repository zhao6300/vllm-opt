# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM120 MXFP4 x MXFP8 experts on FlashInfer's unified MoE API.

Two local-expert backends from FlashInfer 0.7.8 are exposed:

* `flashinfer_sm12x_cutedsl`: `SM12xMxfp8Mxfp4Config`, the SM120 CuTe-DSL
  kernels ported from b12x. Inputs are BF16 and quantized to MXFP8 by the
  kernel; weights use the b12x-packed scale layout.
* `flashinfer_cutile`: `CuTileMxfp4Mxfp8Config`, the cuTile MXFP4 x MXFP8
  pipeline. Inputs are BF16 and quantized by the kernel; weights use the
  cuTile MXFP4 view.

Both runners reject expert-parallel shards, so these backends are only
selectable without EP. They are opt-in (`--moe-backend` or
`VLLM_FLASHINFER_DSV41_SM120_UNIFIED_MOE`) and leave the default selection
unchanged.
"""

from __future__ import annotations

from functools import cache
from typing import ClassVar

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
    swap_w13_to_w31,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp4Static,
    kMxfp8Dynamic,
)
from vllm.platforms import current_platform

logger = init_logger(__name__)


@cache
def _cutile_tileiras_supported() -> bool:
    """CuTile's FP4 weight unpack requires tileiras 13.3 or later."""
    try:
        import tempfile

        from cuda.tile._bytecode.version import BytecodeVersion
        from cuda.tile._compile import _get_max_supported_bytecode_version

        return (
            _get_max_supported_bytecode_version(tempfile.gettempdir())
            >= BytecodeVersion.V_13_3
        )
    except Exception:  # noqa: BLE001 - optional backend probe
        return False


class _FlashInferUnifiedMxfp4Experts(mk.FusedMoEExpertsModular):
    """Common adapter for the SM120 unified-API MXFP4 x MXFP8 runners."""

    _BACKEND_NAME: ClassVar[str]

    def __init__(
        self, moe_config: FusedMoEConfig, quant_config: FusedMoEQuantConfig
    ) -> None:
        super().__init__(moe_config=moe_config, quant_config=quant_config)
        self._moe_layer = None
        self._weight_pack = None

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
        # Keep the checkpoint layout; the backend view is built in
        # process_weights_after_loading.
        return (
            w13_weight.data,
            w2_weight.data,
            w13_weight_scale.data,
            w2_weight_scale.data,
            w13_bias,
            w2_bias,
        )

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @classmethod
    def _supports_current_device(cls) -> bool:
        if not (
            current_platform.is_cuda()
            and current_platform.is_device_capability_family(120)
        ):
            return False
        try:
            if cls._BACKEND_NAME == "sm12x_cutedsl":
                from flashinfer.cute_dsl import is_cute_dsl_available

                cuda_major = int((torch.version.cuda or "0").split(".")[0])
                return cuda_major >= 13 and is_cute_dsl_available()
            if cls._BACKEND_NAME == "cutile":
                from flashinfer.cutile import is_cuda_tile_available

                return is_cuda_tile_available() and _cutile_tileiras_supported()
        except Exception:  # noqa: BLE001 - optional backend probe
            return False
        return False

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return (weight_key, activation_key) == (kMxfp4Static, kMxfp8Dynamic)

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation == MoEActivation.SILU

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        # The unified runners reject local expert shards and EPLB weight
        # permutations.
        return not moe_parallel_config.use_ep and not moe_parallel_config.enable_eplb

    @property
    def expects_unquantized_inputs(self) -> bool:
        return True

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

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
        return (0,), (0,), (M, K)

    def _build_moe_config(self, hidden_size: int, intermediate_size: int):
        from flashinfer.fused_moe import (
            BackendOptions,
            ExecutionConfig,
            ExpertConfig,
            MoEConfig,
            MoEFinalizeConfig,
            QuantConfig,
            QuantFormat,
            RoutingConfig,
            SwiGLU,
        )

        backend = self._make_backend_config()
        limit = self.quant_config.gemm1_clamp_limit
        if limit is None:
            limit = self.moe_config.swiglu_limit
        activation = SwiGLU() if limit is None else SwiGLU(limit=float(limit))
        return MoEConfig(
            routing=RoutingConfig(
                num_experts=self.moe_config.num_experts,
                top_k=self.moe_config.experts_per_token,
            ),
            quant=QuantConfig(
                weight=QuantFormat.MXFP4,
                activation=QuantFormat.MXFP8,
                swizzled_scale_factors=False,
            ),
            experts=ExpertConfig(
                intermediate_size=intermediate_size,
                hidden_size=hidden_size,
            ),
            activation=activation,
            backend=BackendOptions(candidates=(backend,)),
            execution=ExecutionConfig(
                tune_max_num_tokens=max(1, int(self.moe_config.max_num_tokens))
            ),
            finalize=MoEFinalizeConfig(do_finalize=True, use_fused_finalize=True),
        )

    def _make_backend_config(self):
        raise NotImplementedError

    def _make_weight_view(
        self,
        w13: torch.Tensor,
        w2: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_scale: torch.Tensor,
        *,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
    ) -> dict[str, torch.Tensor]:
        raise NotImplementedError

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from flashinfer.fused_moe import MoELayer, MoEWeightPack

        if self.moe_config.num_local_experts != self.moe_config.num_experts:
            raise NotImplementedError(
                f"{type(self).__name__} does not support expert parallelism"
            )
        hidden_size = self.moe_config.hidden_dim
        intermediate_size = self.moe_config.intermediate_size_per_partition
        num_experts = self.moe_config.num_experts
        if hidden_size % 128 or intermediate_size % 128:
            raise ValueError(
                f"{type(self).__name__} requires hidden_size and intermediate_size "
                f"divisible by 128, got H={hidden_size}, I={intermediate_size}"
            )
        config = self._build_moe_config(hidden_size, intermediate_size)
        moe_layer = MoELayer(config, device=torch.device(self.moe_config.device))
        runner = moe_layer.runners[0]
        view = self._make_weight_view(
            layer.w13_weight,
            layer.w2_weight,
            layer.w13_weight_scale,
            layer.w2_weight_scale,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
        )
        weight_pack = MoEWeightPack()
        weight_pack.prepare_for(runner.backend_key, view)
        self._moe_layer = moe_layer
        self._weight_pack = weight_pack
        logger.info_once("FlashInfer unified MXFP4 x MXFP8 MoE: %s", runner.backend_key)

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
        from flashinfer.fused_moe import MoEActivationPack

        if self._moe_layer is None or self._weight_pack is None:
            raise RuntimeError(f"{type(self).__name__} weights have not been processed")
        if apply_router_weight_on_input:
            raise NotImplementedError(
                f"{type(self).__name__} applies routing weights at the combine"
            )
        if hidden_states.shape[0] == 0:
            return
        pack = MoEActivationPack(
            hidden_states_q=hidden_states.contiguous(),
            hidden_states_scale=None,
            topk_ids=topk_ids.to(torch.int32).contiguous(),
            topk_weights=topk_weights.to(torch.float32).contiguous(),
        )
        output.copy_(self._moe_layer(pack, self._weight_pack))


class FlashInferSm12xMxfp4Experts(_FlashInferUnifiedMxfp4Experts):
    """SM120 CuTe-DSL MXFP4 x MXFP8 experts (`SM12xMxfp8Mxfp4Config`)."""

    _BACKEND_NAME = "sm12x_cutedsl"

    def _make_backend_config(self):
        from flashinfer.fused_moe import SM12xMxfp8Mxfp4Config

        return SM12xMxfp8Mxfp4Config()

    def _make_weight_view(
        self,
        w13: torch.Tensor,
        w2: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_scale: torch.Tensor,
        *,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
    ) -> dict[str, torch.Tensor]:
        # Checkpoint fused w13 is [gate; up]; the kernel reads [up; gate].
        w1 = swap_w13_to_w31(w13).contiguous()
        w2 = w2.contiguous()
        # UE8M0 scales: [E, N, K/32] -> [E, K/128, N] int32 -> uint8
        # [E, K/128, 4N].
        s1 = swap_w13_to_w31(w13_scale).view(torch.uint8).contiguous()
        s1 = s1.view(torch.int32).transpose(1, 2).contiguous().view(torch.uint8)
        s2 = w2_scale.view(torch.uint8).contiguous()
        s2 = s2.view(torch.int32).transpose(1, 2).contiguous().view(torch.uint8)
        return {
            "w1_weight": w1,
            "w1_weight_sf": s1,
            "w2_weight": w2,
            "w2_weight_sf": s2,
        }


class FlashInferCutileMxfp4Experts(_FlashInferUnifiedMxfp4Experts):
    """SM120 cuTile MXFP4 x MXFP8 experts (`CuTileMxfp4Mxfp8Config`)."""

    _BACKEND_NAME = "cutile"

    def _make_backend_config(self):
        from flashinfer.fused_moe import CuTileMxfp4Mxfp8Config

        return CuTileMxfp4Mxfp8Config()

    def _make_weight_view(
        self,
        w13: torch.Tensor,
        w2: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_scale: torch.Tensor,
        *,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
    ) -> dict[str, torch.Tensor]:
        from flashinfer.fused_moe.prepare import prepare_cutile_mxfp4_weights
        from flashinfer.tllm_enums import ActivationType

        # prepare_cutile_mxfp4_weights takes canonical [up; gate] and swaps to
        # the kernel's [gate; up] order.
        return prepare_cutile_mxfp4_weights(
            swap_w13_to_w31(w13),
            swap_w13_to_w31(w13_scale),
            w2,
            w2_scale,
            num_local_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation_type=ActivationType.Swiglu,
            device=w13.device,
        )
