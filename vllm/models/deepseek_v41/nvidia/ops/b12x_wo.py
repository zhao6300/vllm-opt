# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in b12x SM12x fused WO-A / WO-B output projection for DeepSeek-V4.1.

`VLLM_FLASHINFER_DSV41_SM120_B12X_WO_PROJ=1` runs `dsv41_o_proj`'s inverse
RoPE + MXFP8 quantization, the grouped WO-A GEMM, the WO-B input
quantization and the WO-B GEMM on FlashInfer's embedded b12x
`gemm.wo_projection` kernels, in place of `fused_inv_rope_fp8_quant` +
`fp8_einsum` + the `wo_b` MXFP8 linear kernel.

b12x needs its own packing of the checkpoint FP8 weights, and the `wo_a` /
`wo_b` linear kernels may repack theirs, so `install_b12x_wo_packing` wraps
both layers' `process_weights_after_loading` to copy the checkpoint tensors
first: this keeps one extra FP8 copy of WO-A and WO-B per layer (the stock
path still serves batches above the cap). Only native MXFP8 checkpoints
(32 x 32 UE8M0 blocks, loaded row-expanded to `[N, K / 32]`) are packed.

Plans: exact token counts 1..8 (b12x's decode specializations, including
the fused WO-B tile) and dynamic power-of-two buckets from 16 up to
`VLLM_FLASHINFER_DSV41_SM120_B12X_WO_PROJ_MAX_TOKENS`, all prepared on the
first eager call because b12x cannot prepare under CUDA graph capture.
A bucket that cannot be prepared is skipped; batches above the largest
prepared bucket keep the stock path.
"""

from functools import cache
from typing import Any

import torch
from torch import nn

import vllm.envs as envs
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.b12x import reuse_packed_weight_storage

logger = init_logger(__name__)

_COMPONENT = "gemm.wo_projection"
_EXACT_MAX_TOKENS = 8
_MIN_DYNAMIC_BUCKET = 16
_MXFP8_BLOCK = 32

# Shape/dtype key -> {bucket: prepared plan}; buckets <= 8 are exact.
_PLANS: dict[tuple, dict[int, Any]] = {}
_SCRATCH_NBYTES: dict[int, int] = {}
_FAILED: set[tuple] = set()


@cache
def _b12x_wo() -> Any | None:
    """The b12x `gemm.wo_projection` module when the switch is on and usable."""
    if not envs.VLLM_FLASHINFER_DSV41_SM120_B12X_WO_PROJ:
        return None
    if not current_platform.is_device_capability_family(120):
        logger.warning_once(
            "VLLM_FLASHINFER_DSV41_SM120_B12X_WO_PROJ is set but the device is "
            "not SM12x; keeping the stock WO projection."
        )
        return None
    try:
        from b12x.gemm import wo_projection
    except Exception as e:  # noqa: BLE001 - optional dependency
        logger.warning_once(
            "VLLM_FLASHINFER_DSV41_SM120_B12X_WO_PROJ is set but b12x "
            "gemm.wo_projection is unavailable (%s); keeping the stock WO "
            "projection.",
            e,
        )
        return None
    if not wo_projection.is_supported():
        logger.warning_once(
            "VLLM_FLASHINFER_DSV41_SM120_B12X_WO_PROJ is set but b12x "
            "gemm.wo_projection reports unsupported; keeping the stock WO "
            "projection."
        )
        return None
    logger.info_once("DeepSeek-V4.1 WO projection: using b12x gemm.wo_projection.")
    return wo_projection


def b12x_wo_enabled() -> bool:
    return _b12x_wo() is not None


def _max_tokens() -> int:
    return max(1, envs.VLLM_FLASHINFER_DSV41_SM120_B12X_WO_PROJ_MAX_TOKENS)


def _buckets() -> tuple[int, ...]:
    cap = _max_tokens()
    buckets = list(range(1, min(cap, _EXACT_MAX_TOKENS) + 1))
    bucket = _MIN_DYNAMIC_BUCKET
    while bucket < cap:
        buckets.append(bucket)
        bucket *= 2
    if cap > _EXACT_MAX_TOKENS:
        buckets.append(cap)
    return tuple(buckets)


def _bucket(tokens: int, buckets: tuple[int, ...] | None = None) -> int | None:
    available = _buckets() if buckets is None else buckets
    if tokens <= _EXACT_MAX_TOKENS:
        return tokens if tokens in available else None
    for bucket in sorted(available):
        if bucket > _EXACT_MAX_TOKENS and tokens <= bucket:
            return bucket
    return None


def _geometry(layer: nn.Module) -> tuple[int, int, int, int, int, int, int]:
    """(groups, group_width, rank, hidden, heads_per_group, nope, rope)."""
    groups = int(layer.n_local_groups)
    heads_per_group = int(layer.n_local_heads) // groups
    nope, rope = int(layer.nope_head_dim), int(layer.rope_head_dim)
    return (
        groups,
        heads_per_group * (nope + rope),
        int(layer.o_lora_rank),
        int(layer.wo_b.output_size_per_partition),
        heads_per_group,
        nope,
        rope,
    )


def _block_scales(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor | None:
    """32 x 32 UE8M0 block scales from row-expanded `[N, K / 32]` scales, or
    None when the rows of a block disagree (not a 32 x 32 checkpoint)."""
    n, k = weight.shape
    if (
        weight.dtype != torch.float8_e4m3fn
        or scale.dtype not in (torch.uint8, torch.float8_e8m0fnu)
        or n % _MXFP8_BLOCK
        or k % _MXFP8_BLOCK
        or tuple(scale.shape[-2:]) != (n, k // _MXFP8_BLOCK)
    ):
        return None
    codes = scale.reshape(n, k // _MXFP8_BLOCK).view(torch.uint8)
    blocks = codes.view(n // _MXFP8_BLOCK, _MXFP8_BLOCK, k // _MXFP8_BLOCK)
    if not torch.equal(blocks, blocks[:, :1].expand_as(blocks)):
        return None
    return blocks[:, 0].contiguous()


def _drop_packed(layer: nn.Module) -> None:
    """Fall back to the stock path, unless captured graphs already read packed
    weights that a reload could not refresh (they would serve stale values)."""
    if getattr(layer, "_b12x_wo_weights", None) is not None:
        raise RuntimeError(
            "b12x WO projection: reloaded wo_a/wo_b weights could not be "
            "repacked into the existing b12x weights; restart without "
            "VLLM_FLASHINFER_DSV41_SM120_B12X_WO_PROJ."
        )
    layer._b12x_wo_weights = None


def _stage(layer: nn.Module, name: str, linear: nn.Module) -> None:
    """Copy `linear`'s checkpoint tensors before its kernel repacks them, and
    pack the b12x weights once both projections are staged."""
    weight = getattr(linear, "weight", None)
    scale = getattr(linear, "weight_scale", None)
    staged: dict[str, Any] = layer.__dict__.setdefault("_b12x_wo_staged", {})
    if (
        not isinstance(weight, torch.Tensor)
        or not isinstance(scale, torch.Tensor)
        or weight.dim() != 2
        or (blocks := _block_scales(weight.data, scale.data)) is None
    ):
        staged[name] = None
    else:
        staged[name] = (weight.data.clone(), blocks)
    if "wo_a" not in staged or "wo_b" not in staged:
        return
    wo_a, wo_b = staged.pop("wo_a"), staged.pop("wo_b")
    if wo_a is None or wo_b is None:
        logger.warning_once(
            "b12x WO projection needs native MXFP8 (32 x 32 UE8M0) wo_a/wo_b "
            "weights; keeping the stock WO projection."
        )
        _drop_packed(layer)
        return
    _pack(layer, wo_a, wo_b)


def _pack(
    layer: nn.Module,
    wo_a: tuple[torch.Tensor, torch.Tensor],
    wo_b: tuple[torch.Tensor, torch.Tensor],
) -> None:
    wo = _b12x_wo()
    assert wo is not None
    groups, group_width, rank, hidden, *_ = _geometry(layer)
    if tuple(wo_a[0].shape) != (groups * rank, group_width) or tuple(wo_b[0].shape) != (
        hidden,
        groups * rank,
    ):
        logger.warning_once(
            "b12x WO projection: wo_a %s / wo_b %s do not match the layer "
            "geometry (groups=%d, group_width=%d, rank=%d, hidden=%d); keeping "
            "the stock WO projection.",
            tuple(wo_a[0].shape),
            tuple(wo_b[0].shape),
            groups,
            group_width,
            rank,
            hidden,
        )
        _drop_packed(layer)
        return
    try:
        weights = wo.pack_weights(
            wo_a[0],
            wo_a[1],
            wo_b[0],
            wo_b[1],
            groups=groups,
            group_width=group_width,
            rank=rank,
            hidden=hidden,
            block_size=(_MXFP8_BLOCK, _MXFP8_BLOCK),
        )
    except Exception as e:  # noqa: BLE001 - keep serving on the stock path
        logger.warning_once(
            "b12x WO projection weights could not be packed, keeping the stock "
            "WO projection: %s",
            e,
        )
        _drop_packed(layer)
        return
    # A weight reload writes into the packed tensors captured graphs read.
    layer._b12x_wo_weights = reuse_packed_weight_storage(
        getattr(layer, "_b12x_wo_weights", None), weights
    )


def install_b12x_wo_packing(layer: nn.Module) -> None:
    """Stage `layer.wo_a` / `layer.wo_b` for b12x before their kernels load.

    No-op unless `VLLM_FLASHINFER_DSV41_SM120_B12X_WO_PROJ` can run, and with
    LoRA (b12x would bypass the adapters on wo_a / wo_b).
    """
    if not b12x_wo_enabled() or getattr(
        layer.wo_a, "requires_unquantized_input", False
    ):
        return
    from vllm.config import get_current_vllm_config_or_none

    vllm_config = get_current_vllm_config_or_none()
    if vllm_config is not None and vllm_config.lora_config is not None:
        logger.warning_once(
            "b12x WO projection does not support LoRA; keeping the stock WO projection."
        )
        return
    linears = [(name, getattr(layer, name)) for name in ("wo_a", "wo_b")]
    methods = [getattr(linear, "quant_method", None) for _, linear in linears]
    if any(method is None for method in methods):
        return
    layer._b12x_wo_weights = None
    for (name, linear), method in zip(linears, methods):
        original = method.process_weights_after_loading

        def process(module, _original=original, _name=name, _linear=linear):
            if module is _linear:
                _stage(layer, _name, module)
            _original(module)

        method.process_weights_after_loading = process


def _plan(
    wo: Any,
    key: tuple,
    tokens: int,
    device: torch.device,
) -> Any | None:
    plans = _PLANS.get(key)
    if plans is None:
        if key in _FAILED:
            return None
        if torch.cuda.is_current_stream_capturing():
            logger.warning_once(
                "b12x WO projection plans were not prepared before CUDA graph "
                "capture; this graph keeps the stock WO projection."
            )
            return None
        plans = _prepare(wo, key, device)
        if not plans:
            _FAILED.add(key)
            return None
        _PLANS[key] = plans
    bucket = _bucket(tokens, tuple(plans))
    return None if bucket is None else plans[bucket]


def _prepare(wo: Any, key: tuple, device: torch.device) -> dict[int, Any] | None:
    from b12x.preparation import FrozenMapping, require_prepared

    (
        _,
        groups,
        group_width,
        rank,
        hidden,
        heads_per_group,
        nope,
        rope,
        positions_dtype,
        cos_sin_dtype,
    ) = key
    plans: dict[int, Any] = {}
    for bucket in _buckets():
        try:
            plan = wo.plan(
                wo.Caps(
                    device=device,
                    max_tokens=bucket,
                    groups=groups,
                    group_width=group_width,
                    rank=rank,
                    hidden=hidden,
                ),
                invocation=FrozenMapping(
                    {
                        "operation": "inv_rope",
                        "heads_per_group": heads_per_group,
                        "nope_dim": nope,
                        "rope_dim": rope,
                        "positions_dtype": positions_dtype,
                        "cos_sin_dtype": cos_sin_dtype,
                        # 1..8 keep b12x's exact-M decode specializations.
                        "dynamic_tokens": bucket > _EXACT_MAX_TOKENS,
                    }
                ),
            )
            # Compile now, outside capture (b12x prepares lazily otherwise).
            require_prepared(plan, _COMPONENT)
            _SCRATCH_NBYTES[id(plan)] = sum(
                int(spec.nbytes) for spec in plan.scratch_specs()
            )
            plans[bucket] = plan
        except Exception as e:  # noqa: BLE001 - keep serving on the stock path
            logger.warning(
                "b12x WO projection (groups=%d, group_width=%d, rank=%d, "
                "hidden=%d) token bucket %d could not be prepared, keeping "
                "the stock path from there on: %s",
                groups,
                group_width,
                rank,
                hidden,
                bucket,
                e,
            )
            break
    if not plans:
        return None
    logger.info("Prepared b12x WO projection plans for token counts %s.", list(plans))
    return plans


def b12x_wo_projection(
    layer: nn.Module,
    o: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
) -> torch.Tensor | None:
    """`dsv41_o_proj` (inverse RoPE, WO-A, WO-B) on b12x, or None to fall back.

    `o` is `[tokens, n_local_heads, head_dim]` (padding heads sliced off).
    The result matches `layer._wo_b_proj` without GEMM-RS: the TP partial,
    all-reduced when `wo_b` reduces its results.
    """
    wo = _b12x_wo()
    weights = getattr(layer, "_b12x_wo_weights", None)
    if wo is None or weights is None or layer.gemm_rs is not None:
        return None
    tokens = int(o.shape[0])
    if not (
        1 <= tokens <= _max_tokens()
        and isinstance(o, torch.Tensor)
        and o.dtype == torch.bfloat16
        and o.stride(-1) == 1
        and positions.dim() == 1
        and int(positions.shape[0]) == tokens
        and positions.dtype in (torch.int32, torch.int64)
        and cos_sin_cache.dtype in (torch.float32, torch.bfloat16)
        and cos_sin_cache.stride(-1) == 1
    ):
        return None
    groups, group_width, rank, hidden, heads_per_group, nope, rope = _geometry(layer)
    if tuple(o.shape[1:]) != (groups * heads_per_group, nope + rope):
        return None
    key = (
        o.device,
        groups,
        group_width,
        rank,
        hidden,
        heads_per_group,
        nope,
        rope,
        str(positions.dtype).removeprefix("torch."),
        str(cos_sin_cache.dtype).removeprefix("torch."),
    )
    plan = _plan(wo, key, tokens, o.device)
    if plan is None:
        return None
    scratch = torch.empty(_SCRATCH_NBYTES[id(plan)], dtype=torch.uint8, device=o.device)
    binding = wo.bind_inv_rope(
        plan,
        scratch=scratch,
        o=o,
        positions=positions,
        cos_sin_cache=cos_sin_cache,
        weights=weights,
        heads_per_group=heads_per_group,
        nope_dim=nope,
        rope_dim=rope,
    )
    # The output is a view of `scratch`, which the caching allocator keeps
    # alive with it.
    out = wo.run_inv_rope(binding=binding, plan=plan)
    if layer.wo_b.tp_size > 1 and layer.wo_b.reduce_results:
        out = tensor_model_parallel_all_reduce(out)
    return out
