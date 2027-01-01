# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in b12x SM12x mHC kernels for the DeepSeek-V4.1 lagged path.

`VLLM_FLASHINFER_DSV41_SM120_B12X_MHC=1` runs the lagged mHC pre and the
shifted post+pre (post mix-back, RMS-scaled projection, Sinkhorn, collapse
with the previous sublayer's pre-mix and RMSNorm) on FlashInfer's embedded
b12x `norm.mhc` kernels instead of TileLang. Each helper restates the
kernel's contract and returns None for anything outside it, so the caller
keeps the TileLang kernel; the math is the same recipe
(`vllm/model_executor/kernels/mhc/torch.py`), with TF32 projections.

Plans are declared per power-of-two token bucket (16 up to
`VLLM_FLASHINFER_DSV41_SM120_B12X_MHC_MAX_TOKENS`) and all buckets of a recipe
are prepared on its first eager call, because b12x cannot prepare a plan
under CUDA graph capture. A capture that meets an unprepared recipe falls
back to TileLang.
"""

from functools import cache
from typing import Any

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.model_executor.kernels.mhc.tilelang import mhc_pre_delayed_tilelang
from vllm.platforms import current_platform

logger = init_logger(__name__)

# The b12x production contract (b12x/norm/mhc/_tuning.py, _impl.py).
_HC_MULT = 4
_MIXES = (2 + _HC_MULT) * _HC_MULT
_HIDDEN_SIZES = (4096, 5120, 7168)
_RMS_EPS = (1.0e-20, 1.0e-6, 1.0e-5)
_HC_EPS = 1.0e-6
_SINKHORN_ITERS = 20
# b12x computes post as 2 * sigmoid.
_POST_MULT = 2.0
_MIN_BUCKET = 16

_COMPONENT = "norm.mhc"
# (operation, device, hidden, norm dtype, rms_eps, norm_eps) -> {bucket: plan}
_PLANS: dict[tuple, dict[int, Any]] = {}
_FAILED: set[tuple] = set()


@cache
def _b12x_mhc() -> Any | None:
    """The b12x `norm.mhc` module when the switch is on and it can run."""
    if not envs.VLLM_FLASHINFER_DSV41_SM120_B12X_MHC:
        return None
    if not current_platform.is_device_capability_family(120):
        logger.warning_once(
            "VLLM_FLASHINFER_DSV41_SM120_B12X_MHC is set but the device is not "
            "SM12x; keeping the TileLang mHC kernels."
        )
        return None
    try:
        from b12x.norm import mhc
    except Exception as e:  # noqa: BLE001 - optional dependency
        logger.warning_once(
            "VLLM_FLASHINFER_DSV41_SM120_B12X_MHC is set but b12x norm.mhc is "
            "unavailable (%s); keeping the TileLang mHC kernels.",
            e,
        )
        return None
    if not mhc.is_supported():
        logger.warning_once(
            "VLLM_FLASHINFER_DSV41_SM120_B12X_MHC is set but b12x norm.mhc "
            "reports unsupported (needs SM120/SM121 and nvidia-cutlass-dsl "
            ">= 4.6.0); keeping the TileLang mHC kernels."
        )
        return None
    logger.info_once("DeepSeek-V4.1 mHC: using b12x norm.mhc (SM12x).")
    return mhc


def b12x_mhc_enabled() -> bool:
    return _b12x_mhc() is not None


def _max_tokens() -> int:
    return max(_MIN_BUCKET, envs.VLLM_FLASHINFER_DSV41_SM120_B12X_MHC_MAX_TOKENS)


def _buckets() -> tuple[int, ...]:
    cap = _max_tokens()
    buckets = []
    bucket = _MIN_BUCKET
    while bucket < cap:
        buckets.append(bucket)
        bucket *= 2
    buckets.append(cap)
    return tuple(buckets)


def _bucket(tokens: int) -> int:
    for bucket in _buckets():
        if tokens <= bucket:
            return bucket
    raise AssertionError("tokens exceed the b12x mHC cap")


def _is_f32(t: torch.Tensor, shape: tuple[int, ...]) -> bool:
    return t.dtype == torch.float32 and tuple(t.shape) == shape and t.is_contiguous()


def supports_b12x_mhc(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    pre_mix: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
) -> bool:
    """Whether the lagged-mix call is inside b12x norm.mhc's contract."""
    if residual.dim() != 3 or residual.shape[1] != _HC_MULT:
        return False
    tokens, _, hidden = residual.shape
    return (
        0 < tokens <= _max_tokens()
        and hidden in _HIDDEN_SIZES
        and residual.dtype == torch.bfloat16
        and residual.is_contiguous()
        and _is_f32(fn, (_MIXES, _HC_MULT * hidden))
        and _is_f32(hc_scale, (3,))
        and _is_f32(hc_base, (_MIXES,))
        and pre_mix is not None
        and _is_f32(pre_mix, (tokens, _HC_MULT))
        and norm_weight is not None
        and norm_weight.dtype in (torch.bfloat16, torch.float32)
        and tuple(norm_weight.shape) == (hidden,)
        and norm_weight.is_contiguous()
        and rms_eps in _RMS_EPS
        and hc_pre_eps == _HC_EPS
        and hc_sinkhorn_eps == _HC_EPS
        and hc_post_mult_value == _POST_MULT
        and sinkhorn_repeat == _SINKHORN_ITERS
        and all(
            t.device == residual.device
            for t in (fn, hc_scale, hc_base, pre_mix, norm_weight)
        )
    )


def _plan(
    mhc: Any,
    operation: str,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    rms_eps: float,
    norm_eps: float,
) -> Any | None:
    """The prepared plan of this recipe's token bucket, or None to fall back."""
    hidden = int(residual.shape[-1])
    key = (
        operation,
        residual.device,
        hidden,
        norm_weight.dtype,
        float(rms_eps),
        float(norm_eps),
    )
    plans = _PLANS.get(key)
    if plans is None:
        if key in _FAILED:
            return None
        if torch.cuda.is_current_stream_capturing():
            logger.warning_once(
                "b12x mHC %s plans were not prepared before CUDA graph "
                "capture; this graph keeps the TileLang kernel.",
                operation,
            )
            return None
        plans = _prepare(mhc, key, operation, residual.device, hidden)
        if plans is None:
            _FAILED.add(key)
            return None
        _PLANS[key] = plans
    return plans[_bucket(int(residual.shape[0]))]


def _prepare(
    mhc: Any,
    key: tuple,
    operation: str,
    device: torch.device,
    hidden: int,
) -> dict[int, Any] | None:
    from b12x.preparation import FrozenMapping, require_prepared

    _, _, _, norm_dtype, rms_eps, norm_eps = key
    invocation = FrozenMapping(
        {
            "operation": operation,
            "output_mode": "functional",
            "lagged_mix": True,
            # The stage-entry pre reads the full [T, 4, H] stream.
            "expanded_residual": operation == "pre",
            "has_norm_weight": True,
            "norm_weight_dtype": str(norm_dtype).removeprefix("torch."),
            "rms_eps": rms_eps,
            "hc_eps": _HC_EPS,
            "sinkhorn_iters": _SINKHORN_ITERS,
            "norm_eps": norm_eps,
        }
    )
    plans: dict[int, Any] = {}
    try:
        for bucket in _buckets():
            plan = mhc.plan(
                mhc.Caps(device=device, max_tokens=bucket, hidden_size=hidden),
                invocation=invocation,
            )
            # Compile now, outside capture (b12x prepares lazily otherwise).
            require_prepared(plan, _COMPONENT)
            plans[bucket] = plan
    except Exception as e:  # noqa: BLE001 - keep serving on TileLang
        logger.warning(
            "b12x mHC %s (hidden=%d, rms_eps=%g, norm_eps=%g) could not be "
            "prepared, keeping TileLang for it: %s",
            operation,
            hidden,
            rms_eps,
            norm_eps,
            e,
        )
        return None
    logger.info(
        "Prepared b12x mHC %s plans for token buckets %s.", operation, list(plans)
    )
    return plans


def b12x_mhc_shifted_post_pre(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    pre_mix: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    norm_eps: float,
    capture_aux: bool,
) -> (
    tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]
    | None
):
    """`mhc_fused_post_pre_delayed_tilelang` on b12x, or None to fall back."""
    mhc = _b12x_mhc()
    if mhc is None or not supports_b12x_mhc(
        residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        pre_mix,
        norm_weight,
    ):
        return None
    assert pre_mix is not None and norm_weight is not None
    tokens, _, hidden = residual.shape
    if not (
        x.dtype == torch.bfloat16
        and tuple(x.shape) == (tokens, hidden)
        and x.is_contiguous()
        and x.device == residual.device
        and post_layer_mix.dtype == torch.float32
        and tuple(post_layer_mix.shape) in ((tokens, _HC_MULT), (tokens, _HC_MULT, 1))
        and post_layer_mix.is_contiguous()
        and _is_f32(comb_res_mix, (tokens, _HC_MULT, _HC_MULT))
    ):
        return None
    plan = _plan(mhc, "post_pre", residual, norm_weight, rms_eps, norm_eps)
    if plan is None:
        return None
    pre_out = torch.empty(
        (tokens, _HC_MULT), dtype=torch.float32, device=residual.device
    )
    residual, post, comb, layer_input = mhc.run_post_pre(
        x,
        residual,
        post_layer_mix,
        comb_res_mix,
        fn,
        hc_scale,
        hc_base,
        rms_eps=rms_eps,
        hc_eps=_HC_EPS,
        sinkhorn_iters=_SINKHORN_ITERS,
        plan=plan,
        pre_mix=pre_mix,
        pre_out=pre_out,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
    )
    aux = residual.mean(dim=1) if capture_aux else residual.new_empty(0, hidden)
    return residual, post.unsqueeze(-1), comb, layer_input, pre_out, aux


def b12x_mhc_pre_delayed(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    pre_mix: torch.Tensor | None = None,
    x: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """`mhc_pre_delayed_tilelang`, on b12x for lagged expanded-stream calls.

    The first layer (broadcast `x` with the identity pre-mix) and every call
    outside the b12x contract keep TileLang.
    """
    mhc = _b12x_mhc()
    if (
        mhc is not None
        and x is None
        and supports_b12x_mhc(
            residual,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            pre_mix,
            norm_weight,
        )
    ):
        assert pre_mix is not None and norm_weight is not None
        plan = _plan(mhc, "pre", residual, norm_weight, rms_eps, norm_eps)
        if plan is not None:
            pre_out = torch.empty(
                (residual.shape[0], _HC_MULT),
                dtype=torch.float32,
                device=residual.device,
            )
            _, post, comb, layer_input = mhc.run_pre(
                residual,
                fn,
                hc_scale,
                hc_base,
                rms_eps=rms_eps,
                hc_eps=_HC_EPS,
                sinkhorn_iters=_SINKHORN_ITERS,
                plan=plan,
                pre_mix=pre_mix,
                pre_out=pre_out,
                norm_weight=norm_weight,
                norm_eps=norm_eps,
            )
            return post.unsqueeze(-1), comb, layer_input, pre_out
    return mhc_pre_delayed_tilelang(
        residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        pre_mix=pre_mix,
        x=x,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
    )
