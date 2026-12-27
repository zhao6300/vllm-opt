# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 shifted mHC on FlashInfer's SM120a mega mHC kernel.

FlashInfer's `prepare_mega_mhc` dispatches to its SM120a backend on compute
capability 12.0, which serves hidden sizes 4096/5120/7168 with four residual
streams in normal and shifted modes. It reads the FP32 projection `fn`
directly (no BF16 split), fuses the post-map, Sinkhorn, residual mixing and
RMSNorm into one persistent launch, and supports any token count up to 2**20.
"""

from functools import cache

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.v1.worker.workspace import (
    current_workspace_manager,
    is_workspace_manager_initialized,
)

logger = init_logger(__name__)

_HC_MULT = 4
_FALLBACK_SCRATCH: dict[int, torch.Tensor] = {}
_FALLBACK_STATE: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}


@cache
def _flashinfer_sm120():
    """`(prepare_mega_mhc, sm120 rules)`, or None if FlashInfer lacks them."""
    try:
        from flashinfer.experimental.deepgemm_mega_mhc import sm120
        from flashinfer.jit import env as jit_env
        from flashinfer.mega_mhc import prepare_mega_mhc
    except ImportError:
        return None
    if not hasattr(sm120, "sm120_supported"):
        return None
    sources = jit_env.FLASHINFER_CSRC_DIR / "experimental/deepgemm_mega_mhc/sm120"
    if not sources.is_dir():
        logger.info_once(
            "FlashInfer was installed without its SM120 mega mHC kernel sources; "
            "DSv4.1 keeps b12x/TileLang mHC."
        )
        return None
    return prepare_mega_mhc, sm120


@cache
def sm120_mega_mhc_supported(hidden_size: int, hc_mult: int) -> bool:
    if not envs.VLLM_FLASHINFER_DSV41_SM120_MEGA_MHC:
        return False
    if hc_mult != _HC_MULT or not current_platform.is_cuda():
        return False
    capability = current_platform.get_device_capability()
    if capability is None or (capability.major, capability.minor) != (12, 0):
        return False
    fi = _flashinfer_sm120()
    if fi is None:
        return False
    return bool(fi[1].sm120_supported(hidden_size, "bf16"))


def _state(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Persistent `(split_barriers, launch_epochs)` shared by every plan."""
    sm120 = _flashinfer_sm120()[1]
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    if is_workspace_manager_initialized():

        def allocate() -> tuple[torch.Tensor, torch.Tensor]:
            return (
                torch.zeros(
                    sm120.SPLIT_BARRIER_WORDS, dtype=torch.uint64, device=device
                ),
                torch.zeros(sms, dtype=torch.uint64, device=device),
            )

        return current_workspace_manager().get_persistent_resource(
            ("flashinfer_sm120_mega_mhc", device), allocate
        )
    index = (
        device.index
        if device.index is not None
        else torch.accelerator.current_device_index()
    )
    state = _FALLBACK_STATE.get(index)
    if state is None:
        state = (
            torch.zeros(sm120.SPLIT_BARRIER_WORDS, dtype=torch.uint64, device=device),
            torch.zeros(sms, dtype=torch.uint64, device=device),
        )
        _FALLBACK_STATE[index] = state
    return state


def _scratch(device: torch.device, num_floats: int) -> torch.Tensor:
    if is_workspace_manager_initialized():
        (scratch,) = current_workspace_manager().get_simultaneous(
            ((num_floats,), torch.float32)
        )
        return scratch
    index = (
        device.index
        if device.index is not None
        else torch.accelerator.current_device_index()
    )
    scratch = _FALLBACK_SCRATCH.get(index)
    if scratch is None or scratch.numel() < num_floats:
        scratch = torch.empty(num_floats, dtype=torch.float32, device=device)
        _FALLBACK_SCRATCH[index] = scratch
    return scratch[:num_floats]


def warmup_sm120_mega_mhc(hidden_size: int, hc_mult: int, tokens: int) -> None:
    """Build the SM120a program `tokens` selects, outside CUDA graph capture."""
    if not sm120_mega_mhc_supported(hidden_size, hc_mult):
        return
    if not 1 <= tokens <= envs.VLLM_FLASHINFER_DSV41_SM120_MEGA_MHC_MAX_TOKENS:
        return
    sm120 = _flashinfer_sm120()[1]
    props = torch.cuda.get_device_properties(torch.accelerator.current_device_index())
    splits, producer, _, res_bound = sm120.sm120_launch_config(
        tokens, hidden_size, True, props.multi_processor_count, props.name
    )
    use_tma = sm120.sm120_use_tma(producer, props.name)
    sm120.load_sm120_program(hidden_size, True, producer, res_bound, use_tma)
    if is_workspace_manager_initialized():
        _state(torch.device("cuda", torch.accelerator.current_device_index()))


def mhc_shifted_post_pre_flashinfer_sm120(
    x: torch.Tensor,
    residual: torch.Tensor,
    shifted_prev_mix: torch.Tensor,
    post_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    mix_scales: torch.Tensor,
    mix_bases: torch.Tensor,
    hc_norm_eps: float,
    hc_pre_eps: float,
    hc_post_scale: float,
    sinkhorn_eps: float,
    num_sinkhorn_iters: int,
    rmsnorm_weight: torch.Tensor,
    rmsnorm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Shifted post+pre + RMSNorm on FlashInfer's SM120a mega mHC kernel."""
    if residual.dim() != 3 or x.dim() != 2:
        return None
    tokens, hc_mult, hidden_size = residual.shape
    if hc_mult != _HC_MULT or x.shape != (tokens, hidden_size):
        return None
    if not sm120_mega_mhc_supported(hidden_size, hc_mult):
        return None
    if not (
        envs.VLLM_FLASHINFER_DSV41_SM120_MEGA_MHC_MIN_TOKENS
        <= tokens
        <= envs.VLLM_FLASHINFER_DSV41_SM120_MEGA_MHC_MAX_TOKENS
    ):
        return None
    if shifted_prev_mix is None or rmsnorm_weight is None:
        return None

    prepare_mega_mhc, sm120 = _flashinfer_sm120()
    device = residual.device
    x = x.contiguous()
    residual = residual.contiguous()
    post_mix = post_mix.contiguous()
    comb_res_mix = comb_res_mix.contiguous()
    shifted_prev_mix = shifted_prev_mix.unsqueeze(-1).contiguous()
    fn = fn.contiguous()
    mix_scales = mix_scales.contiguous()
    mix_bases = mix_bases.contiguous()
    rmsnorm_weight = rmsnorm_weight.contiguous()

    props = torch.cuda.get_device_properties(device)
    splits, _, _, _ = sm120.sm120_launch_config(
        tokens, hidden_size, True, props.multi_processor_count, props.name
    )
    split_barriers, launch_epochs = _state(device)
    scratch = _scratch(device, sm120.sm120_scratch_floats(tokens, splits))

    out = {
        "new_residual": torch.empty_like(residual),
        "new_post_mix": torch.empty_like(post_mix),
        "new_comb_res_mix": torch.empty_like(comb_res_mix),
        "y_bf16": torch.empty_like(x),
        "new_prev_mix": torch.empty_like(shifted_prev_mix),
    }
    plan = prepare_mega_mhc(
        x=x,
        residual=residual,
        post_mix=post_mix,
        comb_res_mix=comb_res_mix,
        shifted_prev_mix=shifted_prev_mix,
        fn=fn,
        mix_scales=mix_scales,
        mix_bases=mix_bases,
        rmsnorm_weight=rmsnorm_weight,
        hc_mult=hc_mult,
        hc_norm_eps=hc_norm_eps,
        hc_pre_eps=hc_pre_eps,
        hc_post_scale=hc_post_scale,
        sinkhorn_eps=sinkhorn_eps,
        num_sinkhorn_iters=num_sinkhorn_iters,
        rmsnorm_eps=rmsnorm_eps,
        rmsnorm_scale=1.0,
        sf_layout="bf16",
        out=out,
        scratch=scratch,
        split_barriers=split_barriers,
        launch_epochs=launch_epochs,
        fnp=None,
    )
    plan.run()
    return (
        out["new_residual"],
        out["new_post_mix"],
        out["new_comb_res_mix"],
        out["y_bf16"],
        out["new_prev_mix"].squeeze(-1),
    )
