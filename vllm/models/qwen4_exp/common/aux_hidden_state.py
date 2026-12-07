# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which view of the HC streams Qwen4Exp hands to a drafter as aux hidden states."""

from transformers import PretrainedConfig

_SOURCES = ("hc_mean", "block_input")


def resolve_aux_hidden_state_source(
    method: str | None, draft_hf_config: PretrainedConfig | None
) -> str:
    """Return `hc_mean` (mean of the HC streams) or `block_input` (the learned
    HC mix that feeds a layer's attention).

    The draft config's `aux_hidden_state` wins. Without it, a DFlash drafter
    reads `block_input`, which its checkpoints are trained on, and any other
    drafter reads `hc_mean`.
    """
    source = getattr(draft_hf_config, "aux_hidden_state", None)
    if source is None:
        return "block_input" if method == "dflash" else "hc_mean"
    if source not in _SOURCES:
        raise ValueError(
            f"Unsupported Qwen4Exp aux_hidden_state source: {source!r}. "
            f"Expected one of {_SOURCES}."
        )
    return source
