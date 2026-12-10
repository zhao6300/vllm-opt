# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import Any

import torch
import torch.nn as nn

from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import BatchDescriptor, set_forward_context
from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.eagle.utils import load_eagle_model
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
    TargetDependentARSpeculator,
)


class MTPSpeculator(TargetDependentARSpeculator):
    share_mtp_topk_indices: bool = False
    # SpeculativeConfig.mtp_context_kv_only, validated against the draft model.
    context_kv_only: bool = False
    # Set by a context KV-only draft prefill, whose top-k rows already sit at
    # the front of the shared buffer; cleared when the prefill ends.
    prefill_sampled_leading_rows: bool = False

    def load_draft_model(
        self,
        target_model: nn.Module,
        target_attn_layer_names: set[str],
    ) -> nn.Module:
        draft_model = load_eagle_model(target_model, self.vllm_config)
        if hasattr(draft_model.model, "set_prefill_rows"):
            # bind before capture; replay reads the indices updated in place
            # by prepare_prefill_inputs, including rejected and padded rows.
            draft_model.model.set_prefill_rows(self.last_token_indices)
        spec_config = self.vllm_config.speculative_config
        draft_hf_config = (
            spec_config.draft_model_config.hf_config
            if spec_config is not None
            else None
        )
        # Detect index_share_for_mtp_iteration. When True, the proposer
        # toggles skip_topk so step 0 computes MTP's own indices and
        # steps 1+ reuse them.
        self.share_mtp_topk_indices = (
            self.vllm_config.parallel_config.prefill_context_parallel_size == 1
            and getattr(draft_hf_config, "index_share_for_mtp_iteration", False)
            and hasattr(draft_model.model, "set_skip_topk")
            and hasattr(draft_model.model, "compact_topk_indices")
        )
        return draft_model

    def load_model(self, target_model: nn.Module) -> None:
        super().load_model(target_model)
        self.context_kv_only = bool(self.speculative_config.mtp_context_kv_only)
        if not self.context_kv_only:
            return
        supports_context_kv_only = getattr(self.model, "supports_context_kv_only", None)
        if supports_context_kv_only is None or not supports_context_kv_only():
            raise ValueError(
                "mtp_context_kv_only is not supported by draft model "
                f"{type(self.model).__name__}: it needs a single-layer Qwen4Exp "
                "QSA draft without HiSparse on NVIDIA GPUs."
            )
        if self.dp_size > 1:
            raise ValueError(
                "mtp_context_kv_only does not support data parallelism: the "
                "draft MoE would run on different token counts across DP ranks."
            )
        if self.vllm_config.parallel_config.prefill_context_parallel_size > 1:
            raise ValueError(
                "mtp_context_kv_only does not support prefill context parallelism."
            )
        if self.supports_mm_inputs:
            raise ValueError(
                "mtp_context_kv_only does not support multimodal draft inputs."
            )
        self.query_start_loc_arange = torch.arange(
            self.max_num_reqs + 1, dtype=torch.int32, device=self.device
        )

    def _prefill_outside_full_graph(
        self,
        input_batch: InputBatch,
        num_rejected: torch.Tensor,
        batch_desc: BatchExecutionDescriptor,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None,
        skip_sample: bool,
        dummy_run: bool,
    ) -> None:
        if not self.context_kv_only or dummy_run:
            super()._prefill_outside_full_graph(
                input_batch,
                num_rejected,
                batch_desc,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp,
                mm_inputs,
                skip_sample,
                dummy_run,
            )
            return

        # Every row writes the draft KV; only each request's last row is read.
        num_tokens = batch_desc.num_tokens
        with set_forward_context(
            attn_metadata,
            self.vllm_config,
            num_tokens=num_tokens,
            num_tokens_across_dp=num_tokens_across_dp,
            slot_mapping=slot_mappings,
            batch_descriptor=BatchDescriptor(num_tokens=num_tokens),
        ):
            self.model.write_draft_kv(
                self.input_buffers.input_ids[:num_tokens],
                self.input_buffers.positions[:num_tokens],
                self.hidden_states[:num_tokens],
            )
        if skip_sample:
            return
        self._prefill_last_rows(input_batch, num_rejected)

    def _prefill_last_rows(
        self,
        input_batch: InputBatch,
        # [num_reqs]
        num_rejected: torch.Tensor,
    ) -> None:
        """Run the full draft layer on each request's last prefill row, as a
        one-token-per-request batch, and sample draft token zero from it."""
        num_reqs = input_batch.num_reqs
        rows = self.last_token_indices[:num_reqs]
        input_ids = self.input_buffers.input_ids
        positions = self.input_buffers.positions
        input_ids[:num_reqs] = input_ids[rows]
        positions[:num_reqs] = positions[rows]
        self.hidden_states[:num_reqs] = self.hidden_states[rows]
        torch.clamp(
            self.query_start_loc_arange,
            max=num_reqs,
            out=self.input_buffers.query_start_loc[: self.max_num_reqs + 1],
        )
        seq_lens = self.input_buffers.seq_lens
        torch.sub(
            input_batch.seq_lens[:num_reqs],
            num_rejected[:num_reqs],
            out=seq_lens[:num_reqs],
        )
        seq_lens[num_reqs:].zero_()

        # A token-keyed PIECEWISE graph if one holds the batch; FULL draft
        # prefill graphs replay `_prefill` itself, so they are not used here.
        batch_desc = BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.NONE, num_tokens=num_reqs, num_reqs=num_reqs
        )
        if self.prefill_cudagraph_manager is not None:
            graph_desc = self.prefill_cudagraph_manager.dispatch(
                num_reqs, num_reqs, uniform_token_count=None, num_active_loras=0
            )
            if graph_desc.cg_mode == CUDAGraphMode.PIECEWISE:
                batch_desc = graph_desc
        idx_mapping = self.idx_mapping[:num_reqs]
        slot_mappings = self.block_tables.compute_slot_mappings(
            idx_mapping,
            self.input_buffers.query_start_loc[: num_reqs + 1],
            positions[:num_reqs],
            batch_desc.num_tokens,
        )
        attn_metadata = self._build_uniform_attn_metadata(
            batch_desc=batch_desc,
            num_reqs=num_reqs,
            num_query_per_req=1,
            seq_lens_cpu_upper_bound=input_batch.seq_lens_cpu_upper_bound,
            step=0,
        )
        self._prepare_eplb_forward(num_reqs)
        last_hidden_states, hidden_states = self._run_model(
            batch_desc.num_tokens,
            attn_metadata,
            build_slot_mappings_by_layer(slot_mappings, self.kv_cache_config),
            num_tokens_across_dp=None,
            cudagraph_runtime_mode=batch_desc.cg_mode,
        )

        self._sample_prefill_drafts(
            num_reqs,
            slice(0, num_reqs),
            positions[:num_reqs].clone(),
            last_hidden_states,
            hidden_states,
        )
        self.prefill_sampled_leading_rows = True

    def on_prefill_begin(self, num_reqs: int) -> None:
        # Step 0 computes its own top-k. Unconditional, so a step that died
        # midway cannot leave reuse mode on.
        if self.share_mtp_topk_indices:
            self.model.model.set_skip_topk(False)

    def on_prefill_end(self, num_reqs: int) -> None:
        # Step 0 (prefill) wrote topk indices for every query token in the
        # multi-token batch. Compact them down to each request's last token so
        # steps 1+ can reuse them from the shared buffer.
        if (
            self.share_mtp_topk_indices
            and self.num_speculative_steps > 1
            and not self.prefill_sampled_leading_rows
        ):
            self.model.model.compact_topk_indices(self.last_token_indices[:num_reqs])
        self.prefill_sampled_leading_rows = False

    def on_multi_step_decode_begin(self, num_reqs: int) -> None:
        # Switch to reuse mode so draft steps 1+ skip the indexer op and read
        # the indices that step 0 wrote into the shared buffer.
        if self.share_mtp_topk_indices:
            self.model.model.set_skip_topk(True)

    def on_multi_step_decode_end(self, num_reqs: int) -> None:
        if self.share_mtp_topk_indices:
            self.model.model.set_skip_topk(False)
