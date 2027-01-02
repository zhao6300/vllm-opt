---
name: dsv41-sm120-flashinfer-ops
description: Survey the whole installed FlashInfer package (core, experimental, and embedded b12x) for DeepSeek-V4.1 on SM120, find profitable ops that are not yet integrated or are blocked, integrate them with safe fallbacks, benchmark them offline against the stock path, and turn the measurements into real deployment parameters. Use when asked to find or adopt any FlashInfer/b12x kernel for DSv4.1 SM120, unblock an opt-in switch, or choose a numeric deployment parameter such as a token cap.
---

# DSv4.1 SM120 FlashInfer Op Adoption

This is the end-to-end playbook used for the DSv4.1 SM120 P0 work: inspect
everything actually installed in FlashInfer, find profitable missing or blocked
ops, integrate them without risking the stock path, measure them offline, and
produce a concrete parameter block for the real deployment.

Scope is the **entire `flashinfer` package** plus the embedded `b12x` suite,
not just b12x. FlashInfer ships several independent op families that matter for
DSv4.1 on SM120; check all of them before concluding an op is missing.

Pair this with [dsv41-sm120-tuning](../dsv41-sm120-tuning/SKILL.md) for the
existing op-benchmark suite and log analyzer.

## 1. Ground truth: what is installed and what is running

Do not trust `/workspace/flashinfer` or any source checkout; the serving
interpreter is the truth.

```bash
/opt/venv/bin/python - <<'PY'
import torch, flashinfer
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("flashinfer", flashinfer.__version__, getattr(flashinfer, "__git_commit__", None))
import b12x
print("b12x", b12x.__file__)
PY
tileiras --version || true
nvcc --version | tail -2
tr '\0' '\n' < /proc/<vllm-serve-pid>/environ | grep -E '^(VLLM_|NCCL_|CUDA_)' | sort
pgrep -af "vllm serve"
```

Record:

- FlashInfer version and commit; torch/CUDA build; `tileiras`/`nvcc` versions;
  NCCL version; GPU name and SM count.
- Live service CLI and env: parallelism (`PP/TP/DP/EP`), `--moe-backend`,
  speculative decoding, attention backend, KV dtype, `max_num_batched_tokens`,
  `max_num_seqs`, CUDA graph mode, and every `VLLM_FLASHINFER_*`/`VLLM_DSV41_*`
  switch.
- Current kernel inventory from the service log (the `linear | ...`,
  `moe | ...`, router/mHC/attention/indexer lines), not from assumptions.
- The model config (`text_config` and `vision_config`): hidden size, MoE
  intermediate size, experts/top-k, attention heads/groups, indexer heads,
  DSpark draft experts/top-k, Engram heads, layer counts.

## 2. Inventory the whole FlashInfer package

Enumerate the installed tree first, then inspect each family's public API,
validators, and version gates. Do not stop at `experimental/b12x`.

```bash
FI=/opt/venv/lib/python3.12/site-packages/flashinfer
find "$FI" -maxdepth 3 -name '*.py' | sort
find "$FI/experimental" -maxdepth 3 -type d | sort
find "$FI/experimental/b12x" -maxdepth 3 -type d | sort
rg -n "is_supported|_supports_current_device|arch|min_cuda_version|VALIDATED_CUDA|requires" \
  "$FI" --glob '*.py' | head -100
```

Family checklist (all are candidates unless proven otherwise):

- **Attention / MLA**: `flashinfer.mla` (`_sparse_mla_sm120`,
  `cake_dsv4`, `cake_dsv41_mixed`, `mla_compress`, dense MLA),
  `flashinfer.experimental.deepseek_v41` (experimental decode), `b12x.attention`
  (`compressed_sparse_mla`, `dsa_indexer`, `mla_compress`, `varlen`, `paged`).
- **Indexer / top-k**: `flashinfer.attn_scores` (`FP8MQATopKWrapper`,
  `prefill_indexer`, `mqa_topk`), `flashinfer.dsa_indexer`,
  `flashinfer.sm120_paged_mqa_logits`,
  `flashinfer.experimental.deepgemm_sm120_paged_mqa_logits`,
  `flashinfer.topk`, `flashinfer.topk_varlen`, `b12x.attention.dsa_indexer`.
- **MoE**: `flashinfer.fused_moe` (CUTLASS, CuTe-DSL, cuTile, TRTLLM,
  unified `MoELayer`/`MoEWeightPack`), `flashinfer.moe_ep` (cutedsl, cake,
  nosync, megamoe, `moe_ep_cutedsl`), `b12x.moe`, `b12x.gemm` grouped GEMMs.
- **GEMM / linear**: `flashinfer.gemm` (`mm_mxfp8`, block-scaled,
  low-latency, FP4, `routergemm`), `flashinfer.cutile`,
  `b12x.gemm` (`wo_projection`, `mm`, `bmm`, `bf16_gemv`, `bf16_vocab_projection`,
  `block_fp8_linear`, `mla_query_projection`, `cake_*`).
- **Normalization / mHC / vision**: `flashinfer.norm`, `flashinfer.mhc`,
  `flashinfer.experimental.sm120_mega_mhc`,
  `flashinfer.experimental.hc_sum_sm100`, `b12x.norm` (`mhc`, `vision`).
- **Routing / gate**: `flashinfer.experimental.sm12x_mega_gate`,
  `flashinfer.experimental.deepgemm_mega_gate`, `flashinfer.gemm.routergemm`.
- **Sequence / Engram**: `b12x.sequence` (`engram`, `ple_hash`, `mtp_feedback`),
  `flashinfer.sequence` if present.
- **Communication**: `flashinfer.comm` (pcie IPC AG/RS, allreduce, all2all),
  `flashinfer.moe_ep` transport, `b12x.comm` (`pcie`, `roce`), `nccl` shims.
- **Sampling**: `flashinfer.sampling`, `flashinfer.cake_sampling`,
  `b12x.gemm.bf16_vocab_projection`, batch-sharded sampling integration.
- **Quantization**: `flashinfer.quantization`, `flashinfer.mxfp8/nvfp4`,
  `b12x.quantization`.

For each candidate, record the exact contract: dtype, contiguous/alignment,
shape/divisibility, scale layout (MXFP4/MXFP8/NVFP4/FP8, 128x4 vs 8x4,
page/footer scales), CUDA/PTX/tileiras/NCCL minimum, graph-capture support,
TP/EP/EPLB support, and whether it replaces a hot launch or only a small part
of a step.

## 3. Inventory: installed vs integrated vs useful

Build four buckets before writing code:

1. **Integrated and active**: visible in the service log.
2. **Integrated but off or blocked**: search `vllm/envs.py`,
   `vllm/model_executor/layers/fused_moe/`, `vllm/models/deepseek_v41/`,
   `vllm/models/deepseek_v4/`, `vllm/utils/flashinfer.py`, and
   `vllm/model_executor/kernels/linear/` for the switch and its selection
   conditions. A switch can be on while a guard silently rejects the model.
3. **Installed but not wired**: inspect the family directories above and read
   the op docstring/validators, not just its name.
4. **Not applicable**: wrong arch (`SM100/103/107` only), wrong geometry
   (`E`, `K`, head dims, `H`), wrong layout, EP-only vs local-only, unsupported
   world size, or rollback-unsafe under speculative verify.

Useful searches:

```bash
rg -n "flashinfer|b12x" vllm/models/deepseek_v41 vllm/models/deepseek_v4 \
  vllm/model_executor/layers/fused_moe vllm/utils/flashinfer.py | head -200
rg -n "VLLM_FLASHINFER_DSV41_SM120|VLLM_FLASHINFER_MOE_EP_SM120|VLLM_MXFP8" \
  vllm/envs.py vllm -g '*.py' | head -200
```

## 4. Rank by real serving value

Prioritize by measured or logged cost, not by kernel novelty:

- Is the stock path actually hot in the service log (layer count, token range,
  prefill vs decode)?
- Does the op remove a launch, a quantization step, a fallback, or a whole
  prefill chunk?
- Is it active on the real topology (EP vs TP, PP, DP, DSpark, VL)?
- What is the worst-case regression if it is enabled?

Typical DSv4.1 SM120 hotspots and traps across FlashInfer families:

- **SM12x mega gate** (`flashinfer.experimental.sm12x_mega_gate`): blocked
  whenever `bias_vl` is present. DSv4.1-Flash is a VL checkpoint, so every MoE
  layer has `gate.bias_vl`; a guard requiring `bias_vl is None` disables the
  fused gate and leaves the separate gate GEMM plus `_dsv4_topk_kernel`.
  FlashInfer supports `image_bias` + `image_token_mask`; the mask must be
  filled per graph and shared across layers to avoid a ~2.7 µs/layer fill
  regression.
- **b12x WO projection** (`b12x.gemm.wo_projection`): the default token cap
  (512) sends every prefill chunk above it to the BF16 emulation path. Raising
  the cap needs incremental bucket preparation and a clean fallback above the
  largest prepared bucket.
- **Sparse MLA / cake** (`flashinfer.mla._sparse_mla_sm120`): SM120 DSv4.1
  cake decode supports heads `{8,16,32,48,64,80,96,112,128}`; `cake_dsv41_mixed`
  needs CUDA >= 13.2 for direct BF16 conversion; footer-scale layout is
  required by `VLLM_FLASHINFER_DSV41_SM120_CAKE`; `cake_mla_nvfp4_paged_decode`
  needs CUDA >= 13.4. Check `has_flashinfer_sparse_mla_sm120_config/cake`.
- **Indexer logits / top-k** (`flashinfer.attn_scores`,
  `flashinfer.dsa_indexer`, `deepgemm_sm120_paged_mqa_logits`): check the
  `use_fp4_cache` contract; some FP8-only SM120 paths are inert for
  `indexer_kv_dtype=mxfp4`; `FP8MQATopKWrapper` and `fp4_paged_mqa_logits` are
  SM100/103/107 only; `prefill_indexer` validates exact CUDA releases
  (13.0–13.4) and falls back off-list.
- **MoE backends** (`flashinfer.fused_moe`, `flashinfer.moe_ep`,
  `flashinfer.cutile`): cuTile MXFP4 requires `tileiras >= 13.3`; unified
  local MoE (`sm12x_cutedsl` and cuTile) is non-EP and non-EPLB only; EP
  deployments use `flashinfer.moe_ep`/`flashinfer_cutlass`. `moe_ep` cake/nosync
  requires NCCL 2.30.7; `megamoe`/`mega_moe_v3` have SM90/SM100a gates.
- **mHC** (`flashinfer.norm.mhc`, `sm120_mega_mhc`, `hc_sum_sm100`):
  SM120 mega mHC is cooperative and can deadlock with PP NCCL broadcasts or
  side-stream collectives; check `sm120_mega_mhc_supported`,
  `supports_mhc_all_reduce` (SM100 TP4 only), and the skill's decision rules.
- **Communication** (`flashinfer.comm`, `b12x.comm.pcie`): PCIe IPC AG/RS
  supports limited world sizes (e.g. 8/12/16); b12x PCIe DMA all-reduce
  supports TP2/4/6/8 and can move data on copy engines; check NCCL version and
  side-stream-only switches.
- **Sampling / vocab** (`flashinfer.sampling`, `cake_sampling`,
  `bf16_vocab_projection`): check whether the deployment uses batch-sharded
  sampling and whether the kernel supports the full vocab or only max_tokens=1;
  DSpark rows are >=6.
- **TP constraints**: `moe_intermediate_size=2304`; TP4 gives 576 per rank,
  TP8 gives 288. Unified MoE requires `% 128 == 0`; `flashinfer_cutlass` pads
  to 640/384 (+11%/+33%). Pure TP also halves KV-cache capacity versus
  TP2×DP2 and needs chunked AR/DBO/DMA tuning.
- **Overlap**: pure TP all-reduce is not inherently slow. DSv4.1 has chunked
  AR (`VLLM_DSV41_CHUNKED_AR_TOKENS`), b12x PCIe DMA side-stream all-reduce
  (TP2/4/6/8), and DBO (`--enable-dbo`, auto `all-reduce-overlap` for pure TP).
  Check whether the topology blocks them (`sequence parallel`, fused mHC AR,
  DBO, DP=1 for DP pipeline).

## 5. Integrate minimally and fail closed

Follow the repository design rules: the stock path must stay correct when the
new kernel declines.

- Keep the feature opt-in; do not flip defaults unless the user explicitly
  asks to fix the numeric value after measurement.
- Validate every kernel contract in the router/op wrapper (dtype, shape,
  contiguity, alignment, device, `input_ids` shape/dtype, bias size) and return
  `None` to fall back on any mismatch.
- Never add host reads of GPU tensors or host/device synchronization on the
  steady-state path.
- For CUDA graphs, bind stable buffers and capture the fill/update ops inside
  the graph. Do not allocate/compile during replay. If a per-layer mask is
  needed, share one captured mask across layers using a capture-start epoch
  hook; verify replay after mutating `input_ids` in place.
- For multi-bucket plans, prepare buckets incrementally; if a bucket fails,
  keep smaller buckets, log once, and fall back above the largest prepared
  bucket. Do not raise from `_bucket`/`_plan`.
- Keep the diff small: extend the existing router/op rather than adding a new
  parallel implementation. Put tests next to the existing SM120 suite.
- Check `vllm/utils/flashinfer.py` lazy wrappers and feature probes before
  importing a new FlashInfer module directly; keep optional imports lazy.

Reference implementations from the P0 work:

- [sm12x_mega_gate_router.py](../../../vllm/model_executor/layers/fused_moe/router/sm12x_mega_gate_router.py)
- [b12x_wo.py](../../../vllm/models/deepseek_v41/nvidia/ops/b12x_wo.py)
- [test_sm120_flashinfer_opt_ins.py](../../../tests/models/deepseek_v41/nvidia/test_sm120_flashinfer_opt_ins.py)

## 6. Test: correctness first, then timing

Correctness tests must compare against the stock path on the real shapes and
cover the failure/fallback path:

- ids/weights exact or tight tolerance (`ids` equal; weights `relmax` near
  `1e-6` for routing).
- Boundary tokens (e.g. image sentinel `[lo, lo+5)`, `lo-1`, `lo+5`), padded
  rows, non-contiguous inputs, missing `input_ids`.
- CUDA graph capture + replay with in-place `input_ids` updates.
- Partial plan failure and batches above the prepared cap.
- Run the targeted suite, e.g.:

```bash
CUDA_VISIBLE_DEVICES=<free-gpu> /opt/venv/bin/python -m pytest \
  tests/models/deepseek_v41/nvidia/test_sm120_flashinfer_opt_ins.py \
  -k "mega_gate or b12x_wo" -q
```

For offline timing:

- Never stop a live service without explicit user approval. Check
  `nvidia-smi`; the runner refuses below `MIN_FREE_MIB` unless `FORCE=1`.
- If forced to share a busy GPU, use the GPU with the most free memory, keep
  per-call memory small (fewer capture iterations, smaller `--experts` if
  needed), compare A/B in the same process/run, and report the contention
  caveat. Do not present busy-GPU absolute numbers as idle numbers.
- Use CUDA-graph replay timing (`min` over repeats), not eager Python timing.
- Validate the methodology by reproducing a previous absolute number (e.g.
  b12x WO at M=1/6/512) before trusting new rows.
- Measure startup plan preparation time, scratch bytes, and graph-capture peak
  memory; these decide whether a larger cap is safe.
- Check the live service log/health after any shared-GPU run.

Useful commands:

```bash
# Existing full op suite (free GPUs)
bash benchmarks/kernels/run_dsv41_sm120_flashinfer_ops.sh

# Local MoE backends, including cuTile when supported
CUDA_VISIBLE_DEVICES=<gpu> /opt/venv/bin/python \
  benchmarks/kernels/benchmark_dsv41_sm120_flashinfer_ops.py moe_local \
  --experts 384 --backends sm12x_cutedsl,cutile

# Overlap/model-level sweep
/opt/venv/bin/python .agents/skills/dsv41-sm120-tuning/scripts/sweep_overlap.py \
  --model /models/DeepSeek-V4.1-Flash-1214 --pp 2 --tp 4 --dp 1 \
  --case decode=64*1@8192 --case prefill=8192
```

## 7. Turn measurements into real parameters

A parameter recommendation must be a concrete env/CLI block, not a vague
"enable X".

- Choose token caps from `max_num_batched_tokens` and the bucket list; verify
  the cap covers the real chunk size and that the largest scratch fits.
- Compare against the **serving** stock path (`VLLM_MXFP8_GEMM_BACKEND=auto`,
  actual `--moe-backend`, actual TP/EP), not an old benchmark's stock column.
- Report per-layer and per-step savings (multiply by layers per PP stage), plus
  startup and memory cost.
- State restart requirements and which DP/EP/TP-specific switches become inert
  after a topology change.
- Keep the tuning rule: do not change defaults in code during a tuning run;
  change a default only when the user asks to fix the measured value.

Worked results from this repo (RTX PRO 5000 72GB, SM120, FlashInfer 0.7.8):

- Mega gate with `bias_vl`, 20-layer chain, per-layer µs:
  M=6 6.5→6.3 (1.03x), M=16 7.1→6.3 (1.12x), M=512 18.4→16.8 (1.09x),
  M=1024 31.0→25.8 (1.20x), M=8192 196.6→182.6 (1.08x); ids equal,
  `relmax <= 1.2e-6`. Sharing the captured image mask removed a ~2.7 µs/layer
  fill regression that made M<=512 0.67–0.93x.
- b12x WO projection, `VLLM_MXFP8_GEMM_BACKEND=auto`, µs:
  M=512 75.6→75.2 (1.01x), M=1024 171.4→134.5 (1.27x),
  M=2048 336.0→258.4 (1.30x), M=4096 685.1→525.9 (1.30x),
  M=8192 1399.8→1051.0 (1.33x). Cap=8192 prepares 18 buckets; warm prep
  ~4.3 s, max scratch 206.6 MB; default cap set to 8192.
- cuTile MXFP4 MoE: tileiras 13.5 now reports supported, but E=32/64 smoke
  tests put cuTile near CUTLASS and well behind `sm12x_cutedsl`; it is also
  rejected with EP/EPLB. Do not enable it for the EP deployment; re-test full
  E=384 only on a free GPU.
- Already-integrated FlashInfer families visible in the service log:
  `FlashInferCutlassMxfp8LinearKernel` (dense MXFP8 linears),
  `FlashInferExperts` (MXFP4×MXFP8 MoE), cake sparse MLA, SM120 indexer logits,
  fused indexer top-k, mega mHC, b12x mHC, b12x WO projection, and SM12x mega
  gate. Re-check the log before adding a new wrapper for any of them.

## 8. Deliverable checklist

- Files changed and why (root cause, mechanism extended, core files avoided).
- Tests run with exact command and summary line; GPU/contention caveats.
- Offline comparison table vs previous results and vs the real serving stock.
- Recommended env/CLI block, including unchanged switches and restart note.
- Known limits: EP vs TP, `% 128` intermediate padding, KV-cache capacity,
  startup/scratch cost, and what still needs an end-to-end `vllm bench
  forward` or serving A/B.
