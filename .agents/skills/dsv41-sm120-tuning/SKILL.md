---
name: dsv41-sm120-tuning
description: Benchmark a DSv4.1 SM120 device and recommend its optimal vLLM/FlashInfer parameter configuration. Use when asked to tune device parameters, choose SM120 FlashInfer switches, or analyze a dsv41_sm120_flashinfer_ops benchmark log.
---

# DSv4.1 SM120 Device Tuning

This skill turns the offline SM120 FlashInfer benchmarks into an actionable
environment/CLI recommendation for a device. It covers the opt-in paths added
for DeepSeek-V4.1 on SM120: mega mHC, SM12x/cuTile local MoE, SM120 MoE-EP
cutedsl/cake/nosync, and FlashInfer PCIe IPC AG/RS.

All switches default off; only recommend enabling a switch when the measured
data supports it. Never change defaults in code as part of a tuning run.

## Inputs and artifacts

- Benchmark driver: [benchmark_dsv41_sm120_flashinfer_ops.py](../../../benchmarks/kernels/benchmark_dsv41_sm120_flashinfer_ops.py)
- One-shot runner: [run_dsv41_sm120_flashinfer_ops.sh](../../../benchmarks/kernels/run_dsv41_sm120_flashinfer_ops.sh)
- Log analyzer: [scripts/analyze_results.py](scripts/analyze_results.py)
- Model-level overlap sweep: [scripts/sweep_overlap.py](scripts/sweep_overlap.py)
- Logs are written under `benchmarks/kernels/results/` (`latest.log` is a
  symlink to the newest run).

## Workflow

1. **Inspect the deployment before running anything.**
   - Check the running service command (`pgrep -af "vllm serve"`) and record
     PP/TP/DP/EP, `--moe-backend`, `--enable-eplb`, speculative decoding,
     adaptive verification, and current env switches.
   - With PP>1, record the server log's `PP transport:` line and pass it to
     the analyzer as `--pipeline nccl` or `--pipeline copy-engine`
     (`--pipeline none` for PP=1). PCIe-only boxes use NCCL.
   - Check GPU state with `nvidia-smi`. The runner refuses to start when any
     GPU has less than `MIN_FREE_MIB` (default 30000) free; do not stop a live
     service without explicit user approval. Use `FORCE=1` only for a
     deliberate low-memory smoke test.
   - Determine `--deployment ep` or `non-ep` for the analyzer. SM12x unified
     MoE rejects EP shards, so it is not applicable to EP deployments.

2. **Check the software environment.**
   - The runner's preflight prints FlashInfer/torch/CUDA versions and support
     flags for mega mHC, SM12x cutedsl, cuTile, and SM120 cake.
   - Known constraints on FlashInfer 0.7.8:
     - SM120 cake/nosync requires NCCL 2.30.7 headers and `libnccl.so.2`
       (the JIT checks `NCCL_VERSION_CODE == 23007`).
     - cuTile MXFP4 requires `tileiras >= 13.3`.
     - SM120 MoE-EP cutedsl requires `nvshmem4py-cu13` (or `-cu12` for CUDA
       12 torch) and `nvidia-nvshmem-cu13`.
   - If cake/nosync must be tested without changing the main environment,
     download `nvidia-nccl-cu13==2.30.7` into a temporary directory and run
     that case with `NCCL_HOME=<extracted>/nvidia/nccl` and
     `LD_PRELOAD=<extracted>/nvidia/nccl/lib/libnccl.so.2`. Do not mix NCCL
     versions in a production service.

3. **Run the offline benchmarks on free GPUs.**
   ```bash
   bash benchmarks/kernels/run_dsv41_sm120_flashinfer_ops.sh
   ```
   This runs `mhc`, `moe_local`, `pcie_sp`, and `moe_ep_cutedsl` (when
   `nvshmem` is importable), and skips `moe_ep` unless NCCL 2.30.7 is
   configured. For full `moe_ep` cake/nosync on a free machine:
   ```bash
   NCCL_HOME=/path/to/nccl-2.30.7 \
   LD_PRELOAD=/path/to/nccl-2.30.7/lib/libnccl.so.2 \
   python benchmarks/kernels/benchmark_dsv41_sm120_flashinfer_ops.py \
     moe_ep --world 4 --experts 384 --transport auto
   ```

4. **Analyze the log and produce the recommendation.**
   ```bash
   python .agents/skills/dsv41-sm120-tuning/scripts/analyze_results.py \
     benchmarks/kernels/results/latest.log \
     --deployment ep --pipeline nccl \
     --output benchmarks/kernels/results/tuning_report.md
   ```
   Present the recommended env block, the evidence table, and the caveats.
   Do not claim a win when the candidate is slower or when the comparison is
   confounded.

5. **Sweep the model-level overlap/streaming switches when requested.**
   These flags change model scheduling/overlap, not an isolated kernel, so use
   `vllm bench forward` (not the op benchmark):
   ```bash
   python .agents/skills/dsv41-sm120-tuning/scripts/sweep_overlap.py \
     --model /models/DeepSeek-V4.1-Flash-1214 \
     --pp 2 --tp 4 --dp 1 \
     --case decode=64*1@8192 --case prefill=8192 --case mix=4096,32*1@8192 \
     --configs base,pdl,idxq,shared128,shared512,chunked_256,chunked_2048,all
   ```
   The script runs `torchrun ... vllm bench forward` once per config, sets
   every switch explicitly (including the `=0`/empty defaults), writes
   `<output-dir>/summary.md` and `summary.json`, and prints the per-case
   `median_us` table. Add deployment-specific args with the `--bench-arg=--flag`
   form, e.g. `--bench-arg=--kv-cache-dtype --bench-arg=nvfp4_ds_mla` or a
   `--speculative-config` for verify cases. It refuses to run while a
   `vllm serve` process is alive unless `--force` is passed.
   - `VLLM_DSV41_EARLY_PDL_TRIGGER`: TileLang mHC + fused Q/KV norm-quant
     early PDL trigger; with mega mHC enabled only the attention side changes.
   - `VLLM_DSV41_INDEXER_Q_OVERLAP`: indexer queries on an aux stream; only
     FULL-graph decode-size captures (<= `VLLM_MULTI_STREAM_GEMM_TOKEN_THRESHOLD`,
     no PCP).
   - `VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD`: FULL-graph captures use
     `VLLM_SHARED_EXPERTS_STREAM_DECODE_TOKEN_THRESHOLD`; the sweep sets both.
   - `VLLM_DSV41_CHUNKED_AR_TOKENS/CHUNKS/MOE_SPLIT/WO_B_SPLIT/STREAM_PRIORITY`:
     only applies with TP>1, no sequence parallelism, no fused mHC all-reduce,
     no DBO, and batches at or above `..._TOKENS`. Split strings need >=2
     positive weights; an empty split is even chunks. Lower stream priority
     (e.g. -1) is higher priority.
   - Validate the winning config with a short accuracy check; overlap changes
     kernel concurrency and launch order.

## Decision rules

- **Mega mHC**: the SM120 kernel is one cooperative launch over every SM, so
  it cannot start while any kernel on another stream holds an SM.
  - Keep `VLLM_FLASHINFER_DSV41_SM120_MEGA_MHC=0` whenever PP>1 uses NCCL for
    the PP broadcasts: with the NCCL transport, with a copy-engine transport
    whose log says `broadcasts: none`, or with adaptive verification on (its
    confidences relay stays on NCCL). These broadcasts hold SMs on a side
    stream. With DP + EP + DSpark and LMCache's zero-token steps this
    deadlocked PP2 x DP2 serving, and turning the switch off fixed it; see
    `examples/deployment/deepseek_v41_pp2_dp4_ep4_sm120/coop_mhc_sim/`.
    Without a deadlock it still holds the last stage's drafter until stage 0
    posts its receive. Upstream vLLM runs mega mHC only on SM100 (DeepGEMM),
    validated at TP4 without PP or DP; FlashInfer's SM120 backend is still
    experimental.
  - Otherwise (PP=1, or copy-engine broadcasts): enable it when median
    `mega/TileLang >= 1.1x` and max `maxdiff` is within BF16 rounding tolerance
    (<= 0.05). Set `..._MEGA_MHC_MIN_TOKENS` to the smallest tested T from
    which it wins at every larger T (FlashInfer measured it behind b12x at T=1
    on RTX PRO 6000; upstream GLM-5.3 gates FlashInfer mega mHC by a per-GPU
    token count the same way), and `..._MAX_TOKENS` to at least the largest
    tested T. With `--enable-eplb`, validate under load: EPLB's NCCL transfers
    also hold SMs on a side stream.
  - Keep `VLLM_FLASHINFER_DSV41_SM120_B12X_MHC=1` for `capture_aux` layers and
    the stage-entry delayed pre, which mega mHC does not cover.
- **SM12x local MoE**: only for non-EP deployments. Enable
  `VLLM_FLASHINFER_DSV41_SM120_UNIFIED_MOE=sm12x_cutedsl` (or
  `--moe-backend flashinfer_sm12x_cutedsl`) when median CUTLASS/SM12x >= 1.05x
  and small-T `relmax` is small. cuTile is an alternative only when the
  preflight reports `cutile supported: True`.
- **PCIe IPC AG/RS**: enable `VLLM_FLASHINFER_DSV41_SM120_PCIE_IPC_SP=1` only
  when FlashInfer beats NCCL for both AG and RS across the tested rows. On
  PCIe-only 4-rank SM120 boxes NCCL is usually faster; keep the switch off.
- **SM120 MoE-EP cutedsl**: enable `VLLM_FLASHINFER_MOE_EP_SM120=1` and
  `--moe-backend flashinfer_moe_ep_cutedsl` only when it beats CUTLASS+AR on
  decode sizes. Otherwise keep `VLLM_FLASHINFER_MOE_EP_SM120=0` and
  `--moe-backend flashinfer_cutlass`.
- **SM120 MoE-EP cake/nosync**: requires NCCL 2.30.7 and rejects EPLB on
  SM120. Enable only if it beats CUTLASS+AR; otherwise keep off.
- **cuTile**: keep off unless `tileiras >= 13.3` and the cuTile table shows a
  win.

## Interpreting correctness columns

- `maxdiff` for mHC is an absolute BF16-scale difference; values up to a few
  BF16 ulps are expected from different accumulation order.
- `relmax` is `max|got - baseline| / max|baseline|` on synthetic random
  weights. It is a smoke check, not a real-checkpoint accuracy guarantee.
- **CUTLASS large-T baseline issue**: in `moe_local` and `moe_ep_cutedsl`,
  `relmax` can spike at larger T because the CUTLASS baseline itself changes
  behavior with T. Verify candidate consistency across T (same first rows at
  T and a smaller T) or against a PyTorch reference before attributing the
  spike to the candidate.
- For EP comparisons, `CUTLASS partial` is local-expert compute only;
  `CUTLASS+AR` adds an all-reduce over partial outputs. Neither is a full
  all-to-all dispatch/combine baseline, so treat small-T EP ratios as a
  screening signal, not an end-to-end serving claim.

## Output checklist

- Recommended env/CLI block with every switch explicit (including `=0` for
  switches that should stay off).
- Evidence per family: speedup median/range, correctness summary, and the
  tested T/rows range.
- Environment caveats: missing NCCL 2.30.7, tileiras < 13.3, missing
  nvshmem4py, EP vs non-EP applicability, or residual GPU memory.
- Note whether the service must be stopped/restarted for the recommendation
  to take effect.
