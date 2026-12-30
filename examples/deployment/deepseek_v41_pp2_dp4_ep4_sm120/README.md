# DeepSeek V4.1: PP=2 + attention DP=4 + EP=4 + DSpark on 8 SM120 GPUs

Target: 8x RTX PRO 6000 96GB (SM120, PCIe), FlashInfer sparse MLA
(`FLASHINFER_MLA_SPARSE_DSV41`), DSpark with 5 drafts per round.
This uses plain attention data parallelism. DCP, DBO and microbatching stay off.

## Layout

```text
pipeline_parallel_size=2, tensor_parallel_size=1, data_parallel_size=4,
enable_expert_parallel=true, VLLM_PP_LAYER_PARTITION=20,20
```

vLLM orders ranks as `DP x PP x TP`, so global rank `r = 2 * dp + pp`, and DP
rank `d` gets visible GPUs `[2d, 2d+1]` (stage 0, stage 1). Each stage's four
ranks form both its DP group and its EP group:

| | Global ranks | Layers | DP / EP group |
| --- | --- | --- | --- |
| Stage 0 | 0, 2, 4, 6 | 0-19 (+ embedding, Engram layers 1 and 14) | {0, 2, 4, 6} |
| Stage 1 | 1, 3, 5, 7 | 20-39 (+ norm, LM head, DSpark) | {1, 3, 5, 7} |

The PP chains are (0,1), (2,3), (4,5) and (6,7), one per DP rank. Each EP
all-to-all stays inside one stage.

**Physical placement.** With the default `CUDA_VISIBLE_DEVICES=0..7`, the
global ranks map to the same physical GPUs, so the EP groups are physical
{0,2,4,6} and {1,3,5,7}. On a two-socket PCIe host (GPUs 0-3 on NUMA 0, 4-7 on
NUMA 1) each EP group then spans both sockets. The all-to-all of every MoE
layer crosses the socket link, while the PP hand-off, which is far lighter
(one `hidden_states` + `pre_mix` per step), stays local. That is backwards.

`serve.sh` therefore sets `GPU_ORDER=auto` by default. It runs `gpu_order.py`,
which reads `nvidia-smi topo -m` and the GPUs' sysfs NUMA nodes, chooses the
split with the cheapest links inside each EP group, and exports the
interleaved order. On a 4+4 two-socket host:

```bash
CUDA_VISIBLE_DEVICES=0,4,1,5,2,6,3,7   # stage 0 = physical 0-3 (NUMA 0), stage 1 = 4-7 (NUMA 1)
```

With that order, EP stays inside a socket and only the PP hand-off crosses it.
On a host whose NUMA split is already by parity, the chosen order stays 0..7.
`check_env.sh` prints both layouts with their link costs (`--explain`).
`serve.sh` also passes `--numa-bind` (`NUMA_BIND=1`), which pins every worker's
CPU threads and host memory to its GPU's node. Stage 0's workers, which hold
the shared Engram host tables (~200 GiB), then place them on stage 0's node.
That node needs the free memory; set `NUMA_BIND=0` if it does not have it. An
explicit `CUDA_VISIBLE_DEVICES` or `GPU_ORDER=default` overrides the
automatic order.

Every worker logs its placement at startup, e.g. with the order above:

```text
Parallel topology: global_rank=1 dp_rank=0 pp_rank=1 pp_ranks=[0, 1] tp_rank=0 ep_rank=0 ep_ranks=[1, 3, 5, 7] physical_gpu=4 device=cuda:0
```

The split at layer 20 matches the source-sharing boundary
(`kv_source_layer_ids=[2,8,14,20]`, candidate source 20). No KV, index or
candidate cache crosses the stage boundary, and `validate_local_sharing`
checks this when the model is built. The PP payload is `hidden_states [T, hc_mult, hidden]`
(BF16) plus `pre_mix [T, hc_mult]` (FP32).

DSpark target layers `[37, 38, 39]` are captured on stage 1. Aux id `L` is
the input of layer `L`, i.e. the output of layer `L-1`. Stage 1 runs DSpark
locally and nothing is relayed. The startup log confirms this:
`aux hidden states [37, 38, 39] are captured on PP stages [1, 1, 1]; relayed ... none`.

## Stage 1 in prefill: only the last window past layer 20

Both stages run every step's tokens: prefill chunks and decodes alike pass
layers 0-19 on stage 0, then layers 20-39 on stage 1. In DeepSeek V4.1,
though, layer 20 is the last KV source. Layers 21-39 own no compressed KV,
only a 128-token SWA cache, and their indexers read layer 20's K. Decoder
SWA bounded replay uses this:

- layer 20 writes its KV for every token;
- layer 20's rest and layers 21-39 then run on each request's last
  `sliding_window` tokens only.

On a single stage, replay starts at layer 20 from layer 19's unfinalized mHC
state. Stage 1 receives the already-posted stream (`hidden_states`) plus
`pre_mix` instead. `stage_entry_mhc_state` turns that into an equivalent
state: `residual = hidden_states`, `res_mix = I`, `post_mix = 0`, `x = 0`.
Its post is exactly the received stream, so layer 20's KV write and forward
see the same input as without PP.

The trimmed batch runs in eager steps on stage 1, which includes large prefill
chunks beyond the CUDA graph sizes. The replay CUDA graphs that let PIECEWISE
steps trim are built on the first PP rank only, because their static inputs
need token ids. Smaller mixed steps on stage 1 run the full batch.

Layers 20-39 therefore compute window rows only for the rows they run on.
With a KV connector configured, their SWA caches get KV cache groups of their
own, rebuilt by the replay (without one nothing can restore a window, and the
groups stay as they were). As in DeepInfer, a prefix store (LMCache
`store_replay_windows`) restores the windows of layers 0-19 only, and the
scheduler takes such a window only when at least 128 uncached tokens remain;
layers 20-39 then read no window KV below the hit (`Request.rebuilt_start`).
A full-prompt hit thus recomputes the prompt's last LMCache chunk, plus a
128-token replay when fewer than 128 tokens remain past that chunk's start.

## Memory (rough, per GPU; measure on the real host)

| Stage | Routed experts (MXFP4, /4 by EP) + scales | Attention/dense (replicated per DP rank) | Embedding / head | DSpark |
| --- | --- | --- | --- | --- |
| 0 | ~31 + ~3 GiB | ~3.5 GiB | embedding ~1.9 GiB | - |
| 1 | ~31 + ~3 GiB | ~3.5 GiB | head ~1.9 GiB + DSpark embedding ~1.9 GiB | draft layers |

The Engram tables (~183 GiB FP8 plus scales) stay in pinned host memory
(`--engram-config '{"cpu_offload":true}'`, the default). The four stage-0 DP replicas
share one copy through `/dev/shm`, so the host needs about 200 GiB free there.
Without EP each GPU would hold all of its stage's experts (~130 GiB), which does
not fit. The "PP=2, DP=4, EP=false" baseline therefore only works with a smaller
test checkpoint.

## SM120 path

What runs on SM120 for this configuration, and the settings it requires:

| Component | SM120 implementation | Requirement |
| --- | --- | --- |
| Target and DSpark attention | `DeepseekV4FlashInferSM120Attention` (`FLASHINFER_MLA_SPARSE_DSV41`); the drafter inherits the target backend | `--kv-cache-dtype nvfp4_ds_mla`: FP8 MXFP8-record SWA cache plus NVFP4 compressed cache. `fp8` aliases to it. `fp8_ds_mla`, `auto` and `bfloat16` are rejected |
| FlashInfer decode dispatch | `SparseMLASm120Wrapper`, DSV4.1 table | entries for `(padded heads, SWA window)` for the target and `(padded heads, window + 5 padded to 64)` for the non-causal DSpark drafter. Layer construction raises without them |
| KV pages | 64 compressed states per kernel page | `--block-size 64`, the size the SM120 FP4 KV path was validated with |
| Indexer logits | DeepGEMM `fp8_fp4_(paged_)mqa_logits`. SM120 has no other backend; 5-token verify decode uses the flattened single-token path | DeepGEMM with sm_12x kernels. The indexer K cache stays FP8; `INDEXER_KV_DTYPE=mxfp4` is opt-in |
| Routed experts (MXFP4) | `DEEPGEMM_MXFP4` by default when DeepGEMM is installed, otherwise Marlin | `MOE_BACKEND=marlin` if the DeepGEMM FP4 MoE test fails on the host |
| Block-FP8 linears, mHC pre-norm GEMM | DeepGEMM, with a TileLang fallback for mHC | `VLLM_USE_DEEP_GEMM=0` disables DeepGEMM everywhere, including the indexer, which then has no backend. Do not set it here |
| EP all-to-all | `allgather_reducescatter` (NCCL) | works over PCIe. DeepEP, MoRI and the NVLink backends do not |
| CUDA graphs | `FULL_AND_PIECEWISE` (default); SM120 metadata builders report `ALWAYS` | none |

Not used on SM120: FlashMLA, FlashMLA mega attention, mega MoE and the mHC
stream overlap. PCP would force FlashMLA, so do not enable it.

**A/B or a second instance: give each its own calibration directory.** The
SM120 wrapper now freezes the plan of every key captured into a CUDA graph, so
a later calibration change cannot make eager calls and graph replays disagree.
Shapes that are not captured still re-prepare when ``sparse_mla_sm120_cpb.json``
changes, and two instances sharing ``FLASHINFER_WORKSPACE_BASE`` would rewrite
that file for each other. For A/B runs set a per-instance
``FLASHINFER_AUTOTUNE_DIR`` (e.g. ``/cache/jit/autotune-<port>``), or
pre-calibrate once and make the file read-only. Calibration is only written
during startup warmup; with a private directory the epoch is stable after
capture.

The SM120 FP4 KV fix on the base branch (`a0e2c96938`, "address FlashInfer
sparse KV by cache row") was checked end to end with TP1 x DP4 + DSpark,
block size 64 and `FULL_AND_PIECEWISE`. This deployment keeps the same
attention, KV and DSpark settings and adds PP=2 and EP.

## Steps

1. **Phase 0, environment:**
   - `bash check_env.sh` checks for 8 SM120 GPUs, P2P within each PP pair and EP group,
     the FlashInfer build and the `/dev/shm` size, and prints `nvidia-smi topo -m`.
   - `python preflight.py /models/DeepSeek-V4.1-Flash` checks against the real checkpoint
     config. It confirms that the 20/20 split keeps every KV, index and candidate
     source local and that the DSpark target layers sit on stage 1. It also checks
     that FlashInfer ships the DSV4.1 SM120 dispatch entries for the target and
     DSpark shapes, and that the DeepGEMM symbols the SM120 path calls exist.
2. **Phase 0, SM120 kernel tests on one GPU:** these check that the kernels compute
   correct values. The preflight only checks that they exist.
   ```bash
   pytest tests/v1/attention/test_flashinfer_sparse_mla_sm120_api.py \
          tests/v1/attention/test_deepseek_v41_block_size.py \
          tests/v1/attention/test_dspark_noncausal_sparse_mla.py \
          tests/kernels/test_compressor_kv_cache.py \
          tests/kernels/attention/test_deepgemm_attention.py \
          tests/kernels/test_fused_indexer_q_rope_quant.py \
          "tests/kernels/moe/test_deepgemm.py::test_deepgemm_fp4_vs_triton"
   ```
   If only the last test fails, serve with `MOE_BACKEND=marlin`.
3. **Phase 1, serve:** `MODEL=/models/DeepSeek-V4.1-Flash bash serve.sh`.
   In the log, check:
   - the `Parallel topology` lines;
   - `aux hidden states [37, 38, 39] are captured on PP stages [1, 1, 1]`;
   - `Using DeepSeek's nvfp4_ds_mla KV cache format`;
   - the MoE backend line.
4. **Phase 1, tests:**
   `DSV41_MODEL=/models/DeepSeek-V4.1-Flash pytest tests/v1/distributed/test_dsv41_pp2_dp4_ep4_dspark.py`
   - Checks the rank and group mapping.
   - Runs single and concurrent requests with async scheduling on and off.
   - Checks DSpark against target-only greedy decoding by token match
     (`DSV41_MIN_TOKEN_MATCH_RATIO`, default 0.9).
   - Checks answers that catch SM120 KV addressing errors, which full-length
     outputs alone would hide: `17 * 23 = 391`, plus needle recall in a short
     prompt and in a ~20k-token prompt that spans several prefill chunks.
5. **Phase 2, measure:** `MODEL=... bash bench_matrix.sh` (see below).

## Capturing a hang

Serve with `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800` so the workers outlive the
capture. Once the log shows `No available shared memory broadcast block`, run as
root `LOG=vllm-dsv41-<date>.log bash capture_hang.sh` (add `LMCACHE_LOG=...`,
and `CUDA_GDB=1` to list each worker's running kernels; attaching pauses the
process). It writes `hang-<date>.tar.gz` and prints, per process, what the main
thread waits for and whether its stack moved across `INTERVAL` (30) seconds. A
worker that stays in a kernel launch is blocked on a full CUDA queue, so its GPU
is stuck on an earlier kernel; cuda-gdb names it. `coop_mhc_sim/` simulates the
mega mHC deadlock this pattern matched.

## Phase 2: measurement

`bench_matrix.sh` runs these configurations, the plan's C, D and E:

| Name | DSpark | `PP_SEND_BUFFERS` | `PP_MICROBATCH_BALANCE` | `PP_NUM_MICROBATCHES` |
| --- | --- | --- | --- | --- |
| `C_ep1_dspark0` | off | 0 | 0 | 2 (default) |
| `D_ep1_dspark1` | on | 0 | 0 | 2 |
| `E1_dspark1_sendbuf2` | on | 2 | 0 | 2 |
| `E2_dspark1_balance` | on | 0 | 1 | 2 |
| `E3_dspark1_sendbuf2_balance` | on | 2 | 1 | 2 |
| `E4_dspark1_m3_sendbuf3_balance` | on | 3 | 1 | 3 |

For each configuration, `vllm bench serve` runs at concurrency 1/8/32/64 with
2k-token inputs, plus a 32k-token prefill run. Use `ONLY="D_ep1_dspark1 ..."`
to run a subset. At the end, `summarize_results.py` prints:

- a table of TTFT, p99 TTFT, TPOT, p99 TPOT, output and total tok/s, and
  DSpark acceptance rate and length;
- the last `PP step profile` line of every rank.

**Concurrency sweep.** `CONCURRENCIES` is the total concurrency across the 4 DP
ranks. The default is `1 8 16 32 64 128 256 512 1024`. The matrix raises the
server limits so that admission does not cap the sweep first:
`MAX_NUM_SEQS=256` per rank (1024 total) and `MAX_CUDAGRAPH_CAPTURE_SIZE=1024`.
With `TPOT_SLO_MS` (default 50), the summary reports per configuration the
highest concurrency whose mean TPOT fits, plus the peak output throughput and
the concurrency where it occurs.

**Step profile** (`VLLM_PP_STEP_PROFILE_INTERVAL=N`, on by default in the
matrix). Every N steps each worker logs CUDA-event averages:
`step` (GPU cadence), `execute`, `busy`, `recv_wait`, `send_wait`,
`token_wait`, `sample`, `draft` and `gpu`.

- `busy` is `(execute - token_wait) / step`. `gpu` adds `sample` (which
  includes `draft`), the last stage's sampling and DSpark drafting, so read
  stage 1's load from `gpu`.
- A low `busy` on stage 1 with a high `recv_wait` means stage 0 starves it.
- A high `send_wait` on stage 0 means stage 0 stalls on the 19 -> 20 send.
- `token_wait` is stage 0 waiting for the sampled tokens and drafts of an
  earlier step to come back from stage 1. Both stages idling with a large
  `token_wait` (or `recv_wait` on stage 1) means the round trip through the
  stages, not either stage's work, limits the pipeline. That is when M=3 helps.
- With data parallelism the line ends with `dp_sync X (host Y, Z/step)`: the
  per-step DP all-reduce (a CPU collective on the host). `host` is how long the
  host waited in it, `dp_sync` is how long the stream sat idle meanwhile, and
  `Z` is the collectives per step (above 1, dummy batches ran between steps).
  `dp_sync` far below `host` means the host ran ahead of the GPU and the wait
  cost nothing. `dp_sync` close to `host` means the GPU starved while the host
  waited for the slowest rank. `dp_sync` is part of `execute`, so `busy` counts
  it. DP ranks log windows of N steps from their own step counters, so compare
  ranks by log timestamp, not by line.

The host never synchronizes; events are read once they complete.

**Kernel breakdown.** With `PROFILE_DIR=/tmp/traces` the matrix also captures
torch profiler traces, and `analyze_traces.py` splits each rank's GPU time
into these categories:

- PP P2P (NCCL SendRecv)
- EP all-to-all (NCCL AllGather/ReduceScatter of `allgather_reducescatter`)
- token/draft relay (NCCL Broadcast)
- indexer, attention, MoE, mHC, GEMM

It also reports the GPU busy fraction. This is how to get the EP all-to-all
and P2P shares: under FULL CUDA graphs, Python-level hooks around them never run.

## Maximum concurrency

`max_num_seqs` is per DP engine, so total concurrency is 4 × the per-rank
value. Per DP rank, the limits are, in the order they usually bind:

| Limit | Per DP rank | Source |
| --- | --- | --- |
| TPOT target | measured: the knee of the sweep | each request decodes every 2 steps, so TPOT ≈ 2 × step time |
| SM120 decode plan | about 20 requests (10 per microbatch × 6 tokens = 64 rows) | `_FLASHINFER_DSV4_DECODE_MAX_TOKENS = 64`; wider steps use FlashInfer's prefill plan. A possible step change to look for in the sweep |
| CUDA graph coverage | about 170 requests with the default 512-token ceiling | `min(max_num_seqs × 6 × 2, 512)` on non-datacenter Blackwell; larger decode steps run eager. Raise with `MAX_CUDAGRAPH_CAPTURE_SIZE` |
| `MAX_NUM_SEQS` | 64 in `serve.sh`, 256 in the matrix | configuration |
| KV cache | ~4000 at 8k context, ~350 at 128k, ~45 at 1M (estimate) | stage 0 holds ~630 B/token of compressed KV + indexer K (FP8) and ~2 MB of SWA per request; stage 1 ~420 B/token + ~2.3 MB |
| Token budget | ~2700 (8192 × 2 microbatches / 6 tokens) | `max_num_batched_tokens` |

The KV numbers assume ~30 GiB of KV per GPU; the startup log's
`GPU KV cache size` and `Maximum concurrency for N tokens per request` lines
are authoritative. Set `MAX_NUM_SEQS` to the sweep's TPOT-SLO concurrency
divided by 4. If that lands above ~170 per rank, also raise
`MAX_CUDAGRAPH_CAPTURE_SIZE` to cover `requests per microbatch × 6` tokens.

## Phase 3: PP send buffers (`VLLM_PP_SEND_BUFFERS=N`, `PP_SEND_BUFFERS` in serve.sh)

By default, stage 0 waits at the top of every step for its previous send of
`hidden_states` + `pre_mix`. Its outputs are CUDA-graph static buffers, so the
next replay would otherwise overwrite data that is still being sent. With N ≥ 1:

- the worker (`vllm/v1/worker/gpu/pp_send_ring.py`) copies each step's payload
  into one of N buffers, preallocated at `max_num_batched_tokens` rows before
  memory profiling, so the KV cache budget accounts for them;
- each buffer is sent from its own copy, and only reusing a buffer waits for
  the send that last used it.

Stage 0 can then run up to N steps ahead of stage 1's receives. The waits are
`handle.wait()` on the NCCL work, which holds the GPU stream and never the CPU.
The ring is skipped when experimental pipeline-sharing payloads are on.

With cooperative kernels (e.g. SM120 mega mHC), `PPHandler` also waits for every
sampled-token receive it consumes, and on idle DP steps posts it after the dummy
forward; an NCCL receive in flight would otherwise keep the kernel from
launching.

`VLLM_PP_TRANSPORT=copy_engine` moves the activations off NCCL on PCIe GPUs: copy
engines hold no SM, so the transfer overlaps stage 1's compute even with mega
mHC on. A CUDA event marks each step's copy ready, and each TP rank sends 1/TP of
the whole tensors. With DP > 1 the sampled tokens, drafts and adaptive
verification confidences move to copy engines too; stage 0 then waits on the
host until stage 1 has queued them, and the startup log lists them after
`broadcasts:`. At DP 1 they stay on NCCL (`broadcasts: none`). `auto` never
picks this path, and `VLLM_PP_SEND_BUFFERS` is ignored under it. It needs P2P
access between the PP GPUs (`torch.cuda.can_device_access_peer`). Before serving
with it, check data integrity on the host:
`pytest tests/distributed/test_pp_transport.py -k pcie`.

With TP > 1, the next stage still all-gathers those 1/TP chunks with NCCL on its
main stream. `VLLM_PP_COPY_ENGINE_TP_GATHER=1` moves that to copy engines: each
rank copies its chunk into its TP peers' receive buffers on a side stream, which
overlaps the stage's previous step and holds no SM, at the cost of a host barrier
across TP ranks per receive. Stage 0 to stage 1 traffic is unchanged. The startup
log then says `TP gather included`. Small decode steps can lose more to the extra
synchronization than they gain, so only steps of at least
`VLLM_PP_COPY_ENGINE_TP_GATHER_MIN_TOKENS` tokens (default 1024) use it.

On the receiving side, `VLLM_PP_RECV_SIDE_STREAM=1` (NCCL transport only) posts
the receive and the TP all-gather on a side stream, so both overlap stage 1's
previous sampling and drafting instead of following them. It is ignored with
cooperative kernels (e.g. SM120 mega mHC), which cannot launch while the receive
holds SMs. A/B it with `VLLM_PP_STEP_PROFILE_INTERVAL=100`: stage 1's receive
wait should drop.

## DP > 1 without sequence parallelism

With DP > 1, TP > 1 and EP, the TP ranks of a DP rank split the token stream
between them. `VLLM_DSV41_DP_SEQUENCE_PARALLEL=0` keeps the whole batch on each
of them, as at DP 1. Then:

- `wo_b` and the MoE output end in a TP all-reduce, so
  `VLLM_DSV41_CHUNKED_AR_TOKENS` applies to them. Every DP rank splits its own
  rows, from the size of the largest one; the log says `MoE outputs overlap
  their TP all-reduce in chunks under DP` once it does. Engram outputs are
  chunked too when the Engram tables are shared in `/dev/shm` (the default).
- `VLLM_DSV41_CHUNKED_AR_DP_PIPELINE=1` (off by default) also overlaps the MoE's
  DP dispatch and combine: every chunk's dispatch is issued first, and dispatches
  and combines run on a side stream beside other chunks' experts. The log says
  `under DP the MoE's dispatch and combine overlap other chunks' experts`. A step
  in which some DP rank has too few rows to give every chunk its own stays
  sequential. It needs `allgather_reducescatter` and no LoRA.
- `VLLM_ALLREDUCE_B12X_PCIE_DMA_SIDE_STREAM_ONLY=1`, with
  `VLLM_ALLREDUCE_USE_B12X_PCIE_DMA=1`, gives the copy-engine all-reduce only the
  chunks' all-reduces on the side stream; the main stream keeps FlashInfer PCIe
  IPC and its other backends. The DMA's size limits then apply to chunks alone,
  and the log says `is taking side-stream all-reduces` once it does.
- Decoder SWA bounded replay turns on: in eager prefill steps stage 1 runs
  layers 21-39 on each request's window only.
- mHC, norms and the router gate run on every token on both TP ranks, and the PP
  boundary carries whole tensors, which stage 1 all-gathers over TP
  (`VLLM_PP_COPY_ENGINE_TP_GATHER=1` moves that to copy engines).

It has not run on GPUs. Compare outputs and throughput before keeping it.

The live PP2 × TP2 × DP2 measurements of these switches, the b12x DMA size
windows, mixed-step behavior and the 8192 prefill graph analysis are recorded in
[B12X_DMA_SIDE_STREAM.md](B12X_DMA_SIDE_STREAM.md).

## Vocabulary-sharded sampling

`VLLM_VOCAB_SHARDED_SAMPLING=1` keeps sampling and verification on each TP
rank's own quarter of the vocabulary. The ranks all-gather per-row statistics
(tens to a few hundred KB a step) instead of exchanging the target and draft
logits. It replaces `--enable-batch-sharded-sampling` when both are set.
Startup logs `Vocabulary-sharded sampling enabled.`, or why it stayed off.

- Sampled tokens follow the same distribution. The noise is the same, but the
  logsumexp and the Markov bias are computed per shard, so a run is not
  bit-identical to one without the switch.
- `min_tokens` is applied on the shards. A step with any request that uses
  top-k, top-p, min-p, penalties, logit bias, allowed token ids, bad words, a
  thinking budget, logprobs or structured output verifies on full-vocabulary
  logits on every rank, which is slower than batch-sharded sampling. Check what
  your clients send.
- It needs standard rejection sampling, probabilistic DSpark drafting and no
  watermarking.

## Phase 4: multi-microbatch PP overlap

The step-level pipeline was already in place, and this deployment uses it as
is:

- With the V2 runner and async scheduling, the engine keeps `pp_size + 1 = 3`
  batches in flight (`max_concurrent_batches`, `EngineCore.step_with_batch_queue`).
- The scheduler lets each request decode only every `pp_size` steps
  (`AsyncScheduler.decode_stagger`), so consecutive steps carry disjoint
  request sets: microbatch A and microbatch B.
- Stage 0 runs B while stage 1 runs A.
- Sampled tokens and DSpark drafts return to stage 0 through `PPHandler`'s
  ring on a separate stream and communicator, `pp_size` steps later.
- KV slots, DP token sync and EP all-to-all are per step, in the same step
  order on every rank.

What was missing is that the two microbatches stay as unequal as they started.
A burst of requests that finish prefill in the same step all land in one
microbatch, so every other step reaches the stages nearly empty and each stage
idles about half the time. `VLLM_PP_MICROBATCH_BALANCE=1`
(`PP_MICROBATCH_BALANCE` in serve.sh) fixes this:

- after each schedule, it moves the lowest-priority decodes just scheduled into
  the smaller microbatch, until the sizes differ by at most one;
- a moved request waits one extra step once;
- no request decodes sooner than `pp_size` steps after its last decode, which
  is the gap the token ring requires.

`PP_MICROBATCH_BALANCE=pack` (`VLLM_PP_MICROBATCH_BALANCE=pack`) does the
opposite: it gathers the decodes in the fullest microbatch.

- A request just scheduled moves into the fullest other microbatch while that
  one is at least as big as its own, so a group that is already the fullest
  stays put. A moved request waits extra steps once, never fewer than M.
- The steps of the other microbatch then carry no decode. A request cannot
  decode again before its token returns (the stage round trip, about two
  steps), so with the decodes in one microbatch a stage is idle for part of each
  cycle. A bounded prefill chunk fits there without delaying a token. Bound it
  with `--max-num-batched-tokens` (for example 1024) and
  `--long-prefill-token-threshold` (for example 512).
- Total running requests stay capped by `--max-num-seqs` (the runner slot
  count), so one microbatch can hold all of them and nothing spills over. Set
  `VLLM_PP_PACK_MAX_SEQS` (`PP_PACK_MAX_SEQS`) to cap the decodes per
  microbatch; the rest go to the next fullest one. Leave it at 0 until the
  decode step time is seen to grow with the batch size.
- A prefill chunk is still scheduled in the steps that carry decodes, so those
  steps get longer by the chunk's time. Two caps bound the prefill tokens a
  step carries, by kind of step:
    - `VLLM_PP_PACK_DECODE_STEP_PREFILL_TOKENS` (`PP_PACK_DECODE_PREFILL_TOKENS`)
      for steps that have decodes to run. They are on the critical path of every
      decoding request, so each prefill token there adds to TPOT. 0 defers all
      prefill from those steps. The 0 is dropped when every microbatch has
      decodes (no free step is left), so prefill cannot starve.
    - `VLLM_PP_PACK_FREE_STEP_PREFILL_TOKENS` (`PP_PACK_FREE_PREFILL_TOKENS`) for
      steps without decodes. These fit in the idle time of a stage (about 500 to
      650 tokens on this setup, to measure) and should stay below it, or the next
      decode step waits behind them.
    - Unset, the decode step takes `--long-prefill-token-threshold`
      (`LONG_PREFILL_TOKEN_THRESHOLD` in serve.sh), or `--max-num-batched-tokens`
      without it, and the free step `--max-num-batched-tokens`. They are total
      caps per step; `--long-prefill-token-threshold` still caps each request.

DBO is a different mechanism: it splits one step into two ubatches to overlap
the EP all-to-all on one rank. It stays rejected with PP and with
speculative decoding (`vllm/config/vllm.py`) and is not used here.

**Microbatches M (`VLLM_PP_NUM_MICROBATCHES`, `PP_NUM_MICROBATCHES` in
serve.sh).** The default M equals the PP size, 2. Each request decodes every M
steps, the sampled-token ring is M deep and `M + 1` batches are in flight. With
two microbatches and two stages, a microbatch must go through both stages,
sampling, drafting and the token broadcast before it can decode again, which is
more than two stage-steps. Even with perfectly balanced stages each step then
carries a bubble of about the P2P, broadcast and scheduling time. M=3 covers the
round trip when `L <= M x step`, with `L` the sum of both stages, sampling,
drafting and communication.

M=3 costs about 1.5x TPOT (a request decodes every 3 steps), makes each
microbatch a third of the running requests, and holds `4 x
max_num_batched_tokens` in flight for the KV reservation. Set
`PP_SEND_BUFFERS` to M with it. The scheduler and every worker read the
variable, so set it for the whole server. A value below the PP size is rejected;
it is ignored without the V2 runner and async scheduling. The engine-to-worker
RPC queue holds 10 messages and each step uses about two, which fits M=3
(8 messages) but not M=4.

Leave the options off for the first deployment, then compare D against E1-E4.
`test_pp_options_keep_outputs` checks, for M=2 and M=3, that enabling them
keeps the greedy outputs.

## Code changes behind this deployment

- `vllm/models/deepseek_v41/nvidia/model.py`: V4.1 now declares
  `supports_aux_hidden_states_over_pp`. Without it the V2 runner refuses
  DSpark with PP. Non-last stages send their aux states in the PP payload,
  and the last stage prepends them. Stage 1 keeps decoder SWA bounded replay
  (see "Stage 1 in prefill" below).
- `vllm/models/deepseek_v41/nvidia/dspark.py`: past the first PP stage the
  target has no input embedding to share, so DSpark loads `embed.weight` itself.
- `vllm/v1/worker/gpu_worker.py`: per-worker `Parallel topology` log and a
  `parallel_topology()` method reachable through `collective_rpc`.
- `vllm/models/deepseek_v41/common/pipeline.py`:
  `get_aux_hidden_state_stages()` maps each aux id to the stage that captures it.
- `vllm/v1/worker/gpu/pp_step_profiler.py`: the phase 2 step profiler. The
  worker and the V2 runner record spans for receive, execute, send, sample and
  draft.
- `vllm/v1/worker/gpu/pp_send_ring.py` and `Worker.execute_model`: the phase 3
  send buffers.
- `vllm/v1/core/sched/async_scheduler.py`: the phase 4 microbatch balancing.
- `vllm/envs.py`: `VLLM_PP_STEP_PROFILE_INTERVAL`, `VLLM_PP_SEND_BUFFERS` and
  `VLLM_PP_MICROBATCH_BALANCE`. All default to off and are left out of the
  compile cache key.

CPU unit tests (no GPU needed):
`tests/v1/worker/test_pp_send_ring.py`, `tests/v1/worker/test_pp_step_profiler.py`,
`tests/v1/worker/test_gpu_worker.py -k "pp_send or send_ring"`,
`tests/v1/core/test_async_scheduler.py -k microbatch`,
`tests/models/test_deepseek_v41_pipeline.py`.

## Optimization roadmap

[`PLAN.md`](PLAN.md) tracks the DeepInfer comparison and the prioritized
optimization work (shared-expert overlap, adaptive verification, fused
sampling, SWA state persistence, metadata fusion, routing, failover).
It is the checklist to update as tasks land; this README stays the
deployment reference.
