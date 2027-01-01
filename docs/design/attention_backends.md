# Attention Backend Feature Support

The priority and feature tables on this page are auto-generated from the
attention backend registry by
`docs/mkdocs/gen_files/generate_attention_backends.py`, based on the checks in
`AttentionBackend.validate_configuration()`.

## Setting the Attention Backend

### Command Line

There are two ways to specify the backend from the command line:

**Option 1: Using `--attention-backend` (simple)**

```bash
vllm serve <model> --attention-backend FLASH_ATTN
```

**Option 2: Using `--attention-config.backend` / `-ac.backend` (structured config)**

```bash
# Dot notation
vllm serve <model> --attention-config.backend FLASH_ATTN
vllm serve <model> -ac.backend FLASH_ATTN

# JSON format
vllm serve <model> --attention-config '{"backend": "FLASH_ATTN"}'
vllm serve <model> -ac '{"backend": "FLASH_ATTN"}'
```

> **Note:** `--attention-backend` and `--attention-config.backend` are mutually
> exclusive. Use one or the other, not both.

### Python API

Use `AttentionConfig` with the `LLM` class:

```python
from vllm import LLM
from vllm.config import AttentionConfig
from vllm.v1.attention.backends.registry import AttentionBackendEnum

# Method 1: Using AttentionConfig with enum
llm = LLM(
    model="Qwen/Qwen3-0.6B",
    attention_config=AttentionConfig(backend=AttentionBackendEnum.FLASH_ATTN),
)

# Method 2: Using attention_backend parameter with string
llm = LLM(
    model="Qwen/Qwen3-0.6B",
    attention_backend="FLASH_ATTN",
)
```

## Backend Selection Behavior

### Triton/FlashAttention Composite

On Hopper, `TRITON_FLASH_ATTN` is preferred for compatible multimodal-prefix
configurations. It uses Triton when the current queries need bidirectional
image attention and FlashAttention for causal text prefills and decode, with a
shared KV cache. The causal child must resolve to FA4. This happens
automatically for FA4-only shapes such as head size 512 and models whose
version policy promotes all layers to FA4, including Gemma 4. A standalone
head-size-256 configuration whose version policy selects FA3 falls back to
Triton for the whole layer.

No attention override is needed for supported multimodal models:

```bash
vllm serve google/gemma-4-31B-it
```

### Triton/FlashInfer Composite

On Blackwell, `TRITON_FLASHINFER` is preferred for compatible
multimodal-prefix configurations, including Gemma 4 with BF16 or FP8 KV cache. It uses
Triton when a batch's current queries require bidirectional image attention,
and FlashInfer for causal text prefills and decode. Historical image tokens
alone do not select Triton.

This instantiates `create_composite_attention_backend` from
`vllm/v1/attention/backends/composite.py` with Triton,
FlashInfer, and `MMPrefixAttentionRouting`. The reusable factory owns child
implementations, metadata dispatch, compatible cache requirements, and workspace
sharing. The routing policy selects the child and defines graph-capture safety.
Other combinations can reuse the same machinery.

The backend supports head dimensions 256/512, FP16/BF16 and FP8 KV cache,
and 64-token kernel pages with a head-major cache layout. TRTLLM handles causal
attention at both head dimensions; its hdim512 kernels do not support 128-token
pages.
For Gemma 4, full CUDA graphs cover single-token batches; multi-token batches
use the non-full-graph execution path. Models whose image masks extend beyond
the sliding window cannot use full attention graphs with this composite.
Context parallelism, R-SWA, attention sinks,
and adaptive verification are not supported by this composite.

It can also be selected explicitly:

```bash
vllm serve google/gemma-4-31B-it \
    --attention-backend TRITON_FLASHINFER
```

### Manual Selection

When you explicitly set a backend via `--attention-backend` or `AttentionConfig`:

1. The backend is **validated** against your configuration (model dtype, head
   size, compute capability, etc.)
2. If the backend **doesn't support** your configuration, an error is raised
   with the specific reason
3. If valid, the backend is used

Example error when selecting an incompatible backend:

```text
ValueError: Selected backend FLASHMLA is not valid for this configuration.
Reason: ['compute capability not supported']
```

### Automatic Selection

When no backend is specified (the default):

1. vLLM iterates through backends in **priority order** (see tables below)
2. Each backend is validated against your configuration
3. The **first compatible backend** is selected
4. If no backend is compatible, an error is raised listing all backends and
   their incompatibility reasons

## Backend Priority (CUDA)

When no backend is explicitly selected, vLLM chooses the first
compatible backend from these priority-ordered lists.

Priority is **1 = highest** (tried first).

### Standard Attention (MHA, MQA, GQA)

--8<-- "gen:priority-standard"

### MLA Attention (DeepSeek-style)

--8<-- "gen:priority-mla"

> **\*** For sparse MLA, FP8 KV cache always prefers `FLASHINFER_MLA_SPARSE`. With BF16 KV cache, `FLASH_ATTN_MLA_SPARSE_FA4` (then `FLASHINFER_MLA_SPARSE`) is preferred for low query-head counts (<= 16) on SM 10.x, while `FLASHMLA_SPARSE` is preferred otherwise.
>
> **Note:** ROCm and CPU platforms have their own selection logic. See the platform-specific documentation for details.

## Legend

| Column | Description |
| ------ | ----------- |
| **Dtypes** | Supported model data types (fp16, bf16, fp32) |
| **KV Dtypes** | Supported KV cache data types (`auto`, `fp8`, `fp8_e4m3`, etc.) |
| **Block Sizes** | Supported KV cache block sizes (%N means multiples of N) |
| **Head Sizes** | Supported attention head sizes |
| **Sink** | Attention sink support (for StreamingLLM) |
| **Non-Causal** | Non-causal (bidirectional) attention support for decoder models |
| **Sparse** | Sparse attention support (MLA only) |
| **MM Prefix** | Multimodal prefix full attention support |
| **DCP** | Decode Context Parallelism support (`--decode-context-parallel-size`) |
| **Attention Types** | Supported attention patterns (Decoder, Encoder, Enc-Dec) |
| **Compute Cap.** | Required CUDA compute capability (N/A for non-CUDA backends) |

**Symbols:** ✅ = Supported, ❌ = Not supported

## Standard Attention (MHA, MQA, GQA) Backends

--8<-- "gen:table-standard"

> **†** FlashInfer Native is the regular FlashInfer path. XQA is the SM90 decode path exposed through FlashInfer's TRTLLM decode API. trtllm-gen is used on SM100 and supports sinks. Disable XQA/trtllm-gen via `--attention-config.use_trtllm_attention=0`.
>
> **\*** Specify the FlashAttention version via `--attention-config.flash_attn_version=2`, `3`, or `4`. Default is FA4 on SM100+ (Blackwell), FA3 on SM90 (Hopper), FA2 otherwise.

### b12x

The b12x backend supports causal decoder attention on NVIDIA SM120 and SM121
GPUs. b12x ships with FlashInfer (`flashinfer-python>=0.7.2`). Select it with:

```bash
vllm serve <model> --attention-backend b12x
```

### ROCM_AITER_FA GQA decode kernel

On ROCm gfx950 (MI355X), `ROCM_AITER_FA` runs decode and speculative-decode verify
with a dedicated FlyDSL kernel (full-attention and sliding-window layers) instead of
AITER paged or unified attention when all of these hold:

- FP8 KV cache (`--kv-cache-dtype fp8`) in the default (unshuffled) layout;
- an attention layer with head size 64, 8 query heads per KV head, at most 16 KV
  heads on each rank and no attention sinks, logit soft cap or ALiBi;
- a decode batch in which every request has the same number of query tokens, 1 to 8
  (plain decode, or 1 to 7 draft tokens; for full-attention layers, fewer than two
  requests per compute unit).

The kernel is enabled automatically and needs FlyDSL (`flydsl`, installed with
recent `aiter`). It reads the KV cache in the backend's 16- or 32-token kernel
blocks. Other layers and
batches use the AITER kernels. Muse Spark (128 / 16 heads of 64) is one model with
this shape. The entry point is `vllm/v1/attention/ops/rocm_gqa_verify.py`.

### FlashInfer Cake

`CAKE` is the `FLASHINFER` backend with its paged decode and prefill calls on
FlashInfer's Cake FMHA kernels (`backend="cake"`) instead of trtllm-gen, on
NVIDIA SM100 and SM103 GPUs. FlashInfer picks the Cake route for each call;
shapes outside Cake's optimized routes run on its slow reference kernel.

## MiniMax M3 Sparse Attention Backends

Block-sparse GQA backend used by MiniMax M3 sparse ("lightning indexer")
layers. It is wired in directly by the model and is not part of the
automatic priority lists above. A lightning indexer scores KV blocks, the
top-k blocks (plus fixed init/local blocks) are selected, and attention
attends only to those blocks; index keys live in a separate side cache.

--8<-- "gen:table-minimax"

## MLA (Multi-head Latent Attention) Backends

MLA uses separate backends for prefill and decode phases.

### Prefill Backends

To explicitly select a prefill backend, use
`-ac.mla_prefill_backend=<BACKEND>` (e.g., `FLASH_ATTN`, `FLASHINFER`).
Otherwise, the prefill backend is selected automatically at runtime based on
hardware and configuration.

--8<-- "gen:table-mla-prefill"

> **‡** Automatic selection tries FlashAttention first. On Blackwell
> (SM100), the fallback order is TRT-LLM Ragged, FlashInfer, then
> TokenSpeed MLA; for (qk_nope_head_dim=192, qk_rope_head_dim=64,
> v_head_dim=256) TRT-LLM Ragged is tried before FlashAttention. On other
> GPUs, only FlashAttention is considered.

### Decode Backends

MLA decode backends are selected using the standard
`-ac.backend=<BACKEND>` argument (e.g., `FLASHMLA`, `TRITON_MLA`).

--8<-- "gen:table-mla-decode"

> **Note:** `nvfp4` on `FLASHINFER_MLA` also needs BF16 activations, head size 576, SM100/SM103, FlashInfer 0.7.4 or newer with its experimental kernel sources (its Cake NVFP4 MLA decode) and a CUDA 13.4+ toolkit; see [NVFP4 KV Cache for Dense MLA](../features/quantization/quantized_kvcache.md#nvfp4-kv-cache-for-dense-mla).

### DeepSeek V4 Decode Backends

DeepSeek V4 sparse MLA uses its own decode backends, selected via
`--attention-backend=<BACKEND>` (e.g., `FLASHMLA_SPARSE_DSV4`,
`FLASHINFER_MLA_SPARSE_DSV4`). They share the V4 sparse-index
pipeline (compressor + SWA + indexer, 256-token blocks, head 512);
default on NVIDIA is `FLASHINFER_MLA_SPARSE_DSV4` on SM12x and
`FLASHMLA_SPARSE_DSV4` on other supported CUDA architectures.

On SM120/SM121, `VLLM_FLASHINFER_DSV41_SM120_CAKE=1` selects FlashInfer's
`cake` sparse-MLA decode kernels for the DeepSeek-V4.1 FP4 extra-cache path.
It rewrites the V4.1 KV records from per-token records into the page layout
those kernels read: `page_size` value rows followed by the page's UE8M0
scales (plus the same for the 288-byte FP4 rows). Decode steps then run on
`cake`, one launch per
`VLLM_FLASHINFER_DSV41_SM120_CAKE_MAX_TOKENS` decode rows (default 256,
0.67 GB of split-K scratch per 256 rows at 64 heads); a wider step takes
several launches, and prefill stays on the sparse kernels that read the same
cache. The layout is part of the cache, so a prefix cache or KV-transfer
snapshot written with one setting cannot be loaded with the other.

Four further SM120/SM121 FlashInfer kernels are opt-in and independent of the
decode backend above. Each defaults off, and when it is off — or declines the
operands it was handed — vLLM runs the path it ran before, which makes them
safe to A/B against the default:

- `VLLM_FLASHINFER_DSV41_SM120_MEGA_GATE=1` fuses the DeepSeek-V4.1 MoE gate
  GEMM, the `sqrtsoftplus` score, the correction bias, the top-k and the
  renormalization into one kernel. It only takes over when the runner's router
  logits are not consumed elsewhere (no naive dispatch, no PCP) and the experts
  do not take quantized router input, so the separate gate GEMM can be dropped.
- `VLLM_FLASHINFER_DSV41_SM120_INDEXER_LOGITS=1` computes the DSA indexer
  decode logits with FlashInfer's paged FP8 MQA logits instead of DeepGEMM's.
  Both the logits and their scheduler buffer come from FlashInfer — the two
  schedulers' buffers are not interchangeable — so this path needs an FP8
  (132-byte) indexer K cache, FP32 logits, one context length per row, and no
  DCP. Its
  logits rows are as wide as the addressable KV rather than `max_model_len`,
  and its non-device routes flush denormals, so logits can differ from
  DeepGEMM's on denormal inputs.
- `VLLM_FLASHINFER_DSV41_SM120_FUSED_INDEXER_TOPK=1` runs the DSA indexer
  decode step as one FlashInfer SM120 kernel:
  `flashinfer.dsa_indexer.dsa_indexer_det_topk` scores the paged indexer
  cache, applies the two-level candidate selection (the source layer writes
  its blocks, later layers rank only theirs) and selects the exact top-k,
  instead of the paged logits + candidate mask + top-k chain. It takes both
  the FP8 (132-byte) and MXFP4 (68-byte) indexer K caches, needs no DCP, and
  takes `next_n` 1–16 rows per request. It keeps a per-device
  `[rows, addressable KV]` FP32 logits scratch, like the logits path it
  replaces. The kernel returns the same top-k set in an unspecified order,
  so its numerics can differ from the chain's; off keeps the chain. When
  both it and `VLLM_FLASHINFER_DSV41_SM120_INDEXER_LOGITS` are set, the
  fused kernel takes precedence for the decode step.
  `VLLM_FLASHINFER_DSV41_SM120_FUSED_INDEXER_TOPK_ROLES` (default
  `plain,source,consumer`) restricts which indexer roles fuse, and
  `VLLM_FLASHINFER_DSV41_SM120_FUSED_INDEXER_TOPK_MAX_ROWS` (default 64)
  keeps the `plain` and `consumer` roles on the chain above that many decode
  rows (`batch * next_n`), where the fused kernel loses at large batches; on
  SM120 the consumer only crosses over past ~100 rows at 32K context, and
  `source` always fuses. Both are static: a captured decode graph has a fixed
  row count, so each batch-size graph decides once at capture and the choice
  cannot vary per replay.
- `VLLM_FLASHINFER_DSV41_SM120_FUSED_INDEXER_TOPK_PREFILL=1` uses the same
  kernel's ragged entry point for the prefill indexer: flat queries against the
  gathered flat keys, with `cu_seqlens` and `q_causal_offsets` standing in for
  the per-row key ranges, in place of the dense DeepGEMM logits + top-k. It
  covers the plain indexer layers only — the candidate source/consumer need the
  full logits — and takes both the FP8 and MXFP4 caches. Chunks whose longest
  key segment is below
  `VLLM_FLASHINFER_DSV41_SM120_FUSED_INDEXER_TOPK_PREFILL_MIN_KEYS` (default
  8192) stay dense, as do chunks below 64K keys with fewer than
  `VLLM_FLASHINFER_DSV41_SM120_FUSED_INDEXER_TOPK_PREFILL_MIN_ROWS` (default
  2048) query rows, where the per-launch setup is not amortized; at 64K keys
  and above the fused kernel wins at every row count. ShardQ positions, DCP
  and PCP fall back to dense. Measured MXFP4 prefill wins 1.14–1.70× at 8K+
  rows (1.70× at 128K keys, and 10× at 128K keys with 64 rows); off keeps the
  dense path.
- `VLLM_FLASHINFER_DSV41_SM120_FP8_CACHE_WRITER=1` writes the 528-byte
  DeepSeek-V4.1 FP8 records (compressed main cache) with FlashInfer's record
  writer, in both the inline-scale and the `cake` page-footer layouts. Its
  records can differ from the Triton writer's by one `float8_e4m3fn` ULP in
  the RoPE dims, because the shared rotation kernel rounds them to `bfloat16`
  before quantizing; the group scales are identical.
- `VLLM_FLASHINFER_DSV41_SM120_PRECISION=bf16` switches the SM120 sparse-MLA
  wrapper (prefill, and decode without `CAKE`) from its FP8 compute route to
  the BF16 one, which dequantizes the 528-byte UE8M0 records first. SGLang's
  SM120 DSv4.1 integration uses BF16 by default (single-op error 0.2–0.3%
  versus 3.2–3.9% for FP8, sgl-project/sglang#45851). The KV layouts are the
  same either way (SGLang's V4.1 528-byte and V4.1_FP4 288-byte records match
  this backend's), and the `CAKE` decode kernel always computes in BF16.
  Default `fp8` is unchanged.
- `VLLM_FLASHINFER_DSV41_SM120_CUTLASS_MOE=1` makes `moe_backend=auto` try
  FlashInfer's CUTLASS grouped GEMM for the DeepSeek-V4/V4.1 MXFP4 routed
  experts first on SM12x: MXFP4 weights with MXFP8 activations (quantized by
  the prepare step), the top-k reduce fused into the FC2 epilogue, SwiGLU with
  the model's clamp. It is SGLang's SM120 default for V4.1. Unsupported
  configs fall through to the usual list; `--moe-backend flashinfer_cutlass`
  selects it explicitly without the switch.
- `VLLM_FLASHINFER_MOE_EP_SM120=1` lets `--moe-backend flashinfer_moe_ep_cutedsl`
  run on SM120 with FlashInfer's CuTeDSL megakernels, which dispatch the
  tokens, run the expert GEMMs and combine the outputs over PCIe P2P in one
  kernel: MXFP4 x MXFP8 for MXFP4 experts, NVFP4 x NVFP4 for NVFP4 experts. The backend binds `--all2all-backend passthrough`
  and, with TP > 1 and EP, turns on sequence parallelism: the MoE all-reduce is
  replaced by the megakernel's dispatch/combine and attention's by a
  reduce-scatter and all-gather (see `VLLM_FLASHINFER_DSV41_SM120_B12X_PCIE_SP`).
  The MXFP4 weights go in as loaded. NVFP4 experts need FlashInfer 0.7.7 or
  newer and the checkpoint's static activation input scales: as on SM107, the
  layer maximum over the EP group sets the activation and FC1-output
  quantization, and weight reload is not supported. Batches up to
  `VLLM_FLASHINFER_MOE_EP_SM120_WORKSPACE_TOKENS` tokens per rank (comma list,
  default `128`) use a workspace of that capacity, larger ones the full one;
  each capacity costs one kernel frontend build and graph capture per MoE
  layer at startup. EPLB is not supported.
- `VLLM_FLASHINFER_SM120_SPARSE_MLA_DCP=1` lets `FLASHINFER_MLA_SPARSE_SM120`
  run with `--decode-context-parallel-size`. Each DCP rank keeps the sparse
  top-k entries it stores, attends them with the DCP-gathered query heads
  (at most 128) and returns the base-2 LSE; a row with no local entries
  returns output 0 and LSE `-inf`, and the DCP merge combines the ranks.
- `VLLM_FLASHINFER_DSV41_SM120_B12X_MHC=1` runs the DeepSeek-V4.1 lagged mHC
  pre and the shifted post+pre (post mix-back, RMS-scaled projection,
  Sinkhorn, collapse with the previous sublayer's pre-mix and RMSNorm) on
  FlashInfer's b12x `norm.mhc` kernels instead of TileLang. It takes the
  production recipe only (4 streams, hidden 4096/5120/7168, `hc_eps=1e-6`,
  20 Sinkhorn iterations, `rms_eps` 1e-20/1e-6/1e-5, post multiplier 2) and
  up to `VLLM_FLASHINFER_DSV41_SM120_B12X_MHC_MAX_TOKENS` tokens (default
  8192); the first layer and anything else keep TileLang. Plans are prepared
  per power-of-two token bucket on the first eager call of each recipe (a
  JIT compile at startup), because b12x cannot prepare under CUDA graph
  capture. Its projections are TF32, so results can differ from TileLang's
  in the last bits.
- `VLLM_FLASHINFER_DSV41_SM120_B12X_WO_PROJ=1` runs the DeepSeek-V4.1 output
  projection (inverse RoPE + MXFP8 quantization, grouped WO-A, WO-B) of the
  FlashInfer sparse-MLA layers on FlashInfer's b12x `gemm.wo_projection`
  kernels. It takes native MXFP8 checkpoints (32x32 UE8M0 `wo_a`/`wo_b`),
  layers without GEMM-RS and up to
  `VLLM_FLASHINFER_DSV41_SM120_B12X_WO_PROJ_MAX_TOKENS` tokens (default 512);
  everything else keeps the stock path. Its packing keeps one extra FP8 copy
  of WO-A and WO-B per layer (memory the KV cache loses). Plans (exact 1..8
  tokens, then power-of-two buckets) are prepared on the first eager call.
- `VLLM_FLASHINFER_DSV41_SM120_B12X_PCIE_RS=fp8|bf16` replaces the MoE
  combine of `--all2all-backend allgather_reducescatter` (NCCL
  `reduce_scatterv`) with FlashInfer's b12x PCIe two-shot reduce-scatter over
  CUDA-IPC peer buffers, for SM12x boxes without NVLink. `fp8` sends each
  partial as per-token FP8 e4m3 (lossy: one FP8 rounding per partial) with
  FP32 accumulation; `bf16` sends BF16 and accumulates in FP32 in a fixed rank
  order. It needs equal shards, so it only serves steps where every DP rank
  carries the same token count (CUDA-graph-padded steps) of at most
  `VLLM_FLASHINFER_DSV41_SM120_B12X_PCIE_RS_MAX_TOKENS` tokens per rank
  (default 1024, sizes the IPC staging); uneven eager steps keep NCCL. It is
  ignored when `VLLM_MOE_AG_RS_FIXED_ORDER_COMBINE` is set. The channel is set
  up on the first eligible eager step (2, 4 or 8 ranks).
- `VLLM_FLASHINFER_DSV41_SM120_B12X_EP_MOE=1` runs the DeepSeek-V4/V4.1 MXFP4
  routed experts under expert parallelism (no EPLB) on b12x `moe.ep_moe`,
  either EP over DP with `--all2all-backend allgather_reducescatter` (the
  all-gather gives every EP rank the same BF16 tokens and global top-k, the
  reduce-scatter sums the partials; it combines with
  `VLLM_FLASHINFER_DSV41_SM120_B12X_PCIE_RS`) or EP over a TP group without
  all2all kernels (DP 1: the tokens are already replicated and the MoE
  all-reduce sums the partials). Each rank computes the weighted partial sum
  of its local experts (W4A16: FP4 weights, BF16 activations). Under `moe_backend=auto`
  the b12x W4A16 backend is tried before the usual list (DeepGEMM MXFP4,
  Marlin, ...), and under `moe_backend=b12x` it is the only variant; a config
  it does not support falls through. Dispatch then carries BF16 tokens
  (W4A16 does not quantize activations). Plans (exact 1..8 tokens, then
  power-of-two buckets up to `VLLM_FLASHINFER_DSV41_SM120_B12X_EP_MOE_MAX_TOKENS`,
  default 8192, larger batches in chunks) are prepared per layer by the b12x
  warmup or the first eager step.
- `VLLM_ALLREDUCE_USE_B12X_PCIE=1` routes small TP all-reduces (TP2/4/6/8 on
  one node, for example TP4 + EP) through FlashInfer's b12x PCIe oneshot
  all-reduce over CUDA-IPC peer buffers instead of NCCL. b12x compiles one
  launcher per shape, so only all-reduces whose row count is a CUDA graph
  capture size and whose size is at most `VLLM_ALLREDUCE_B12X_PCIE_MAX_BYTES`
  (default 4 MiB, also the IPC staging size) take it; the rest keep NCCL.
  Each `graph_capture()` scope gets its own b12x graph channel, and a shape's
  plan is prepared on its first eager call (capture warmups run eagerly
  inside the scope). It takes precedence over
  `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC`, FlashInfer's separate PCIe IPC
  all-reduce, when both are set; its reduction order is not fixed.
- `VLLM_ALLREDUCE_USE_B12X_PCIE_DMA=1` sends prefill-size TP all-reduces
  (`VLLM_ALLREDUCE_B12X_PCIE_DMA_MIN_BYTES` 4 MiB to `..._MAX_BYTES` 80 MiB by
  default) through FlashInfer's b12x copy-engine ring all-reduce
  (reduce-scatter + all-gather over CUDA-IPC peer copies, the SMs only
  synchronize and reduce; lossless BF16/FP16). It serves eager steps and
  CUDA graphs alike, after the b12x oneshot all-reduce in the dispatch order.
  `VLLM_ALLREDUCE_B12X_PCIE_DMA_SIDE_STREAM_ONLY=1` gives it only the
  all-reduces issued on overlap (side) streams.
  Eager calls up to `VLLM_ALLREDUCE_B12X_PCIE_DMA_REPLAY_MAX_BYTES` (default
  8 MiB) replay b12x's pre-captured rings (BF16 prepared at startup); larger
  ones launch the ring directly. An eager call on a new stream waits for the
  previous one, and each `graph_capture()` scope synchronizes the device on
  entry and exit. `VLLM_ALLREDUCE_B12X_PCIE_DMA_EAGER_MIN_BYTES` (0 by
  default) keeps eager calls below that many bytes on the next backend
  (NCCL): the eager launch has a fixed floor, so 1.3-10.5 MB lose to NCCL
  (measured crossover about 24 MiB for `i8_ring` and 15 MiB for the lossless
  wire). Captured graphs ignore it. Memory: an IPC ring scratch of
  `2 * (TP - 1) / TP * MAX_BYTES` plus `2 * REPLAY_MAX_BYTES` of replay
  buffers per dtype per GPU (about 136 MiB at TP4 with the defaults).
- `VLLM_FLASHINFER_DSV41_SM120_B12X_PCIE_SP=bf16|fp8` runs sequence
  parallelism's all-gather and reduce-scatter (EP with TP > 1 and DP > 1)
  on b12x's PCIe two-shot collectives. `bf16` (TP4 only) gathers by copying
  16-byte words verbatim, so any tensor whose rows are a multiple of 16 bytes
  is exact, and reduce-scatters BF16 in FP32 with one rounding; `fp8` (TP2/4/8)
  moves BF16 rows as per-token FP8 (lossy) and leaves other tensors to the
  next backend. Up to `..._SP_MAX_TOKENS` tokens per rank (default 1024).
- `VLLM_FLASHINFER_DSV41_SM120_B12X_PCIE_AG=1` runs the `allgather_reducescatter`
  MoE dispatch all-gather on b12x's BF16 two-shot all-gather (4 ranks): the
  dispatched tensors are packed into one row and copied verbatim, so it is
  exact for quantized and BF16 activations alike. Equal shards only (uneven
  eager steps keep NCCL), up to `..._AG_MAX_TOKENS` tokens per rank (default
  1024). Pair it with `VLLM_FLASHINFER_DSV41_SM120_B12X_PCIE_RS` for the
  combine.

--8<-- "gen:table-mla-v4-decode"
