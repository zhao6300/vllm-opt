# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import functools
import json
import logging
import os
import sys
import tempfile
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    VLLM_HOST_IP: str = ""
    VLLM_PORT: int | None = None
    VLLM_RPC_BASE_PATH: str = tempfile.gettempdir()
    VLLM_USE_MODELSCOPE: bool = False
    VLLM_USE_FASTOKENS: bool = False
    VLLM_RINGBUFFER_WARNING_INTERVAL: int = 60
    VLLM_NCCL_SO_PATH: str | None = None
    LD_LIBRARY_PATH: str | None = None
    VLLM_ROCM_SLEEP_MEM_CHUNK_SIZE: int = 256
    LOCAL_RANK: int = 0
    CUDA_VISIBLE_DEVICES: str | None = None
    VLLM_ENGINE_READY_TIMEOUT_S: int = 600
    VLLM_CHAT_TEMPLATE_RENDER_TIMEOUT: float = 30.0
    VLLM_POOLING_PREPROCESSING_TIMEOUT_S: float = 0.0
    VLLM_CHAT_TEMPLATE_FUEL: int = 500000
    VLLM_API_KEY: str | None = None
    VLLM_DEBUG_LOG_API_SERVER_RESPONSE: bool = False
    S3_ACCESS_KEY_ID: str | None = None
    S3_SECRET_ACCESS_KEY: str | None = None
    S3_ENDPOINT_URL: str | None = None
    AZURE_STORAGE_CONNECTION_STRING: str | None = None
    AZURE_STORAGE_ACCOUNT_NAME: str | None = None
    AZURE_STORAGE_ENDPOINT_SUFFIX: str = "blob.core.windows.net"
    AZURE_STORAGE_SAS_TOKEN: str | None = None
    AZURE_STORAGE_ACCOUNT_KEY: str | None = None
    VLLM_MODEL_REDIRECT_PATH: str | None = None
    VLLM_CACHE_ROOT: str = os.path.expanduser("~/.cache/vllm")
    VLLM_CONFIG_ROOT: str = os.path.expanduser("~/.config/vllm")
    VLLM_USAGE_STATS_SERVER: str = "https://stats.vllm.ai"
    VLLM_NO_USAGE_STATS: bool = False
    VLLM_DO_NOT_TRACK: bool = False
    VLLM_USAGE_SOURCE: str = "production"
    VLLM_CONFIGURE_LOGGING: bool = True
    VLLM_LOGGING_LEVEL: str = "INFO"
    VLLM_LOGGING_PREFIX: str = ""
    VLLM_LOGGING_STREAM: str = "ext://sys.stdout"
    VLLM_LOGGING_CONFIG_PATH: str | None = None
    VLLM_LOGGING_COLOR: str = "auto"
    NO_COLOR: bool = False
    FORCE_COLOR: bool = False
    VLLM_LOG_STATS_INTERVAL: float = 10.0
    VLLM_TRACE_FUNCTION: int = 0
    VLLM_USE_FLASHINFER_SAMPLER: bool = True
    VLLM_BATCH_SHARDED_COMM_OPT: bool = False
    VLLM_VOCAB_SHARDED_SAMPLING: bool = False
    VLLM_VOCAB_SHARDED_SAMPLING_OPT: bool = False
    VLLM_PP_LAYER_PARTITION: str | None = None
    VLLM_CPU_KVCACHE_SPACE: int | None = None
    VLLM_CPU_OMP_THREADS_BIND: str = "auto"
    VLLM_CPU_NUM_OF_RESERVED_CPU: int | None = None
    VLLM_CPU_CI_ENV: bool = False
    VLLM_CPU_ATTN_SPLIT_KV: bool = True
    VLLM_ZENTORCH_WEIGHT_PREPACK: bool = True
    VLLM_CPU_INT4_W4A8: bool = True
    VLLM_XLA_CACHE_PATH: str = os.path.join(VLLM_CACHE_ROOT, "xla_cache")
    VLLM_XLA_CHECK_RECOMPILATION: bool = False
    VLLM_USE_FUSED_MQA_TOPK: bool = True
    VLLM_SPARSE_INDEXER_MAX_LOGITS_MB: int = 512
    VLLM_SPARSE_INDEXER_MAX_DECODE_LOGITS_MB: int = 2048
    VLLM_FLASHINFER_SM120_PREFILL_IMPL: str = "auto"
    VLLM_FLASHINFER_DSV41_SM120_CAKE: bool = False
    VLLM_FLASHINFER_DSV41_SM120_CAKE_MAX_TOKENS: int = 256
    VLLM_FLASHINFER_DSV41_SM120_MEGA_GATE: bool = False
    VLLM_FLASHINFER_DSV41_SM120_INDEXER_LOGITS: bool = False
    VLLM_FLASHINFER_DSV41_SM120_FUSED_INDEXER_TOPK: bool = False
    VLLM_FLASHINFER_DSV41_SM120_FUSED_INDEXER_TOPK_ROLES: str = "plain,source,consumer"
    VLLM_FLASHINFER_DSV41_SM120_FUSED_INDEXER_TOPK_MAX_ROWS: int = 64
    VLLM_FLASHINFER_DSV41_SM120_FUSED_INDEXER_TOPK_PREFILL: bool = False
    VLLM_FLASHINFER_DSV41_SM120_FUSED_INDEXER_TOPK_PREFILL_CANDIDATES: bool = False
    VLLM_FLASHINFER_DSV41_SM120_FUSED_INDEXER_TOPK_PREFILL_MIN_KEYS: int = 8192
    VLLM_FLASHINFER_DSV41_SM120_FUSED_INDEXER_TOPK_PREFILL_MIN_ROWS: int = 2048
    VLLM_FLASHINFER_DSV41_SM120_FP8_CACHE_WRITER: bool = False
    VLLM_FLASHINFER_DSV41_SM120_MIN_TOKENS: int = 0
    VLLM_FLASHINFER_DSV41_SM120_PRECISION: str = "fp8"
    VLLM_FLASHINFER_DSV41_SM120_CUTLASS_MOE: bool = False
    VLLM_FLASHINFER_MOE_EP_SM120: bool = False
    VLLM_FLASHINFER_SM120_SPARSE_MLA_DCP: bool = False
    VLLM_FLASHINFER_MOE_EP_SM120_WORKSPACE_TOKENS: str = "128"
    VLLM_FLASHINFER_DSV41_SM120_B12X_MHC: bool = False
    VLLM_FLASHINFER_DSV41_SM120_B12X_MHC_MAX_TOKENS: int = 8192
    VLLM_FLASHINFER_DSV41_SM120_B12X_WO_PROJ: bool = False
    VLLM_FLASHINFER_DSV41_SM120_B12X_WO_PROJ_MAX_TOKENS: int = 8192
    VLLM_FLASHINFER_DSV41_SM120_B12X_PCIE_RS: str = ""
    VLLM_FLASHINFER_DSV41_SM120_B12X_PCIE_RS_MAX_TOKENS: int = 1024
    VLLM_FLASHINFER_DSV41_SM120_B12X_PCIE_AG: bool = False
    VLLM_FLASHINFER_DSV41_SM120_B12X_PCIE_AG_MAX_TOKENS: int = 1024
    VLLM_FLASHINFER_DSV41_SM120_B12X_PCIE_SP: str = ""
    VLLM_FLASHINFER_DSV41_SM120_B12X_PCIE_SP_MAX_TOKENS: int = 1024
    VLLM_FLASHINFER_DSV41_SM120_B12X_EP_MOE: bool = False
    VLLM_FLASHINFER_DSV41_SM120_B12X_EP_MOE_MAX_TOKENS: int = 8192
    VLLM_FLASHINFER_DSV41_SM120_MEGA_MHC: bool = False
    VLLM_FLASHINFER_DSV41_SM120_MEGA_MHC_MIN_TOKENS: int = 0
    VLLM_FLASHINFER_DSV41_SM120_MEGA_MHC_MAX_TOKENS: int = 8192
    VLLM_FLASHINFER_DSV41_SM120_MOE_EP_KERNEL: str = "cutedsl"
    VLLM_FLASHINFER_DSV41_SM120_MOE_EP_TRANSPORT_TABLE: str = "all_gin"
    VLLM_FLASHINFER_DSV41_SM120_MOE_EP_NOSYNC_MAX_TOKENS: int = 224
    VLLM_FLASHINFER_DSV41_SM120_MOE_EP_NOSYNC_MAX_TOKENS_PER_EXPERT: int = 128
    VLLM_FLASHINFER_DSV41_SM120_MOE_EP_NOSYNC_ACTIVATION: str = "mxfp8"
    VLLM_FLASHINFER_DSV41_SM120_UNIFIED_MOE: str = ""
    VLLM_FLASHINFER_DSV41_SM120_PCIE_IPC_SP: bool = False
    VLLM_FLASHINFER_DSV41_SM120_PCIE_IPC_SP_MAX_TOKENS: int = 1024
    VLLM_DSV4_INDEXER_FAST_PATH_WITH_DECODE: bool = True
    VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN: int = 8192
    VLLM_ADAPTIVE_VERIFICATION_ONLINE_INTERVAL: int = 0
    VLLM_ADAPTIVE_VERIFICATION_ONLINE_WINDOW: int = 256
    VLLM_ADAPTIVE_VERIFICATION_ONLINE_SAMPLE_INTERVAL: int = 0
    VLLM_ADAPTIVE_VERIFICATION_PP_RELAY_LAG: int = 1
    VLLM_ADAPTIVE_VERIFICATION_FILL_PADDING: bool = False
    VLLM_ADAPTIVE_VERIFICATION_FILL_COST_RATIO: float = 0.5
    VLLM_DP_LB_TOKEN_AWARE: bool = False
    VLLM_DP_LB_SHARED_LOAD: bool = False
    VLLM_DP_LB_PREFILL_TOKENS_PER_REQUEST: int = 2048
    VLLM_DP_LB_MAX_PENDING_REQUESTS: float = 4.0
    VLLM_PREFILL_STEP_BUDGET_MS: float = 0.0
    VLLM_PREFILL_COST_FIXED_MS: float = 0.0
    VLLM_PREFILL_COST_MS_PER_TOKEN: float = 0.0
    VLLM_PREFILL_COST_MS_PER_TOKEN_CONTEXT: float = 0.0
    VLLM_PREFILL_MIN_CHUNK_TOKENS: int = 256
    VLLM_PREFILL_FILL_TARGET: bool = False
    VLLM_PREFILL_TARGET_INIT_TOKENS: int = 0
    VLLM_PREFILL_COST_FIT: bool = False
    VLLM_PREFILL_COST_FIT_INTERVAL: int = 64
    VLLM_PREFILL_COST_FIT_LOG: bool = True
    VLLM_PREFILL_TARGET_UPDATE_MS: float = 200.0
    VLLM_PREFILL_TARGET_DECODE_MS: float = 0.0
    VLLM_PREFILL_TPOT_TARGET_MS: float = 0.0
    VLLM_PREFILL_FILL_MIN_TOKENS: int = 0
    VLLM_PREFILL_COMPUTE_SHARE: str = ""
    VLLM_PREFILL_COMPUTE_HALF_LIFE: str = ""
    VLLM_PREFILL_COMPUTE_DECODE_MS: str = ""
    VLLM_DP_EAGER_PAD_TOKENS: int = 0
    VLLM_XPU_PP_MICROBATCH: bool = True
    VLLM_PP_NUM_MICROBATCHES: int = 0
    VLLM_PP_MICROBATCH_BALANCE: Literal["off", "balance", "pack"] = "off"
    VLLM_PP_PACK_MAX_SEQS: int = 0
    VLLM_PP_PACK_DECODE_STEP_PREFILL_TOKENS: int | None = None
    VLLM_PP_PACK_FREE_STEP_PREFILL_TOKENS: int | None = None
    VLLM_PP_SEND_BUFFERS: int = 0
    VLLM_PP_RECV_SIDE_STREAM: bool = False
    VLLM_PP_COPY_ENGINE_TP_GATHER: bool = False
    VLLM_PP_COPY_ENGINE_TP_GATHER_MIN_TOKENS: int = 1024
    VLLM_PP_STEP_PROFILE_INTERVAL: int = 0
    VLLM_DISTRIBUTED_USE_SPLIT_GROUP: bool = False
    VLLM_XLA_USE_SPMD: bool = False
    VLLM_WORKER_MULTIPROC_METHOD: Literal["fork", "spawn"] = "fork"
    VLLM_ASSETS_CACHE: str = os.path.join(VLLM_CACHE_ROOT, "assets")
    VLLM_ASSETS_CACHE_MODEL_CLEAN: bool = False
    VLLM_IMAGE_FETCH_TIMEOUT: int = 5
    VLLM_VIDEO_FETCH_TIMEOUT: int = 30
    VLLM_AUDIO_FETCH_TIMEOUT: int = 10
    VLLM_MEDIA_CACHE: str = ""
    VLLM_MEDIA_CACHE_MAX_SIZE_MB: int = 5120
    VLLM_MEDIA_CACHE_TTL_HOURS: float = 24
    VLLM_MEDIA_FETCH_MAX_RETRIES: int = 3
    VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB: int = 256
    VLLM_MAX_MEDIA_REQUEST_DOWNLOAD_SIZE_MB: int = 256
    VLLM_MEDIA_URL_ALLOW_REDIRECTS: bool = True
    VLLM_MEDIA_LOADING_THREAD_COUNT: int = 8
    VLLM_MAX_AUDIO_CLIP_FILESIZE_MB: int = 25
    VLLM_MAX_AUDIO_DECODE_DURATION_S: int = 600
    VLLM_MAX_AUDIO_DECODE_BYTES: int = 268_435_456
    VLLM_MAX_AUDIO_PREPROCESS_WORKERS: int = max(1, min(os.cpu_count() or 1, 2))
    VLLM_MAX_EMBED_DECODE_BYTES: int = 2_147_483_648
    VLLM_MAX_IMAGE_PIXELS: int = 178_956_970
    VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES: int = 715_827_880
    VLLM_MAX_MEDIA_PREPROCESSING_BYTES: int = 715_827_880
    VLLM_VIDEO_LOADER_BACKEND: str = "opencv"
    VLLM_MEDIA_CONNECTOR: str = "http"
    VLLM_TARGET_DEVICE: str = "cuda"
    VLLM_MAIN_CUDA_VERSION: str = "13.2"
    VLLM_FLOAT32_MATMUL_PRECISION: Literal["highest", "high", "medium"] = "highest"
    VLLM_BATCH_INVARIANT: bool = False
    VLLM_GATE_LINEAR_BATCH_INVARIANT: bool = False
    VLLM_TRITON_USE_TD: bool | None = None
    VLLM_GPU_SYNC_CHECK: Literal["warn", "error"] | None = None
    MAX_JOBS: str | None = None
    NVCC_THREADS: str | None = None
    VLLM_USE_PRECOMPILED: bool = False
    VLLM_USE_PRECOMPILED_RUST: bool = False
    VLLM_SKIP_PRECOMPILED_VERSION_SUFFIX: bool = False
    VLLM_DOCKER_BUILD_CONTEXT: bool = False
    VLLM_BUILD_COMMIT: str = "unknown"
    VLLM_BUILD_PIPELINE: str = "local"
    VLLM_BUILD_URL: str = ""
    VLLM_IMAGE_TAG: str = ""
    VLLM_KEEP_ALIVE_ON_ENGINE_DEATH: bool = False
    CMAKE_BUILD_TYPE: Literal["Debug", "Release", "RelWithDebInfo"] | None = None
    VERBOSE: bool = False
    VLLM_ALLOW_LONG_MAX_MODEL_LEN: bool = False
    VLLM_HTTP_TIMEOUT_KEEP_ALIVE: int = 5  # seconds
    VLLM_HTTP_MAX_REQUEST_BODY_SIZE: int = 32 * 1024 * 1024  # bytes
    VLLM_MAX_N_SEQUENCES: int = 16384
    VLLM_MAX_COMPLETION_PROMPTS: int = 1024
    VLLM_MAX_STOP_STRINGS: int = 4
    VLLM_MAX_STOP_TOKEN_IDS: int = 128
    VLLM_MAX_TOKENIZE_TOKENS: int | None = None
    VLLM_MAX_NUM_BAD_WORDS: int = 128
    VLLM_MAX_BAD_WORDS_TOTAL_TOKENS: int = 1024
    VLLM_PLUGINS: list[str] | None = None
    VLLM_LORA_RESOLVER_CACHE_DIR: str | None = None
    VLLM_LORA_RESOLVER_HF_REPO_LIST: str | None = None
    VLLM_USE_AOT_COMPILE: bool = False
    VLLM_USE_BYTECODE_HOOK: bool = True
    VLLM_FORCE_AOT_LOAD: bool = False
    VLLM_USE_MEGA_AOT_ARTIFACT: bool = False
    VLLM_COMPILE_ON_ONE_RANK: bool = False
    VLLM_USE_TRITON_AWQ: bool = False
    VLLM_FASTSAFETENSORS_QUEUE_SIZE: int = 0
    VLLM_TRITON_FORCE_FIRST_CONFIG: bool = False
    VLLM_TRITON_JIT_WARMUP_NUM_THREADS: int = 4
    VLLM_ALLOW_RUNTIME_LORA_UPDATING: bool = False
    VLLM_SKIP_P2P_CHECK: bool = True
    VLLM_PP_TRANSPORT: Literal["auto", "nccl", "copy_engine", "mori_io"] = "auto"
    VLLM_DISABLED_KERNELS: list[str] = []
    VLLM_USE_HW_AGNOSTIC: bool = False
    VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE: bool = True
    VLLM_GDN_DECODE_KERNEL: Literal["cuda", "triton"] = "cuda"
    VLLM_DISABLE_PYNCCL: bool = False
    VLLM_USE_OINK_OPS: bool = False
    VLLM_MXFP4_EMULATION_DEQUANT_AT_LOAD: bool = False
    VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD: bool = True
    VLLM_MXFP8_GEMM_BACKEND: str = "cutlass"
    VLLM_RESIDUAL_SP_MIN_TOKENS: int = 1024
    VLLM_ROCM_USE_AITER: bool = False
    VLLM_ROCM_USE_AITER_CUSTOM_AR: bool = True
    VLLM_ROCM_MUSE_MOE_REDUCE_DTYPE: str = "fp32"
    VLLM_ROCM_MUSE_MOE_ONLINE_QUANT: str = ""
    VLLM_ROCM_MUSE_SP_MIN_TOKENS: int = 1024
    VLLM_ROCM_USE_AITER_LINEAR: bool = True
    VLLM_ROCM_USE_AITER_LINEAR_HIPBMM: bool = False
    VLLM_ROCM_USE_AITER_MOE: bool = True
    VLLM_FP8_MOE_REQUANT: Literal["none", "mxfp4"] = "none"
    VLLM_FP8_MOE_REQUANT_ACT: Literal["a8w4", "a4w4", "a16w4"] = "a8w4"
    VLLM_ROCM_AITER_MOE_DISPATCH_POLICY: int = 0
    VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4: bool | None = None
    VLLM_ROCM_USE_AITER_MOE_SITUV2: Literal["auto", "a4w4", "a8w4", "a16w4"] = "auto"
    VLLM_ROCM_USE_AITER_RMSNORM: bool = True
    VLLM_ROCM_USE_AITER_MLA: bool = True
    VLLM_ROCM_AITER_MLA_ASM_PADDING: Literal["auto", "gluon", "asm"] = "auto"
    VLLM_ROCM_USE_AITER_MHA: bool = True
    VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA: bool = False
    VLLM_ROCM_USE_AITER_FLYDSL_SPARSE_MLA: bool = False
    VLLM_ROCM_AITER_FLYDSL_SPARSE_MLA_MIN_TOKENS: int = 160
    VLLM_ROCM_AITER_FA_CP_TOKENS_PER_ITER: int = 32 * 1024
    VLLM_ROCM_USE_AITER_TRITON_ROPE: bool = False
    VLLM_ROCM_USE_AITER_FP8BMM: bool = False
    VLLM_ROCM_USE_AITER_FP4BMM: bool = False
    VLLM_ROCM_USE_AITER_UNIFIED_ATTENTION: bool = False
    VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS: bool = False
    VLLM_ROCM_USE_AITER_TRITON_GEMM: bool = True
    VLLM_ROCM_USE_SKINNY_GEMM: bool = True
    VLLM_ROCM_FP8_PADDING: bool = True
    VLLM_ROCM_MOE_PADDING: bool = True
    VLLM_ROCM_SHUFFLE_KV_CACHE_LAYOUT: bool = False
    VLLM_ROCM_ENGRAM_HIP_VMM: bool = False
    VLLM_ROCM_PARALLEL_INDEX_TOPK: bool = False
    VLLM_ENABLE_V1_MULTIPROCESSING: bool = True
    VLLM_LOG_BATCHSIZE_INTERVAL: float = -1
    VLLM_DISABLE_COMPILE_CACHE: bool = False
    VLLM_REPLICATE_EMBED: bool = False
    VLLM_USE_LAYERNAME: bool = True
    VLLM_USE_RUST_FRONTEND: bool | None = None
    VLLM_USE_RUST_BENCH: bool = False
    VLLM_RUST_FRONTEND_PATH: str | None = "auto"
    VLLM_SERVER_DEV_MODE: bool = False
    VLLM_EXPOSE_DEPLOYMENT_INFO: bool = False
    VLLM_V1_OUTPUT_PROC_CHUNK_SIZE: int = 128
    VLLM_MLA_DISABLE: bool = False
    VLLM_RAY_PER_WORKER_GPUS: float = 1.0
    VLLM_RAY_BUNDLE_INDICES: str = ""
    VLLM_CUDART_SO_PATH: str | None = None
    VLLM_DP_RANK: int = 0
    VLLM_DP_RANK_LOCAL: int = -1
    VLLM_DP_SIZE: int = 1
    VLLM_USE_STANDALONE_COMPILE: bool = True
    VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME: bool = False
    VLLM_USE_BREAKABLE_CUDAGRAPH: bool = False
    VLLM_DP_MASTER_IP: str = "127.0.0.1"
    VLLM_DP_MASTER_PORT: int = 0
    VLLM_RANDOMIZE_DP_DUMMY_INPUTS: bool = False
    VLLM_RAY_DP_PACK_STRATEGY: Literal["strict", "fill", "span"] = "strict"
    VLLM_RAY_DP_PLACEMENT_NODE_IPS: str = ""
    VLLM_RAY_EXTRA_ENV_VAR_PREFIXES_TO_COPY: str = ""
    VLLM_RAY_EXTRA_ENV_VARS_TO_COPY: str = ""
    VLLM_MARLIN_USE_ATOMIC_ADD: bool = False
    VLLM_HUMMING_ONLINE_QUANT_CONFIG: dict[str, Any] | None = None
    VLLM_HUMMING_INPUT_QUANT_CONFIG: dict[str, Any] | None = None
    VLLM_HUMMING_USE_F16_ACCUM: bool = False
    VLLM_HUMMING_MOE_GEMM_TYPE: Literal["indexed", "grouped", "auto"] | None = None
    VLLM_B12X_MOE_FP4_FORCE_A16: bool = False
    VLLM_STRICT_QUANT_SCHEME: bool = False
    VLLM_DEEPEPLL_NVFP4_DISPATCH: bool = False
    VLLM_V1_USE_OUTLINES_CACHE: bool = False
    VLLM_TPU_USING_PATHWAYS: bool = False
    VLLM_USE_DEEP_GEMM: bool = True
    VLLM_MOE_USE_DEEP_GEMM: bool = True
    VLLM_USE_DEEP_GEMM_E8M0: bool = True
    VLLM_USE_DEEP_GEMM_TMA_ALIGNED_SCALES: bool = True
    VLLM_DCP_Q_REPLICATE: bool = False
    VLLM_USE_DIRECT_DCP_A2A: bool | None = None
    VLLM_USE_DIRECT_DCP_Q_GATHER: bool | None = None
    VLLM_USE_DIRECT_DCP_KV_GATHER: bool | None = None
    VLLM_DEEP_GEMM_WARMUP: Literal[
        "skip",
        "full",
        "relax",
    ] = "relax"
    VLLM_USE_FUSED_MOE_GROUPED_TOPK: bool = True
    VLLM_MOE_SKIP_PADDING: bool = True
    VLLM_DSV41_EXPERT_COUNTS: str = ""
    VLLM_STEP5_SHARD_SP_SHARED_EXPERT: bool = False
    VLLM_KIMI_K3_SHARD_SP_SHARED_EXPERT: bool = False
    VLLM_KIMI_K3_HYBRID_EP_MOE: bool = False
    VLLM_KIMI_K3_LOW_LATENCY_DECODE: bool = False
    VLLM_KIMI_K3_AUX_ATTN_RES_STREAM: bool = False
    VLLM_KIMI_K3_GEMM_AR: bool = True
    VLLM_ENABLE_GEMM_RS: bool = False
    VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER: bool = True
    VLLM_USE_FLASHINFER_MOE_INT4: bool = False
    VLLM_TRITON_AUTOTUNE_CACHE_DIR: str | None = None
    VLLM_TRITON_AUTOTUNE_FORCE: bool = False
    VLLM_USE_LOCALITY_DOMAINS: bool = False
    VLLM_MOE_LOCALIZE_BACKFILL: bool = False
    VLLM_FLASHINFER_CUTEDSL_MOE_LOCALIZE_MEMSET_OVERLAP: bool = True
    VLLM_FLASHINFER_CUTEDSL_MOE_LOCALIZE_FREE_FULL_WEIGHTS: bool = False
    VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR: str | None = None
    VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS: list[str] | None = None
    VLLM_FLASHINFER_ALLREDUCE_BACKEND: Literal["auto", "trtllm", "mnnvl"] = "auto"
    VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE: int = 394 * 1024 * 1024
    VLLM_FLASHINFER_MOE_A2A_LOW_PRECISION_COMBINE: bool = False
    VLLM_MOE_AG_RS_PACKED_DISPATCH: bool = False
    VLLM_MOE_AG_RS_FIXED_ORDER_COMBINE: bool = False
    VLLM_XGRAMMAR_CACHE_MB: int = 512
    VLLM_REGEX_COMPILATION_TIMEOUT_S: int = 5
    VLLM_MSGPACK_ZERO_COPY_THRESHOLD: int = 256
    VLLM_ALLOW_INSECURE_SERIALIZATION: bool = False
    VLLM_DISABLE_REQUEST_ID_RANDOMIZATION: bool = False
    VLLM_NIXL_SIDE_CHANNEL_HOST: str = "localhost"
    VLLM_NIXL_SIDE_CHANNEL_PORT: int = 5600
    VLLM_P2P_SIDE_CHANNEL_HOST: str = "localhost"
    VLLM_P2P_SIDE_CHANNEL_PORT: int = 5710
    VLLM_P2P_MAX_PEERS: int = 128
    VLLM_P2P_HANDSHAKE_TIMEOUT_S: int = 30
    VLLM_P2P_IDLE_TIMEOUT_S: int = 300
    VLLM_P2P_TRANSFER_STALL_TIMEOUT_S: float = 20.0
    VLLM_EC_SIDE_CHANNEL_HOST: str = ""
    VLLM_EC_SIDE_CHANNEL_PORT: int = 0
    VLLM_MOONCAKE_BOOTSTRAP_PORT: int = 8998
    VLLM_MOONCAKE_STORE_TIER_LOG: bool = False
    VLLM_MOONCAKE_STORE_SELECTIVE_LEASE: bool = False
    VLLM_MOONCAKE_LOAD_RECV_THREADS: int = 1
    VLLM_MOONCAKE_DISK_STAGING_USABLE_RATIO: float = 0.9
    MOONCAKE_PREFERRED_SEGMENT: str | None = None
    MOONCAKE_REQUESTER_LOCAL_HOSTNAME: str | None = None
    VLLM_MAX_TOKENS_PER_EXPERT_FP4_MOE: int = 163840
    VLLM_TOOL_PARSE_REGEX_TIMEOUT_SECONDS: int = 1
    VLLM_ENFORCE_STRICT_TOOL_CALLING: bool = True
    VLLM_BEAM_ALWAYS_CONSTRAIN_OUTPUT: bool = True
    VLLM_MQ_MAX_CHUNK_BYTES_MB: int = 16
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS: int = 300
    VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS: int = 5
    VLLM_KV_CACHE_LAYOUT: (
        Literal["LBNHC", "LBHNC", "LHBNC", "NHD", "HND", "BLHNC", "BLNHC", "BHLNC"]
        | None
    ) = None
    VLLM_SSM_CONV_STATE_LAYOUT: Literal["SD", "DS"] | None = None
    VLLM_COMPUTE_NANS_IN_LOGITS: bool = False
    VLLM_RAISE_ON_LOGIT_NANS: bool = False
    VLLM_CONFIDENTIAL_COMPUTE: str | None = None
    VLLM_ROCM_QUICK_REDUCE_QUANTIZATION: Literal[
        "FP", "INT8", "INT6", "INT4", "INT3", "NONE"
    ] = "NONE"
    VLLM_ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16: bool = True
    VLLM_ROCM_QUICK_REDUCE_MAX_SIZE_BYTES_MB: int | None = None
    VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB: int | None = None
    VLLM_ROCM_QUICK_REDUCE_QUANTIZATION_MIN_SIZE_KB: int | None = None
    VLLM_ROCM_VIT_FP8_PAD_HEAD_DIM: int = 16
    VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT: int = 480
    VLLM_MOONCAKE_CONNECTOR_TIMEOUT: float = 30.0
    VLLM_ENABLE_CUDAGRAPH_GC: bool = False
    VLLM_ALLOW_CHUNKED_LOCAL_ATTN_WITH_HYBRID_KV_CACHE: bool = True
    VLLM_ENABLE_RESPONSES_API_STORE: bool = False
    VLLM_ENABLE_COHERE_API: bool = False
    VLLM_HAS_FLASHINFER_CUBIN: bool = False
    VLLM_ROCM_FP8_MFMA_PAGE_ATTN: bool = False
    VLLM_ALLREDUCE_USE_SYMM_MEM: bool = True
    VLLM_ALLREDUCE_USE_FLASHINFER: bool = True
    VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC: bool = True
    VLLM_ALLREDUCE_USE_B12X_PCIE: bool = False
    VLLM_ALLREDUCE_B12X_PCIE_MAX_BYTES: int = 4194304
    VLLM_ALLREDUCE_USE_B12X_PCIE_DMA: bool = False
    VLLM_ALLREDUCE_B12X_PCIE_DMA_MIN_BYTES: int = 4194304
    VLLM_ALLREDUCE_B12X_PCIE_DMA_MAX_BYTES: int = 83886080
    VLLM_ALLREDUCE_B12X_PCIE_DMA_REPLAY_MAX_BYTES: int = 8388608
    VLLM_ALLREDUCE_B12X_PCIE_DMA_EAGER_MIN_BYTES: int = 0
    VLLM_ALLREDUCE_B12X_PCIE_DMA_FP8: str = ""
    VLLM_ALLREDUCE_B12X_PCIE_DMA_SIDE_STREAM_ONLY: bool = False
    VLLM_TUNED_CONFIG_FOLDER: str | None = None
    VLLM_ENABLE_STARTUP_PLAN: bool = False
    VLLM_STARTUP_TIMING_DIR: str | None = None
    VLLM_GPT_OSS_SYSTEM_TOOL_MCP_LABELS: set[str] = set()
    VLLM_USE_EXPERIMENTAL_PARSER_CONTEXT: bool = False
    VLLM_GPT_OSS_HARMONY_SYSTEM_INSTRUCTIONS: bool = False
    VLLM_SYSTEM_START_DATE: str | None = None
    VLLM_TOOL_JSON_ERROR_AUTOMATIC_RETRY: bool = False
    VLLM_CUSTOM_SCOPES_FOR_PROFILING: bool = False
    VLLM_NVTX_SCOPES_FOR_PROFILING: bool = False
    VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES: bool = True
    VLLM_OBJECT_STORAGE_SHM_BUFFER_NAME: str | None = None
    VLLM_DEEPEP_BUFFER_SIZE_MB: int = 1024
    VLLM_DEEPEP_HIGH_THROUGHPUT_FORCE_INTRA_NODE: bool = False
    VLLM_MORI_EP_V2: bool | None = None
    VLLM_MORI_DISPATCH_INTER_KERNEL_SWITCH_THRESHOLD: int = 256
    VLLM_DEEPEP_LOW_LATENCY_USE_MNNVL: bool = False
    VLLM_DEEPEP_V2_ALLOW_HYBRID_MODE: bool = True
    VLLM_DEEPEP_V2_PREFER_OVERLAP: bool = False
    VLLM_DEEPEP_V2_ALLOW_MULTIPLE_REDUCTION: bool = False
    VLLM_DBO_COMM_SMS: int = 20
    VLLM_PATTERN_MATCH_DEBUG: str | None = None
    VLLM_DEBUG_DUMP_PATH: str | None = None
    VLLM_ENABLE_INDUCTOR_MAX_AUTOTUNE: bool = True
    VLLM_ENABLE_INDUCTOR_COORDINATE_DESCENT_TUNING: bool = True
    VLLM_USE_NCCL_SYMM_MEM: bool = False
    VLLM_NCCL_INCLUDE_PATH: str | None = None
    VLLM_GC_DEBUG: str = ""
    VLLM_DEBUG_WORKSPACE: bool = False
    VLLM_DISABLE_SHARED_EXPERTS_STREAM: bool = False
    VLLM_DISABLE_DSV4_MEGAMOE_SHARED_EXPERT_FUSION: bool = False
    VLLM_SKINNY_GEMM_MAX_WEIGHT_BYTES: int = 0
    VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD: int = 256
    VLLM_SHARED_EXPERTS_STREAM_DECODE_TOKEN_THRESHOLD: int = 256
    VLLM_MULTI_STREAM_GEMM_TOKEN_THRESHOLD: int = 1024
    VLLM_DSV41_EARLY_PDL_TRIGGER: bool = False
    VLLM_DSV41_INDEXER_Q_OVERLAP: bool = False
    VLLM_DSV41_ENGRAM_KV_LOOKAHEAD: int = 0
    VLLM_DSV41_DP_SEQUENCE_PARALLEL: bool = True
    VLLM_DSV41_CHUNKED_AR_TOKENS: int = 0
    VLLM_DSV41_CHUNKED_AR_CHUNKS: int = 2
    VLLM_DSV41_CHUNKED_AR_STREAM_PRIORITY: int = 0
    VLLM_DSV41_CHUNKED_AR_MOE_SPLIT: str = ""
    VLLM_DSV41_CHUNKED_AR_WO_B_SPLIT: str = ""
    VLLM_DSV41_CHUNKED_AR_DP_PIPELINE: bool = False
    VLLM_B12X_PCIE_LOG_REJECTS: bool = False
    VLLM_COHERE2_ATTN_MOE_DUAL_STREAM_TOKEN_THRESHOLD: int = 256
    VLLM_COMPILE_CACHE_SAVE_FORMAT: Literal["binary", "unpacked"] = "binary"
    VLLM_LOG_MODEL_INSPECTION: bool = False
    VLLM_DEBUG_MFU_METRICS: bool = False
    VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY: bool = False
    VLLM_WEIGHT_OFFLOADING_DISABLE_UVA: bool = False
    VLLM_RELOAD_MODE: Literal["auto", "layerwise", "direct"] = "auto"
    VLLM_KV_OFFLOAD_MAX_BATCH_DESCRIPTORS: int = 0
    VLLM_WSL2_ENABLE_PIN_MEMORY: bool = False
    VLLM_DISABLE_LOG_LOGO: bool = False
    VLLM_ENABLE_CUDA_COMPATIBILITY: bool = False
    VLLM_CUDA_COMPATIBILITY_PATH: str | None = None
    VLLM_SKIP_MODEL_NAME_VALIDATION: bool = False
    """If set, vLLM will skip model name validation in API requests.
    This allows any model name to be accepted in the 'model' field of requests,
    making the server model-name agnostic. Useful for proxy/gateway scenarios."""
    VLLM_ELASTIC_EP_SCALE_UP_LAUNCH: bool = False
    VLLM_ELASTIC_EP_DRAIN_REQUESTS: bool = False
    VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS: bool = True
    VLLM_XPU_SUPPORT_FP8_QUERY: bool | None = None
    VLLM_XPU_USE_SAMPLER_KERNEL: bool = True
    VLLM_XPU_INC_WNA16_BACKEND: Literal["auto", "ark", "w4a16", "w4a8"] = "auto"
    VLLM_GPU_NIC_PCIE_MAPPING: str = ""
    VLLM_NIC_SELECTION_VARS: str = ""
    VLLM_ENABLE_HPC_OPS: bool = False
    VLLM_REQUEST_BODY_LOG_LEVEL: str = "DEBUG"
    VLLM_TEST_FORCE_LOAD_FORMAT: str = "dummy"
    VLLM_MOE_ROUTING_SIMULATION_STRATEGY: str = ""
    VLLM_PROCESS_NAME_PREFIX: str = "VLLM"
    VLLM_USE_SIMPLE_KV_OFFLOAD: bool = False
    VLLM_USE_SPINLOOP_EXT: bool = False
    VLLM_SKIP_VERSION_SUFFIX: bool = False


def get_default_cache_root():
    return os.getenv(
        "XDG_CACHE_HOME",
        os.path.join(os.path.expanduser("~"), ".cache"),
    )


def get_default_config_root():
    return os.getenv(
        "XDG_CONFIG_HOME",
        os.path.join(os.path.expanduser("~"), ".config"),
    )


def maybe_convert_int(value: str | None) -> int | None:
    if value is None:
        return None
    return int(value)


def maybe_convert_bool(value: str | None) -> bool | None:
    if value is None:
        return None
    return bool(int(value))


def maybe_convert_json_str_or_file(value: str | None) -> dict[str, Any] | None:
    if value is None:
        return None
    if os.path.exists(value):
        with open(value) as f:
            return json.load(f)
    return json.loads(value)


def disable_compile_cache() -> bool:
    return bool(int(os.getenv("VLLM_DISABLE_COMPILE_CACHE", "0")))


def use_aot_compile() -> bool:
    default_value = "0" if disable_compile_cache() else "1"

    return os.environ.get("VLLM_USE_AOT_COMPILE", default_value) == "1"


def use_mega_aot_artifact():
    default_value = "1" if use_aot_compile() else "0"

    return os.environ.get("VLLM_USE_MEGA_AOT_ARTIFACT", default_value) == "1"


def compile_on_one_rank() -> bool:
    from vllm.platforms import current_platform
    from vllm.utils.torch_utils import is_torch_equal_or_newer

    if not is_torch_equal_or_newer("2.14.0.dev"):
        return False
    # Inductor implements the mode for CUDA/ROCm and XPU only.
    if not (current_platform.is_cuda_alike() or current_platform.is_xpu()):
        return False
    return os.environ.get("VLLM_COMPILE_ON_ONE_RANK", "0") == "1"


def _pp_microbatch_balance() -> str:
    """VLLM_PP_MICROBATCH_BALANCE: off, balance or pack ("0" and "1" are the
    older spellings of off and balance)."""
    value = os.getenv("VLLM_PP_MICROBATCH_BALANCE", "off")
    mode = {"0": "off", "1": "balance"}.get(value, value)
    if mode not in ("off", "balance", "pack"):
        raise ValueError(
            f"Invalid value '{value}' for VLLM_PP_MICROBATCH_BALANCE. "
            "Valid options: off, balance, pack (or 0, 1)."
        )
    return mode


def env_with_choices(
    env_name: str,
    default: str | None,
    choices: list[str] | Callable[[], list[str]],
    case_sensitive: bool = True,
) -> Callable[[], str | None]:
    """Create a lambda that validates environment variable against allowed choices.

    Args:
        env_name: Name of the environment variable
        default: Default value if not set (can be None)
        choices: List of valid string options or callable that returns list
        case_sensitive: Whether validation should be case sensitive

    Returns:
        Lambda function for environment_variables dict

    """

    def _get_validated_env() -> str | None:
        value = os.getenv(env_name)
        if value is None:
            return default

        # Resolve choices if it's a callable (for lazy loading)
        actual_choices = choices() if callable(choices) else choices

        if not case_sensitive:
            check_value = value.lower()
            check_choices = [choice.lower() for choice in actual_choices]
        else:
            check_value = value
            check_choices = actual_choices

        if check_value not in check_choices:
            raise ValueError(
                f"Invalid value '{value}' for {env_name}. "
                f"Valid options: {actual_choices}."
            )

        return value

    return _get_validated_env


def env_list_with_choices(
    env_name: str,
    default: list[str],
    choices: list[str] | Callable[[], list[str]],
    case_sensitive: bool = True,
) -> Callable[[], list[str]]:
    """Create a lambda that validates environment variable
    containing comma-separated values against allowed choices

    Args:
        env_name: Name of the environment variable
        default: Default list of values if not set
        choices: List of valid string options or callable that returns list
        case_sensitive: Whether validation should be case sensitive

    Returns:
        Lambda function for environment_variables
        dict that returns list of strings

    """

    def _get_validated_env_list() -> list[str]:
        value = os.getenv(env_name)
        if value is None:
            return default

        # Split comma-separated values and strip whitespace
        values = [v.strip() for v in value.split(",") if v.strip()]

        if not values:
            return default

        # Resolve choices if it's a callable (for lazy loading)
        actual_choices = choices() if callable(choices) else choices

        # Validate each value
        for val in values:
            if not case_sensitive:
                check_value = val.lower()
                check_choices = [choice.lower() for choice in actual_choices]
            else:
                check_value = val
                check_choices = actual_choices

            if check_value not in check_choices:
                raise ValueError(
                    f"Invalid value '{val}' in {env_name}. "
                    f"Valid options: {actual_choices}."
                )

        return values

    return _get_validated_env_list


def env_set_with_choices(
    env_name: str,
    default: list[str],
    choices: list[str] | Callable[[], list[str]],
    case_sensitive: bool = True,
) -> Callable[[], set[str]]:
    """Creates a lambda which that validates environment variable
    containing comma-separated values against allowed choices which
    returns choices as a set.
    """

    def _get_validated_env_set() -> set[str]:
        return set(env_list_with_choices(env_name, default, choices, case_sensitive)())

    return _get_validated_env_set


def get_vllm_port() -> int | None:
    """Get the port from VLLM_PORT environment variable.

    Returns:
        The port number as an integer if VLLM_PORT is set, None otherwise.

    Raises:
        ValueError: If VLLM_PORT is a URI, suggest k8s service discovery issue.

    """
    if "VLLM_PORT" not in os.environ:
        return None

    port = os.getenv("VLLM_PORT", "0")

    try:
        return int(port)
    except ValueError as err:
        from urllib3.util import parse_url

        parsed = parse_url(port)
        if parsed.scheme:
            raise ValueError(
                f"VLLM_PORT '{port}' appears to be a URI. "
                "This may be caused by a Kubernetes service discovery issue,"
                "check the warning in: https://docs.vllm.ai/en/latest/configuration/env_vars.html"
            ) from None
        raise ValueError(f"VLLM_PORT '{port}' must be a valid integer") from err


# The start-* and end* here are used by the documentation generator
# to extract the used env vars.

# --8<-- [start:env-vars-definition]

logger = logging.getLogger(__name__)


def _use_rust_frontend() -> bool | None:
    """VLLM_USE_RUST_FRONTEND: True or False when forced, None for "auto"."""
    value = os.getenv("VLLM_USE_RUST_FRONTEND", "auto")
    if value.strip().lower() == "auto":
        return None
    return bool(int(value))


def _resolve_rust_cli_path() -> str | None:
    """Resolve the vllm-rs binary path.

    Returns None unless VLLM_USE_RUST_FRONTEND (1 or auto) or VLLM_USE_RUST_BENCH
    is enabled. When enabled, resolves VLLM_RUST_FRONTEND_PATH ("auto" by
    default) to the actual binary path, or None if discovery finds no binary,
    rather than an error, since `enable_envs_cache` evaluates it in every
    process; each consumer that needs the binary reports its absence.
    """
    use_rust = _use_rust_frontend() is not False or bool(
        int(os.environ.get("VLLM_USE_RUST_BENCH", "0"))
    )
    raw = os.environ.get("VLLM_RUST_FRONTEND_PATH", "auto")

    if not use_rust:
        if os.environ.get("VLLM_RUST_FRONTEND_PATH") is not None:
            logger.warning(
                "VLLM_RUST_FRONTEND_PATH is set without enabling "
                "VLLM_USE_RUST_FRONTEND or VLLM_USE_RUST_BENCH. "
                "Set one of them to 1 to use the vllm-rs binary."
            )
        return None

    if raw.lower() in ("auto", "1", "true"):
        pkg_dir = os.path.dirname(os.path.abspath(__file__))
        candidate = os.path.join(pkg_dir, "vllm-rs")
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
        return None
    return raw


# Environment variables that were removed, mapped to a migration hint. Setting
# one is an error rather than an "unknown variable" warning.
removed_environment_variables: dict[str, str] = {
    "VLLM_MARLIN_INPUT_DTYPE": (
        "Marlin no longer supports 8-bit activations. Use "
        "`--quantization humming` and set the activation dtype with "
        'VLLM_HUMMING_INPUT_QUANT_CONFIG, e.g. \'{"dtype":"int8"}\'.'
    ),
}

environment_variables: dict[str, Callable[[], Any]] = {
    # ================== Installation Time Env Vars ==================
    # Target device of vLLM, supporting [cuda (by default),
    # rocm, cpu]
    "VLLM_TARGET_DEVICE": lambda: os.getenv("VLLM_TARGET_DEVICE", "cuda").lower(),
    # Main CUDA version of vLLM. This follows PyTorch but can be overridden.
    "VLLM_MAIN_CUDA_VERSION": lambda: (
        os.getenv("VLLM_MAIN_CUDA_VERSION", "").lower() or "13.2"
    ),
    # Controls PyTorch float32 matmul precision mode within vLLM workers.
    # Valid options mirror torch.set_float32_matmul_precision
    "VLLM_FLOAT32_MATMUL_PRECISION": env_with_choices(
        "VLLM_FLOAT32_MATMUL_PRECISION",
        "highest",
        ["highest", "high", "medium"],
        case_sensitive=False,
    ),
    # Enable batch-invariant mode: deterministic results regardless of
    # batch composition. Requires NVIDIA GPU with compute capability >= 9.0.
    "VLLM_BATCH_INVARIANT": lambda: bool(int(os.getenv("VLLM_BATCH_INVARIANT", "0"))),
    # Route the gate's bf16->fp32 router GEMM through the batch-invariant
    # Triton persistent kernel instead of cuBLAS, whose algorithm depends on
    # M. Unlike VLLM_BATCH_INVARIANT this leaves the rest of the stack alone.
    # Only the cuBLAS tier is rerouted (bf16 weight, fp32 logits, no bias), so
    # it applies where no specialized router GEMM is used, e.g. SM120; on SM90
    # and SM100 the specialized tiers still run and this has no effect.
    "VLLM_GATE_LINEAR_BATCH_INVARIANT": lambda: bool(
        int(os.getenv("VLLM_GATE_LINEAR_BATCH_INVARIANT", "0"))
    ),
    "VLLM_REPLICATE_EMBED": lambda: (
        os.getenv("VLLM_REPLICATE_EMBED", "0").strip().lower() in ("1", "true")
    ),
    # Use tensor descriptors (TD) for loads/stores in Triton kernels that
    # have a TD path: unified attention (`triton_attn` backend), the fused
    # MoE kernels (`fused_moe_kernel` for unquantized weights,
    # `fused_moe_kernel_gptq_awq` for grouped int4_w4a16 weights, batched
    # MoE), the compressed-tensors `triton_scaled_mm` and the Mamba2 SSD
    # prefill kernels (`_chunk_scan_fwd_kernel`, `_chunk_state_fwd_kernel`).
    # Enables HW 2D block reads on Intel XPU; the non-TD branch is
    # dead-code-eliminated at Triton compile time so other platforms see no
    # overhead.
    # Tri-state override: unset (default) auto-enables TD on XPU only;
    # ``1`` forces TD on (on CUDA the MoE TD paths need sm100+; the int4
    # WNA16 MoE kernel stays on the pointer path below sm100 and for shapes
    # its TD path does not cover); ``0`` forces TD off.  Useful for A/B
    # benchmarking the TD path.
    "VLLM_TRITON_USE_TD": lambda: {"1": True, "0": False}.get(
        os.getenv("VLLM_TRITON_USE_TD", "").strip()
    ),
    # If set, enable GPU<->CPU synchronization checking around the worker's
    # `execute_model` and `sample_tokens` calls, via PyTorch's sync debug mode
    # plus wrappers flagging `non_blocking` CPU<->CUDA copies that silently
    # block the host (CPU tensors that are not pinned or not densely laid out).
    # Valid values are "warn" (warn on each sync) or "error" (raise on sync).
    # Unset disables the check. See `torch.cuda.set_sync_debug_mode`.
    "VLLM_GPU_SYNC_CHECK": env_with_choices(
        "VLLM_GPU_SYNC_CHECK", None, ["warn", "error"]
    ),
    # Maximum number of compilation jobs to run in parallel.
    # By default this is the number of CPUs
    "MAX_JOBS": lambda: os.getenv("MAX_JOBS", None),
    # Number of threads to use for nvcc
    # By default this is 1.
    # If set, `MAX_JOBS` will be reduced to avoid oversubscribing the CPU.
    "NVCC_THREADS": lambda: os.getenv("NVCC_THREADS", None),
    # If set, vllm will use precompiled native binaries (*.so and vllm-rs).
    "VLLM_USE_PRECOMPILED": lambda: (
        os.environ.get("VLLM_USE_PRECOMPILED", "").strip().lower() in ("1", "true")
        or bool(os.environ.get("VLLM_PRECOMPILED_WHEEL_LOCATION"))
    ),
    # If set, vllm will use the precompiled Rust frontend binary (vllm-rs).
    "VLLM_USE_PRECOMPILED_RUST": lambda: (
        os.environ.get("VLLM_USE_PRECOMPILED_RUST", "").strip().lower() in ("1", "true")
    ),
    # If set, skip adding +precompiled suffix to version string
    "VLLM_SKIP_PRECOMPILED_VERSION_SUFFIX": lambda: bool(
        int(os.environ.get("VLLM_SKIP_PRECOMPILED_VERSION_SUFFIX", "0"))
    ),
    # Used to mark that setup.py is running in a Docker build context,
    # in order to force the use of precompiled binaries.
    "VLLM_DOCKER_BUILD_CONTEXT": lambda: (
        os.environ.get("VLLM_DOCKER_BUILD_CONTEXT", "").strip().lower() in ("1", "true")
    ),
    # Build provenance metadata embedded in official vllm-openai images.
    # Set via Docker ENV at image build time; informational only.
    "VLLM_BUILD_COMMIT": lambda: os.environ.get("VLLM_BUILD_COMMIT", "unknown"),
    "VLLM_BUILD_PIPELINE": lambda: os.environ.get("VLLM_BUILD_PIPELINE", "local"),
    "VLLM_BUILD_URL": lambda: os.environ.get("VLLM_BUILD_URL", ""),
    "VLLM_IMAGE_TAG": lambda: os.environ.get("VLLM_IMAGE_TAG", ""),
    # CMake build type
    # If not set, defaults to "Debug" or "RelWithDebInfo"
    # Available options: "Debug", "Release", "RelWithDebInfo"
    "CMAKE_BUILD_TYPE": env_with_choices(
        "CMAKE_BUILD_TYPE", None, ["Debug", "Release", "RelWithDebInfo"]
    ),
    # If set, vllm will print verbose logs during installation
    "VERBOSE": lambda: bool(int(os.getenv("VERBOSE", "0"))),
    # Root directory for vLLM configuration files
    # Defaults to `~/.config/vllm` unless `XDG_CONFIG_HOME` is set
    # Note that this not only affects how vllm finds its configuration files
    # during runtime, but also affects how vllm installs its configuration
    # files during **installation**.
    "VLLM_CONFIG_ROOT": lambda: os.path.expanduser(
        os.getenv(
            "VLLM_CONFIG_ROOT",
            os.path.join(get_default_config_root(), "vllm"),
        )
    ),
    # ================== Runtime Env Vars ==================
    # Root directory for vLLM cache files
    # Defaults to `~/.cache/vllm` unless `XDG_CACHE_HOME` is set
    "VLLM_CACHE_ROOT": lambda: os.path.expanduser(
        os.getenv(
            "VLLM_CACHE_ROOT",
            os.path.join(get_default_cache_root(), "vllm"),
        )
    ),
    # used in distributed environment to determine the ip address
    # of the current node, when the node has multiple network interfaces.
    # If you are using multi-node inference, you should set this differently
    # on each node.
    "VLLM_HOST_IP": lambda: os.getenv("VLLM_HOST_IP", ""),
    # used in distributed environment to manually set the communication port
    # Note: if VLLM_PORT is set, and some code asks for multiple ports, the
    # VLLM_PORT will be used as the first port, and the rest will be generated
    # by incrementing the VLLM_PORT value.
    "VLLM_PORT": get_vllm_port,
    # path used for ipc when the frontend api server is running in
    # multi-processing mode to communicate with the backend engine process.
    "VLLM_RPC_BASE_PATH": lambda: os.getenv(
        "VLLM_RPC_BASE_PATH", tempfile.gettempdir()
    ),
    # If true, will load models from ModelScope instead of Hugging Face Hub.
    "VLLM_USE_MODELSCOPE": lambda: (
        os.environ.get("VLLM_USE_MODELSCOPE", "False").strip().lower() in ("1", "true")
    ),
    # If true, replace the Rust BPE backend that powers HF fast tokenizers
    # with the `fastokens` (https://github.com/crusoecloud/fastokens) shim.
    # Applies to any tokenizer mode that loads an HF fast tokenizer
    # (`hf`, `deepseek_v32`, `deepseek_v4`, …). The `fastokens`
    # Python package (>= 0.3.6) must be installed.
    "VLLM_USE_FASTOKENS": lambda: bool(int(os.getenv("VLLM_USE_FASTOKENS", "0"))),
    # Interval in seconds to log a warning message when the ring buffer is full
    "VLLM_RINGBUFFER_WARNING_INTERVAL": lambda: int(
        os.environ.get("VLLM_RINGBUFFER_WARNING_INTERVAL", "60")
    ),
    # path to cudatoolkit home directory, under which should be bin, include,
    # and lib directories.
    "CUDA_HOME": lambda: os.environ.get("CUDA_HOME", None),
    # Path to the NCCL library file. It is needed because nccl>=2.19 brought
    # by PyTorch contains a bug: https://github.com/NVIDIA/nccl/issues/1234
    "VLLM_NCCL_SO_PATH": lambda: os.environ.get("VLLM_NCCL_SO_PATH", None),
    # when `VLLM_NCCL_SO_PATH` is not set, vllm will try to find the nccl
    # library file in the locations specified by `LD_LIBRARY_PATH`
    "LD_LIBRARY_PATH": lambda: os.environ.get("LD_LIBRARY_PATH", None),
    # flag to control the chunk size (in MB) for sleeping memory allocations under ROCm
    "VLLM_ROCM_SLEEP_MEM_CHUNK_SIZE": lambda: int(
        os.environ.get("VLLM_ROCM_SLEEP_MEM_CHUNK_SIZE", "256")
    ),
    # Feature flag to enable/disable Inductor standalone compile.
    "VLLM_USE_STANDALONE_COMPILE": lambda: (
        os.environ.get("VLLM_USE_STANDALONE_COMPILE", "1") == "1"
    ),
    # Experimental: set to 1 to warm up only the largest MRV2 CUDA graph
    # in each capture regime. Defaults to warming up every capture size.
    "VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME": lambda: (
        os.environ.get("VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME", "0") == "1"
    ),
    # Experimental: breakable cudagraph does not rely on torch.compile
    "VLLM_USE_BREAKABLE_CUDAGRAPH": lambda: (
        os.environ.get("VLLM_USE_BREAKABLE_CUDAGRAPH", "0") == "1"
    ),
    # Debug pattern matching inside custom passes.
    # Should be set to the fx.Node name (e.g. 'getitem_34' or 'scaled_mm_3').
    "VLLM_PATTERN_MATCH_DEBUG": lambda: os.environ.get(
        "VLLM_PATTERN_MATCH_DEBUG", None
    ),
    # Dump fx graphs to the given directory.
    # It will override CompilationConfig.debug_dump_path if set.
    "VLLM_DEBUG_DUMP_PATH": lambda: os.environ.get("VLLM_DEBUG_DUMP_PATH", None),
    # Feature flag to enable/disable AOT compilation. This will ensure
    # compilation is done in warmup phase and the compilation will be
    # reused in subsequent calls.
    "VLLM_USE_AOT_COMPILE": use_aot_compile,
    # Feature flag to enable/disable bytecode in
    # TorchCompileWithNoGuardsWrapper.
    "VLLM_USE_BYTECODE_HOOK": lambda: bool(
        int(os.environ.get("VLLM_USE_BYTECODE_HOOK", "1"))
    ),
    # Force vllm to always load AOT compiled models from disk. Failure
    # to load will result in a hard error when this is enabled.
    # Will be ignored when VLLM_USE_AOT_COMPILE is disabled.
    "VLLM_FORCE_AOT_LOAD": lambda: os.environ.get("VLLM_FORCE_AOT_LOAD", "0") == "1",
    # Enable loading compiled models directly from cached standalone compile artifacts
    # without re-splitting graph modules. This reduces overhead during model
    # loading by using reconstruct_serializable_fn_from_mega_artifact.
    "VLLM_USE_MEGA_AOT_ARTIFACT": use_mega_aot_artifact,
    # Compile with torch's compile-on-one-rank mode, which resolves the device
    # at run time instead of baking the compile-time index into the cached
    # code, so a compile cache can be reused on any device index (e.g. across
    # --device-ids). Off by default. Requires torch >= 2.14 on CUDA/ROCm or
    # XPU; not yet compatible with use_inductor_graph_partition or
    # debug_dump_path.
    "VLLM_COMPILE_ON_ONE_RANK": compile_on_one_rank,
    # local rank of the process in the distributed setting, used to determine
    # the GPU device id
    "LOCAL_RANK": lambda: int(os.environ.get("LOCAL_RANK", "0")),
    # used to control the visible devices in the distributed setting
    "CUDA_VISIBLE_DEVICES": lambda: os.environ.get("CUDA_VISIBLE_DEVICES", None),
    # Timeout in seconds for waiting for engine cores to become ready
    # during startup. When unset, engine startup has no deadline, and the
    # other waits that read it use 600 seconds.
    "VLLM_ENGINE_READY_TIMEOUT_S": lambda: int(
        os.environ.get("VLLM_ENGINE_READY_TIMEOUT_S", "600")
    ),
    # Maximum wall-clock seconds allowed for a single chat template render.
    # Set to 0 to disable the timeout.
    "VLLM_CHAT_TEMPLATE_RENDER_TIMEOUT": lambda: float(
        os.environ.get("VLLM_CHAT_TEMPLATE_RENDER_TIMEOUT", "30")
    ),
    # Maximum wall-clock seconds for Python pooling API preprocessing, including
    # time waiting for preprocessing workers. An expired request receives HTTP
    # 500 before model execution. A running worker can finish after the deadline.
    # Synchronous IOProcessor plugin hooks finish before the deadline is checked.
    # Non-positive values disable the timeout (default: 0).
    "VLLM_POOLING_PREPROCESSING_TIMEOUT_S": lambda: float(
        os.environ.get("VLLM_POOLING_PREPROCESSING_TIMEOUT_S", "0")
    ),
    # Maximum template instructions (MiniJinja fuel) for rendering a
    # request-supplied chat template (--trust-request-chat-template) in the
    # Rust frontend; the server's own template has no limit. Set to 0 to
    # disable the limit.
    "VLLM_CHAT_TEMPLATE_FUEL": lambda: int(
        os.environ.get("VLLM_CHAT_TEMPLATE_FUEL", "500000")
    ),
    # API key for vLLM API server
    "VLLM_API_KEY": lambda: os.environ.get("VLLM_API_KEY", None),
    # Whether to log responses from API Server for debugging
    "VLLM_DEBUG_LOG_API_SERVER_RESPONSE": lambda: (
        os.environ.get("VLLM_DEBUG_LOG_API_SERVER_RESPONSE", "False").lower() == "true"
    ),
    # S3 access information, used for tensorizer to load model from S3
    "S3_ACCESS_KEY_ID": lambda: os.environ.get("S3_ACCESS_KEY_ID", None),
    "S3_SECRET_ACCESS_KEY": lambda: os.environ.get("S3_SECRET_ACCESS_KEY", None),
    "S3_ENDPOINT_URL": lambda: os.environ.get("S3_ENDPOINT_URL", None),
    # Azure Blob connection string. Takes precedence over account-based settings.
    "AZURE_STORAGE_CONNECTION_STRING": lambda: os.getenv(
        "AZURE_STORAGE_CONNECTION_STRING"
    ),
    # Azure Blob storage account name, used when there is no connection string.
    "AZURE_STORAGE_ACCOUNT_NAME": lambda: os.getenv("AZURE_STORAGE_ACCOUNT_NAME"),
    # Azure Blob endpoint suffix for the storage account.
    "AZURE_STORAGE_ENDPOINT_SUFFIX": lambda: os.getenv(
        "AZURE_STORAGE_ENDPOINT_SUFFIX", "blob.core.windows.net"
    ),
    # Azure Blob SAS token, preferred over the account key when set.
    "AZURE_STORAGE_SAS_TOKEN": lambda: os.getenv("AZURE_STORAGE_SAS_TOKEN"),
    # Azure Blob account key. Falls back to DefaultAzureCredential when unset
    # and no SAS token is provided.
    "AZURE_STORAGE_ACCOUNT_KEY": lambda: os.getenv("AZURE_STORAGE_ACCOUNT_KEY"),
    # Usage stats collection
    "VLLM_USAGE_STATS_SERVER": lambda: os.environ.get(
        "VLLM_USAGE_STATS_SERVER", "https://stats.vllm.ai"
    ),
    "VLLM_NO_USAGE_STATS": lambda: os.environ.get("VLLM_NO_USAGE_STATS", "0") == "1",
    "VLLM_DO_NOT_TRACK": lambda: (
        (
            os.environ.get("VLLM_DO_NOT_TRACK", None)
            or os.environ.get("DO_NOT_TRACK", None)
            or "0"
        )
        == "1"
    ),
    "VLLM_USAGE_SOURCE": lambda: os.environ.get("VLLM_USAGE_SOURCE", "production"),
    # Logging configuration
    # If set to 0, vllm will not configure logging
    # If set to 1, vllm will configure logging using the default configuration
    #    or the configuration file specified by VLLM_LOGGING_CONFIG_PATH
    "VLLM_CONFIGURE_LOGGING": lambda: bool(
        int(os.getenv("VLLM_CONFIGURE_LOGGING", "1"))
    ),
    "VLLM_LOGGING_CONFIG_PATH": lambda: os.getenv("VLLM_LOGGING_CONFIG_PATH"),
    # this is used for configuring the default logging level
    "VLLM_LOGGING_LEVEL": lambda: os.getenv("VLLM_LOGGING_LEVEL", "INFO").upper(),
    # this is used for configuring the default logging stream
    "VLLM_LOGGING_STREAM": lambda: os.getenv("VLLM_LOGGING_STREAM", "ext://sys.stdout"),
    # if set, VLLM_LOGGING_PREFIX will be prepended to all log messages
    "VLLM_LOGGING_PREFIX": lambda: os.getenv("VLLM_LOGGING_PREFIX", ""),
    # Controls colored logging output. Options: "auto" (default, colors when terminal),
    # "1" (always use colors), "0" (never use colors)
    "VLLM_LOGGING_COLOR": lambda: os.getenv("VLLM_LOGGING_COLOR", "auto"),
    # Standard unix flag for disabling ANSI color codes
    "NO_COLOR": lambda: os.getenv("NO_COLOR", "0") != "0",
    # De-facto standard flag for forcing ANSI color codes (e.g. non-tty case)
    "FORCE_COLOR": lambda: os.getenv("FORCE_COLOR", "0") != "0",
    # If set, vllm will log stats at this interval in seconds
    # If not set, vllm will log stats every 10 seconds.
    "VLLM_LOG_STATS_INTERVAL": lambda: (
        val
        if (val := float(os.getenv("VLLM_LOG_STATS_INTERVAL", "10."))) > 0.0
        else 10.0
    ),
    # Trace function calls
    # If set to 1, vllm will trace function calls
    # Useful for debugging
    "VLLM_TRACE_FUNCTION": lambda: int(os.getenv("VLLM_TRACE_FUNCTION", "0")),
    # Whether to use the FlashInfer top-k / top-p sampler on CUDA. Enabled
    # by default when the hardware supports it — set to 0 to opt out
    # explicitly, which forces the PyTorch-native (Triton for bs>=8) path.
    "VLLM_USE_FLASHINFER_SAMPLER": lambda: (
        bool(int(os.environ["VLLM_USE_FLASHINFER_SAMPLER"]))
        if "VLLM_USE_FLASHINFER_SAMPLER" in os.environ
        else True
    ),
    # Batch-sharded sampling: use PyNCCL all-gather with int32-packed buffers
    # for sampler outputs and logprobs (fusing the two logprobs gathers), and
    # redistribute logits by all-gather instead of NCCL all-to-all. Off by
    # default for A/B comparison.
    "VLLM_BATCH_SHARDED_COMM_OPT": lambda: bool(
        int(os.getenv("VLLM_BATCH_SHARDED_COMM_OPT", "0"))
    ),
    # Each TP rank samples and verifies over its own vocabulary shard and
    # exchanges a few values per row instead of the logits. Replaces
    # batch-sharded sampling where it applies. Off by default.
    "VLLM_VOCAB_SHARDED_SAMPLING": lambda: bool(
        int(os.getenv("VLLM_VOCAB_SHARDED_SAMPLING", "0"))
    ),
    # Vocabulary-sharded sampling: combine local blocks before the TP gather,
    # fuse temperature into the shard kernels and fuse the Markov bias add
    # into the shard Gumbel kernel. Off by default for A/B comparison.
    "VLLM_VOCAB_SHARDED_SAMPLING_OPT": lambda: bool(
        int(os.getenv("VLLM_VOCAB_SHARDED_SAMPLING_OPT", "0"))
    ),
    # Comma-separated layer counts in pipeline order, one per stage.
    # For example, "5,6,7,4" splits 22 layers across four stages.
    # Counts must be nonnegative and sum to the model's layer count.
    # Ignored when the pipeline parallel size is 1.
    "VLLM_PP_LAYER_PARTITION": lambda: os.getenv("VLLM_PP_LAYER_PARTITION", None),
    # (CPU backend only) CPU key-value cache space.
    # default is None and will be set as 4 GB
    "VLLM_CPU_KVCACHE_SPACE": lambda: (
        int(os.getenv("VLLM_CPU_KVCACHE_SPACE", "0"))
        if "VLLM_CPU_KVCACHE_SPACE" in os.environ
        else None
    ),
    # (CPU backend only) CPU core ids bound by OpenMP threads, e.g., "0-31",
    # "0,1,2", "0-31,33". CPU cores of different ranks are separated by '|'.
    "VLLM_CPU_OMP_THREADS_BIND": lambda: os.getenv("VLLM_CPU_OMP_THREADS_BIND", "auto"),
    # (CPU backend only) CPU cores not used by OMP threads .
    # Those CPU cores will not be used by OMP threads of a rank.
    "VLLM_CPU_NUM_OF_RESERVED_CPU": lambda: (
        int(os.getenv("VLLM_CPU_NUM_OF_RESERVED_CPU", "0"))
        if "VLLM_CPU_NUM_OF_RESERVED_CPU" in os.environ
        else None
    ),
    # (CPU backend only) whether vLLM is running in a CI environment.
    "VLLM_CPU_CI_ENV": lambda: bool(int(os.getenv("VLLM_CPU_CI_ENV", "0"))),
    # (CPU backend only) whether to enable attention spilt KV.
    "VLLM_CPU_ATTN_SPLIT_KV": lambda: bool(
        int(os.getenv("VLLM_CPU_ATTN_SPLIT_KV", "1"))
    ),
    # (Zen CPU backend) eagerly prepack weights into ZenDNN blocked layout
    # at model load time. Eliminates per-inference layout conversion overhead.
    "VLLM_ZENTORCH_WEIGHT_PREPACK": lambda: bool(
        int(os.getenv("VLLM_ZENTORCH_WEIGHT_PREPACK", "1"))
    ),
    # (CPU backend only) whether to use SGLang INT4 W4A8 kernels for AWQ, and on
    # Zen CPUs zentorch DA8W4 kernels for int4, and DA8W8 for grouped int8 MoE.
    "VLLM_CPU_INT4_W4A8": lambda: bool(int(os.getenv("VLLM_CPU_INT4_W4A8", "1"))),
    # Using a flag to control microbatch on XPU device, users on XPU device can
    # decide to disable it when they needed.
    "VLLM_XPU_PP_MICROBATCH": lambda: bool(
        int(os.getenv("VLLM_XPU_PP_MICROBATCH", "1"))
    ),
    # V2 runner + PP + async scheduling: decode microbatches M. Each request
    # decodes every M steps, the sampled-token ring is M deep and M + 1 batches
    # are in flight. 0 (default) is pipeline_parallel_size; larger values fill
    # a pipeline whose round trip through the stages exceeds one microbatch
    # step, at the cost of M x step time per token and smaller microbatches.
    # Read by the scheduler and every worker: set it for the whole server.
    "VLLM_PP_NUM_MICROBATCHES": lambda: int(os.getenv("VLLM_PP_NUM_MICROBATCHES", "0")),
    # V2 runner + PP + async scheduling: how decode requests are spread over the
    # decode microbatches (the requests decoded in alternating steps). A burst
    # of requests that start decoding in one step otherwise stays in one
    # microbatch, and every other step reaches the stages nearly empty.
    # "balance" (or "1") keeps the microbatches the same size. "pack" gathers
    # the decodes in the fullest microbatch, so the other steps carry no decode
    # and a small prefill chunk fits in the idle time of a stage. "off" (or
    # "0", the default) leaves the assignment alone.
    "VLLM_PP_MICROBATCH_BALANCE": lambda: _pp_microbatch_balance(),
    # "pack" mode: most decode requests one microbatch holds before the rest
    # go to the next fullest one. 0 never spills over, which is what the
    # scheduler's max_num_seqs (total running requests) allows anyway.
    "VLLM_PP_PACK_MAX_SEQS": lambda: int(os.getenv("VLLM_PP_PACK_MAX_SEQS", "0")),
    # "pack" mode: most prefill tokens a step may carry, in steps that have
    # decodes to run (DECODE_STEP) and in steps that have none (FREE_STEP). The
    # decode step is on the critical path of every decoding request, so each
    # prefill token there adds to TPOT; a free step only has to fit in the idle
    # time of a stage. 0 defers the prefill of that kind of step. Unset: the
    # decode step takes --long-prefill-token-threshold (or
    # --max-num-batched-tokens without it), the free step
    # --max-num-batched-tokens.
    "VLLM_PP_PACK_DECODE_STEP_PREFILL_TOKENS": lambda: maybe_convert_int(
        os.environ.get("VLLM_PP_PACK_DECODE_STEP_PREFILL_TOKENS", None)
    ),
    "VLLM_PP_PACK_FREE_STEP_PREFILL_TOKENS": lambda: maybe_convert_int(
        os.environ.get("VLLM_PP_PACK_FREE_STEP_PREFILL_TOKENS", None)
    ),
    # Number of send buffers per non-last PP rank. 0 waits for the previous
    # step's intermediate-tensor send before each forward (default). N >= 1
    # copies each step's payload into one of N preallocated buffers and waits
    # only for the send that last used that buffer, so a stage can run up to
    # N steps ahead of its successor's receives.
    "VLLM_PP_SEND_BUFFERS": lambda: int(os.getenv("VLLM_PP_SEND_BUFFERS", "0")),
    # NCCL PP transport: receive the previous stage's tensors, and all-gather
    # their TP slices, on a side stream, so both overlap this stage's previous
    # step. Do not combine with cooperative kernels (FlashInfer SM120 mega mHC,
    # cooperative MoE), which cannot launch while the receive holds SMs.
    "VLLM_PP_RECV_SIDE_STREAM": lambda: bool(
        int(os.getenv("VLLM_PP_RECV_SIDE_STREAM", "0"))
    ),
    # Copy-engine PP transport over PCIe with TP > 1: all-gather the next
    # stage's TP chunks on copy engines too, instead of NCCL on its main stream,
    # so the gather holds no SM and overlaps the stage's previous step. Adds a
    # host barrier across TP ranks to each receive it gathers.
    "VLLM_PP_COPY_ENGINE_TP_GATHER": lambda: bool(
        int(os.getenv("VLLM_PP_COPY_ENGINE_TP_GATHER", "0"))
    ),
    # Fewest tokens in a step for VLLM_PP_COPY_ENGINE_TP_GATHER to apply;
    # smaller steps keep the NCCL all-gather. 0 applies it to every step.
    "VLLM_PP_COPY_ENGINE_TP_GATHER_MIN_TOKENS": lambda: int(
        os.getenv("VLLM_PP_COPY_ENGINE_TP_GATHER_MIN_TOKENS", "1024")
    ),
    # Log per-rank PP step timings (GPU time from CUDA events: step cadence,
    # execute, receive and send waits, sampling, drafting) averaged over this
    # many steps. With data parallelism it also reports the per-step DP
    # all-reduce: the host's wait and the stream's idle time during it. 0
    # disables it.
    "VLLM_PP_STEP_PROFILE_INTERVAL": lambda: int(
        os.getenv("VLLM_PP_STEP_PROFILE_INTERVAL", "0")
    ),
    # When True, GroupCoordinator constructs its CPU/device subgroups via
    # ``torch.distributed.split_group(backend=...)``
    # and ``init_distributed_environment`` initializes the default PG with
    # mixed ``cpu:gloo,cuda:nccl`` backend + eager ``device_id`` binding.
    "VLLM_DISTRIBUTED_USE_SPLIT_GROUP": lambda: bool(
        int(os.getenv("VLLM_DISTRIBUTED_USE_SPLIT_GROUP", "0"))
    ),
    # Use dedicated multiprocess context for workers.
    # Both spawn and fork work
    "VLLM_WORKER_MULTIPROC_METHOD": env_with_choices(
        "VLLM_WORKER_MULTIPROC_METHOD", "fork", ["spawn", "fork"]
    ),
    # Path to the cache for storing downloaded assets
    "VLLM_ASSETS_CACHE": lambda: os.path.expanduser(
        os.getenv(
            "VLLM_ASSETS_CACHE",
            os.path.join(get_default_cache_root(), "vllm", "assets"),
        )
    ),
    # If the env var is set, we will clean model file in
    # this path $VLLM_ASSETS_CACHE/model_streamer/$model_name
    "VLLM_ASSETS_CACHE_MODEL_CLEAN": lambda: bool(
        int(os.getenv("VLLM_ASSETS_CACHE_MODEL_CLEAN", "0"))
    ),
    # Timeout for fetching images when serving multimodal models
    # Default is 5 seconds
    "VLLM_IMAGE_FETCH_TIMEOUT": lambda: int(os.getenv("VLLM_IMAGE_FETCH_TIMEOUT", "5")),
    # Timeout for fetching videos when serving multimodal models
    # Default is 30 seconds
    "VLLM_VIDEO_FETCH_TIMEOUT": lambda: int(
        os.getenv("VLLM_VIDEO_FETCH_TIMEOUT", "30")
    ),
    # Timeout for fetching audio when serving multimodal models
    # Default is 10 seconds
    "VLLM_AUDIO_FETCH_TIMEOUT": lambda: int(
        os.getenv("VLLM_AUDIO_FETCH_TIMEOUT", "10")
    ),
    # Directory for caching media downloads (images, video, audio fetched
    # from URLs during inference). Empty string disables caching.
    "VLLM_MEDIA_CACHE": lambda: os.getenv("VLLM_MEDIA_CACHE", ""),
    # Maximum cache size in MB. When exceeded, least-recently-used entries
    # are evicted. Default is 5120 (5 GB).
    "VLLM_MEDIA_CACHE_MAX_SIZE_MB": lambda: int(
        os.getenv("VLLM_MEDIA_CACHE_MAX_SIZE_MB", "5120")
    ),
    # Time-to-live in hours for cached media files. Entries older than this
    # are evicted regardless of cache size. Default is 24 hours.
    "VLLM_MEDIA_CACHE_TTL_HOURS": lambda: float(
        os.getenv("VLLM_MEDIA_CACHE_TTL_HOURS", "24")
    ),
    # Maximum number of retries for fetching media (images, audio, video)
    # from URLs. Each retry quadruples the timeout. Default is 3. If the
    # last attempt still fails, the request fails with HTTP 422.
    "VLLM_MEDIA_FETCH_MAX_RETRIES": lambda: int(
        os.getenv("VLLM_MEDIA_FETCH_MAX_RETRIES", "3")
    ),
    # Maximum size in MB for a single remote media download. The limit is
    # enforced while streaming the response body so oversized or infinite
    # responses cannot grow the API server heap without bound. Default is 256.
    "VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB": lambda: int(
        os.getenv("VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB", "256")
    ),
    # Whether to allow HTTP redirects when fetching from media URLs.
    # Default to True
    "VLLM_MEDIA_URL_ALLOW_REDIRECTS": lambda: bool(
        int(os.getenv("VLLM_MEDIA_URL_ALLOW_REDIRECTS", "1"))
    ),
    # Max number of workers for the thread pool handling
    # media bytes loading. Set to 1 to disable parallel processing.
    # Default is 8
    "VLLM_MEDIA_LOADING_THREAD_COUNT": lambda: int(
        os.getenv("VLLM_MEDIA_LOADING_THREAD_COUNT", "8")
    ),
    # Maximum filesize in MB for a single audio file. Enforced on all
    # audio inputs (multimodal chat, speech-to-text uploads, data: URLs,
    # and local file:// paths). Files larger than this will be rejected
    # before decoding. Default is 25 MB.
    "VLLM_MAX_AUDIO_CLIP_FILESIZE_MB": lambda: int(
        os.getenv("VLLM_MAX_AUDIO_CLIP_FILESIZE_MB", "25")
    ),
    # Maximum decoded audio duration in seconds.  Compressed audio files
    # (e.g. OPUS at very low bitrate) can expand into gigabytes of float32
    # PCM.  This limit is enforced *during* decoding so the memory is never
    # allocated.  Default is 600s (10 minutes).
    "VLLM_MAX_AUDIO_DECODE_DURATION_S": lambda: int(
        os.getenv("VLLM_MAX_AUDIO_DECODE_DURATION_S", "600")
    ),
    # Maximum float32 PCM bytes that audio decoding may allocate.
    # Guards against sample-rate forgery where an attacker inflates
    # the header sample rate to bypass the duration guard while the
    # actual frame count still causes a multi-GiB allocation.
    # Default is 256 MiB (sufficient for 600s mono 48 kHz float32).
    "VLLM_MAX_AUDIO_DECODE_BYTES": lambda: int(
        os.getenv("VLLM_MAX_AUDIO_DECODE_BYTES", "268435456")
    ),
    # Maximum bytes a client-supplied embedding payload (`prompt_embeds`,
    # `image_embeds`, `audio_embeds`, `video_embeds`) may allocate once it is
    # densified. A sparse tensor carries its own declared shape, so a payload
    # of a few hundred bytes can expand into hundreds of GiB. The limit is
    # checked before `to_dense()` so the memory is never allocated. Set to 0
    # to disable. Default is 2 GiB, which covers a 128K-token float32
    # embedding at hidden_size 4096.
    "VLLM_MAX_EMBED_DECODE_BYTES": lambda: int(
        os.getenv("VLLM_MAX_EMBED_DECODE_BYTES", "2147483648")
    ),
    # Maximum number of worker threads used for STT preprocessing. The default
    # intentionally caps at 2 because that performed best in profiling.
    # https://github.com/vllm-project/vllm/pull/44612#issuecomment-4662757781
    "VLLM_MAX_AUDIO_PREPROCESS_WORKERS": lambda: int(
        os.getenv(
            "VLLM_MAX_AUDIO_PREPROCESS_WORKERS",
            str(max(1, min(os.cpu_count() or 1, 2))),
        )
    ),
    # Maximum decoded image size in pixels.  Small compressed images can
    # expand into gigabytes of raster memory.  This limit is enforced before
    # decoding so the memory is never allocated.  Default matches PIL's
    # built-in 2x decompression-bomb threshold (~179M pixels, ~680 MB RGB).
    "VLLM_MAX_IMAGE_PIXELS": lambda: int(
        os.getenv("VLLM_MAX_IMAGE_PIXELS", "178956970")
    ),
    # Maximum aggregate decoded bytes across media in one request.
    # The default allows one image at the per-image pixel limit at 4 bytes
    # per pixel. Set to 0 to disable.
    "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES": lambda: int(
        os.getenv("VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES", "715827880")
    ),
    # Maximum estimated bytes per prompt in supported media preprocessors.
    # Set to 0 to disable the preprocessing checks.
    "VLLM_MAX_MEDIA_PREPROCESSING_BYTES": lambda: int(
        os.getenv("VLLM_MAX_MEDIA_PREPROCESSING_BYTES", "715827880")
    ),
    "VLLM_MAX_MEDIA_REQUEST_DOWNLOAD_SIZE_MB": lambda: int(
        os.getenv("VLLM_MAX_MEDIA_REQUEST_DOWNLOAD_SIZE_MB", "256")
    ),
    # Backend for Video IO — selects the frame-sampling algorithm.
    # - "opencv": uniform sampling.
    # - "opencv_dynamic": duration-aware dynamic sampling.
    #
    # Custom backend implementations can be registered
    # via `@VIDEO_LOADER_REGISTRY.register("my_custom_video_loader")` and
    # imported at runtime.
    # If a non-existing backend is used, an AssertionError will be thrown.
    "VLLM_VIDEO_LOADER_BACKEND": lambda: os.getenv(
        "VLLM_VIDEO_LOADER_BACKEND", "opencv"
    ),
    # Media connector implementation.
    # - "http": Default connector that supports fetching media via HTTP.
    #
    # Custom implementations can be registered
    # via `@MEDIA_CONNECTOR_REGISTRY.register("my_custom_media_connector")` and
    # imported at runtime.
    # If a non-existing backend is used, an AssertionError will be thrown.
    "VLLM_MEDIA_CONNECTOR": lambda: os.getenv("VLLM_MEDIA_CONNECTOR", "http"),
    # Path to the XLA persistent cache directory.
    # Only used for XLA devices such as TPUs.
    "VLLM_XLA_CACHE_PATH": lambda: os.path.expanduser(
        os.getenv(
            "VLLM_XLA_CACHE_PATH",
            os.path.join(get_default_cache_root(), "vllm", "xla_cache"),
        )
    ),
    # If set, assert on XLA recompilation after each execution step.
    "VLLM_XLA_CHECK_RECOMPILATION": lambda: bool(
        int(os.getenv("VLLM_XLA_CHECK_RECOMPILATION", "0"))
    ),
    # Enable SPMD mode for TPU backend.
    "VLLM_XLA_USE_SPMD": lambda: bool(int(os.getenv("VLLM_XLA_USE_SPMD", "0"))),
    # Use the single-launch fused FP8 MQA-logits + top-k kernel for the sparse
    # MLA indexer prefill chunks it supports on SM100-family GPUs (see
    # use_fused_mqa_topk / fused_mqa_topk_chunk); other chunks take the dense
    # path. Default: on (set to 0 for the dense path).
    "VLLM_USE_FUSED_MQA_TOPK": lambda: bool(
        int(os.getenv("VLLM_USE_FUSED_MQA_TOPK", "1"))
    ),
    # Maximum size (in MB) for logits tensor in sparse MLA indexer prefill chunks.
    # Bounds the [M, N] float32 logits tensor to prevent CUDA OOM.
    # Default: 512 MB
    "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB": lambda: int(
        os.getenv("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "512")
    ),
    # Per-chunk decode logits budget (MiB) for the SM100 sparse indexer;
    # 0 disables decode chunking.
    "VLLM_SPARSE_INDEXER_MAX_DECODE_LOGITS_MB": lambda: int(
        os.getenv("VLLM_SPARSE_INDEXER_MAX_DECODE_LOGITS_MB", "2048")
    ),
    # FlashInfer SM120 sparse-MLA prefill kernel selection: "auto", "swapab"
    # or "mg". Only used by the DeepSeek-V4.1 FP4 extra-cache path.
    "VLLM_FLASHINFER_SM120_PREFILL_IMPL": lambda: os.getenv(
        "VLLM_FLASHINFER_SM120_PREFILL_IMPL", "auto"
    ),
    # Sparse-MLA decode backend for the DeepSeek-V4.1 FP4 extra-cache path on
    # SM120: FlashInfer's `backend="cake"` kernels, which read the footer-scale
    # KV layout, instead of the default inline-scale sparse kernels. Changes the
    # KV cache layout, so the two settings cannot share a cache.
    "VLLM_FLASHINFER_DSV41_SM120_CAKE": lambda: bool(
        int(os.getenv("VLLM_FLASHINFER_DSV41_SM120_CAKE", "0"))
    ),
    # Decode rows one cake launch takes (default 256). A wider step runs the
    # cake kernels in several launches of this size, so cake still covers it.
    # The split-K scratch of one launch is held per device and grows with this
    # value (about 0.67 GB per 256 rows at 64 heads, main topk 512 + extra
    # topk 2048).
    "VLLM_FLASHINFER_DSV41_SM120_CAKE_MAX_TOKENS": lambda: int(
        os.getenv("VLLM_FLASHINFER_DSV41_SM120_CAKE_MAX_TOKENS", "256")
    ),
    # Opt-in SM120 routing: run the DeepSeek-V4.1 gate as FlashInfer's fused
    # square-root-softplus gate (`experimental.sm12x_mega_gate`) instead of a
    # separate gate GEMM plus top-k. Falls back to the stock router whenever
    # the shape, dtype, or parallel layout is outside the fused kernel's
    # contract. Off keeps the stock router.
    "VLLM_FLASHINFER_DSV41_SM120_MEGA_GATE": lambda: bool(
        int(os.getenv("VLLM_FLASHINFER_DSV41_SM120_MEGA_GATE", "0"))
    ),
    # Opt-in SM120 indexer decode logits: compute the paged FP8 MQA logits with
    # FlashInfer's SM120 kernels instead of DeepGEMM's. The two agree bit for
    # bit except where logits cancel to near zero; off keeps DeepGEMM.
    "VLLM_FLASHINFER_DSV41_SM120_INDEXER_LOGITS": lambda: bool(
        int(os.getenv("VLLM_FLASHINFER_DSV41_SM120_INDEXER_LOGITS", "0"))
    ),
    # Opt-in SM120 fused indexer top-k: score the decode indexer, apply the
    # two-level candidate selection and select the exact top-k in one
    # FlashInfer SM120 kernel (`flashinfer.dsa_indexer.dsa_indexer_det_topk`)
    # instead of the paged logits + candidate mask + top-k chain. The fused
    # kernel returns the same top-k set in an unspecified order, so its
    # numerics can differ from the chain's; off keeps the chain.
    "VLLM_FLASHINFER_DSV41_SM120_FUSED_INDEXER_TOPK": lambda: bool(
        int(os.getenv("VLLM_FLASHINFER_DSV41_SM120_FUSED_INDEXER_TOPK", "0"))
    ),
    # Which indexer roles the fused kernel may replace: a comma-separated
    # subset of `plain` (layers before the candidate source), `source` (the
    # candidate source) and `consumer` (layers after it). A static choice, so
    # it also applies to FULL CUDA graphs, whose indexer is captured.
    "VLLM_FLASHINFER_DSV41_SM120_FUSED_INDEXER_TOPK_ROLES": lambda: os.getenv(
        "VLLM_FLASHINFER_DSV41_SM120_FUSED_INDEXER_TOPK_ROLES",
        "plain,source,consumer",
    ),
    # Row ceiling for the fused kernel on the `plain` and `consumer` roles: a
    # captured decode graph above it falls back to the chain, where the fused
    # kernel loses at large batches. `source` always fuses, since it wins at
    # every shape. The captured graph's row count (`batch * next_n`) is fixed,
    # so this is a per-graph static choice, not a per-replay one.
    "VLLM_FLASHINFER_DSV41_SM120_FUSED_INDEXER_TOPK_MAX_ROWS": lambda: int(
        os.getenv(
            "VLLM_FLASHINFER_DSV41_SM120_FUSED_INDEXER_TOPK_MAX_ROWS",
            "64",
        )
    ),
    # Prefill form of the same kernel: the ragged `dsa_indexer_det_topk` entry
    # point scores flat queries against flat keys with `cu_seqlens` and
    # `q_causal_offsets`, replacing the dense paged-logits + top-k chain on the
    # plain indexer layers. Off keeps the dense path.
    "VLLM_FLASHINFER_DSV41_SM120_FUSED_INDEXER_TOPK_PREFILL": lambda: bool(
        int(os.getenv("VLLM_FLASHINFER_DSV41_SM120_FUSED_INDEXER_TOPK_PREFILL", "0"))
    ),
    # Also fuse the candidate source/consumer prefill layers, which otherwise
    # need the full logits. Requires the ragged candidate form of the SM120
    # kernel (FlashInfer 0.7.7+); off keeps them dense.
    "VLLM_FLASHINFER_DSV41_SM120_FUSED_INDEXER_TOPK_PREFILL_CANDIDATES": lambda: bool(
        int(
            os.getenv(
                "VLLM_FLASHINFER_DSV41_SM120_FUSED_INDEXER_TOPK_PREFILL_CANDIDATES",
                "0",
            )
        )
    ),
    # Shortest prefill key segment the ragged fused kernel takes on the plain
    # and consumer layers; shorter chunks stay dense, where the fused kernel's
    # per-row setup is not amortized. The candidate source skips this floor.
    "VLLM_FLASHINFER_DSV41_SM120_FUSED_INDEXER_TOPK_PREFILL_MIN_KEYS": lambda: int(
        os.getenv(
            "VLLM_FLASHINFER_DSV41_SM120_FUSED_INDEXER_TOPK_PREFILL_MIN_KEYS",
            "8192",
        )
    ),
    # Fewest prefill query rows the ragged fused kernel takes below 64K keys on
    # the plain and consumer layers; short chunks score too little per launch,
    # where the dense path is cheaper. At 64K keys and above the fused kernel
    # wins at every row count. The candidate source skips this floor.
    "VLLM_FLASHINFER_DSV41_SM120_FUSED_INDEXER_TOPK_PREFILL_MIN_ROWS": lambda: int(
        os.getenv(
            "VLLM_FLASHINFER_DSV41_SM120_FUSED_INDEXER_TOPK_PREFILL_MIN_ROWS",
            "2048",
        )
    ),
    # Opt-in SM120 main-cache writer: publish the 528-byte V4.1 latent with
    # FlashInfer's `dsv41_fp8_quantize_*` kernels instead of the Triton
    # RoPE + MXFP8 insert. Off keeps the Triton writer.
    "VLLM_FLASHINFER_DSV41_SM120_FP8_CACHE_WRITER": lambda: bool(
        int(os.getenv("VLLM_FLASHINFER_DSV41_SM120_FP8_CACHE_WRITER", "0"))
    ),
    # Pad every SM120 sparse-MLA wrapper call to at least this many query rows
    # (0 = off). FlashInfer runs at most 64 rows on its split-K decode kernel
    # and more on its prefill kernel; the two, and the decode kernel across row
    # counts, round differently, so a verify step and the prefill of the same
    # context disagree. With 65 every call takes the prefill kernel, whose
    # per-row result does not depend on the row count. Padded rows read no KV.
    "VLLM_FLASHINFER_DSV41_SM120_MIN_TOKENS": lambda: int(
        os.getenv("VLLM_FLASHINFER_DSV41_SM120_MIN_TOKENS", "0")
    ),
    # Compute route of the SM120 sparse-MLA wrapper (prefill, and decode
    # without CAKE): "fp8" (default, unchanged) or "bf16", which dequantizes
    # the UE8M0 records and computes in BF16 (more accurate, possibly slower
    # in prefill). The CAKE decode kernel always computes in BF16.
    "VLLM_FLASHINFER_DSV41_SM120_PRECISION": lambda: os.getenv(
        "VLLM_FLASHINFER_DSV41_SM120_PRECISION", "fp8"
    ),
    # Opt-in SM12x MoE GEMM for DeepSeek-V4/V4.1 MXFP4 experts under
    # moe_backend=auto: try FlashInfer's CUTLASS grouped GEMM (MXFP4 weights x
    # MXFP8 activations, the backend SGLang uses on SM120) before the usual
    # list (DeepGEMM MXFP4, Marlin, ...). --moe-backend flashinfer_cutlass
    # selects it explicitly without this switch.
    "VLLM_FLASHINFER_DSV41_SM120_CUTLASS_MOE": lambda: bool(
        int(os.getenv("VLLM_FLASHINFER_DSV41_SM120_CUTLASS_MOE", "0"))
    ),
    # Opt-in: let --moe-backend flashinfer_moe_ep_cutedsl run on SM120 with
    # FlashInfer's CuTeDSL megakernels (dispatch, expert GEMMs and combine in
    # one kernel over PCIe P2P): MXFP4 x MXFP8 for MXFP4 experts, and NVFP4 x
    # NVFP4 (FlashInfer 0.7.7 or newer) for NVFP4 experts with static
    # activation scales. Off, SM120 stays unsupported by that backend.
    "VLLM_FLASHINFER_MOE_EP_SM120": lambda: bool(
        int(os.getenv("VLLM_FLASHINFER_MOE_EP_SM120", "0"))
    ),
    # Opt-in: let FLASHINFER_MLA_SPARSE_SM120 run under decode context
    # parallelism (--decode-context-parallel-size). Each rank attends its
    # shard of the sparse top-k and returns the LSE that the DCP merge uses.
    # Off, DCP stays unsupported by that backend.
    "VLLM_FLASHINFER_SM120_SPARSE_MLA_DCP": lambda: bool(
        int(os.getenv("VLLM_FLASHINFER_SM120_SPARSE_MLA_DCP", "0"))
    ),
    # Extra per-rank token capacities (comma list) of the SM120 megakernel's
    # workspaces, besides the full one; each one costs a kernel frontend setup
    # per MoE layer at startup. Empty keeps the full workspace only.
    "VLLM_FLASHINFER_MOE_EP_SM120_WORKSPACE_TOKENS": lambda: os.getenv(
        "VLLM_FLASHINFER_MOE_EP_SM120_WORKSPACE_TOKENS", "128"
    ),
    # Opt-in SM12x mHC: run the DeepSeek-V4.1 lagged mHC pre and shifted
    # post+pre on FlashInfer's b12x `norm.mhc` kernels instead of TileLang.
    # Calls outside b12x's contract (first layer, hidden sizes other than
    # 4096/5120/7168, non-production eps/Sinkhorn recipe, more than
    # ..._B12X_MHC_MAX_TOKENS tokens) keep TileLang.
    "VLLM_FLASHINFER_DSV41_SM120_B12X_MHC": lambda: bool(
        int(os.getenv("VLLM_FLASHINFER_DSV41_SM120_B12X_MHC", "0"))
    ),
    # Largest token count the b12x mHC kernels take (power-of-two plan
    # buckets from 16 up to it, all prepared on first use).
    "VLLM_FLASHINFER_DSV41_SM120_B12X_MHC_MAX_TOKENS": lambda: int(
        os.getenv("VLLM_FLASHINFER_DSV41_SM120_B12X_MHC_MAX_TOKENS", "8192")
    ),
    # Opt-in SM12x WO projection: run the DeepSeek-V4.1 inverse RoPE, WO-A and
    # WO-B on FlashInfer's b12x `gemm.wo_projection` kernels. Needs native
    # MXFP8 (32x32) wo_a/wo_b weights and keeps one extra FP8 copy of them per
    # layer; batches above ..._B12X_WO_PROJ_MAX_TOKENS and GEMM-RS layers keep
    # the stock path.
    "VLLM_FLASHINFER_DSV41_SM120_B12X_WO_PROJ": lambda: bool(
        int(os.getenv("VLLM_FLASHINFER_DSV41_SM120_B12X_WO_PROJ", "0"))
    ),
    # Largest token count the b12x WO projection takes (exact plans 1..8 and
    # dynamic power-of-two buckets up to it, all prepared on first use).
    "VLLM_FLASHINFER_DSV41_SM120_B12X_WO_PROJ_MAX_TOKENS": lambda: int(
        os.getenv("VLLM_FLASHINFER_DSV41_SM120_B12X_WO_PROJ_MAX_TOKENS", "8192")
    ),
    # Opt-in SM12x MoE combine over PCIe: `fp8` or `bf16` replaces the
    # allgather_reducescatter backend's reduce-scatter with FlashInfer's b12x
    # two-shot reduce-scatter (FP8 per-token transport, lossy; or BF16
    # transport with FP32 accumulation) when every rank holds the same token
    # count. Empty (default) keeps NCCL.
    "VLLM_FLASHINFER_DSV41_SM120_B12X_PCIE_RS": lambda: os.getenv(
        "VLLM_FLASHINFER_DSV41_SM120_B12X_PCIE_RS", ""
    ),
    # Largest per-rank token count the b12x PCIe reduce-scatter takes; sizes
    # its IPC staging buffers.
    "VLLM_FLASHINFER_DSV41_SM120_B12X_PCIE_RS_MAX_TOKENS": lambda: int(
        os.getenv("VLLM_FLASHINFER_DSV41_SM120_B12X_PCIE_RS_MAX_TOKENS", "1024")
    ),
    # Opt-in SM12x MoE dispatch over PCIe: the allgather_reducescatter
    # backend's dispatch all-gather on b12x's BF16 two-shot all-gather (a
    # verbatim 16-byte copy, so any packed dtype is exact; 4 ranks only) when
    # every rank holds the same token count, at most ..._AG_MAX_TOKENS.
    "VLLM_FLASHINFER_DSV41_SM120_B12X_PCIE_AG": lambda: bool(
        int(os.getenv("VLLM_FLASHINFER_DSV41_SM120_B12X_PCIE_AG", "0"))
    ),
    "VLLM_FLASHINFER_DSV41_SM120_B12X_PCIE_AG_MAX_TOKENS": lambda: int(
        os.getenv("VLLM_FLASHINFER_DSV41_SM120_B12X_PCIE_AG_MAX_TOKENS", "1024")
    ),
    # Opt-in SM12x sequence-parallel collectives over PCIe: `bf16` (TP4; exact
    # all-gather, FP32-accumulated reduce-scatter) or `fp8` (TP2/4/8; per-token
    # FP8 transport, lossy) for the TP group's custom all-gather and
    # reduce-scatter (sp_all_gather / sp_reduce_scatter). Empty keeps the rest.
    "VLLM_FLASHINFER_DSV41_SM120_B12X_PCIE_SP": lambda: os.getenv(
        "VLLM_FLASHINFER_DSV41_SM120_B12X_PCIE_SP", ""
    ),
    # Largest per-rank token count of those collectives; sizes their staging.
    "VLLM_FLASHINFER_DSV41_SM120_B12X_PCIE_SP_MAX_TOKENS": lambda: int(
        os.getenv("VLLM_FLASHINFER_DSV41_SM120_B12X_PCIE_SP_MAX_TOKENS", "1024")
    ),
    # Opt-in SM12x expert-parallel MoE: with EP (no EPLB) over DP with the
    # allgather_reducescatter backend, or over a TP group without all2all
    # kernels, select the b12x W4A16 MXFP4 experts and run them through b12x
    # `moe.ep_moe` (replicated BF16 tokens, rank-local partial sums; the
    # reduce-scatter or all-reduce sums them). It is tried
    # first under moe_backend=auto and is the only b12x variant under
    # moe_backend=b12x; unsupported configs fall through to the usual list.
    "VLLM_FLASHINFER_DSV41_SM120_B12X_EP_MOE": lambda: bool(
        int(os.getenv("VLLM_FLASHINFER_DSV41_SM120_B12X_EP_MOE", "0"))
    ),
    # Largest gathered token count one b12x EP MoE launch takes (exact plans
    # 1..8, power-of-two buckets up to it); larger batches run in chunks.
    "VLLM_FLASHINFER_DSV41_SM120_B12X_EP_MOE_MAX_TOKENS": lambda: int(
        os.getenv("VLLM_FLASHINFER_DSV41_SM120_B12X_EP_MOE_MAX_TOKENS", "8192")
    ),
    # Opt-in SM120 fused mHC: run the DeepSeek-V4.1 shifted post+pre and
    # BF16 RMSNorm on FlashInfer's SM120a `prepare_mega_mhc` persistent kernel
    # instead of b12x/TileLang. Calls outside its contract (hidden size not in
    # {4096, 5120, 7168}, hc_mult != 4, capture_aux, token count outside the
    # range below) keep the existing path.
    "VLLM_FLASHINFER_DSV41_SM120_MEGA_MHC": lambda: bool(
        int(os.getenv("VLLM_FLASHINFER_DSV41_SM120_MEGA_MHC", "0"))
    ),
    "VLLM_FLASHINFER_DSV41_SM120_MEGA_MHC_MIN_TOKENS": lambda: int(
        os.getenv("VLLM_FLASHINFER_DSV41_SM120_MEGA_MHC_MIN_TOKENS", "0")
    ),
    "VLLM_FLASHINFER_DSV41_SM120_MEGA_MHC_MAX_TOKENS": lambda: int(
        os.getenv("VLLM_FLASHINFER_DSV41_SM120_MEGA_MHC_MAX_TOKENS", "8192")
    ),
    # Kernel variant of the opt-in SM120 MoE-EP megakernel (under
    # VLLM_FLASHINFER_MOE_EP_SM120=1): "cutedsl" (existing, needs nvshmem4py),
    # "cake" (hybrid LSA/GIN transport, no nvshmem4py) or "nosync" (cake base
    # plus the small-batch nosync kernel, no nvshmem4py).
    "VLLM_FLASHINFER_DSV41_SM120_MOE_EP_KERNEL": lambda: os.getenv(
        "VLLM_FLASHINFER_DSV41_SM120_MOE_EP_KERNEL", "cutedsl"
    ),
    # Per-pair transport table of the SM120 cake megakernel: "all_gin",
    # "all_lsa", "lsa_where_reachable", "auto", "tuned" or an explicit table.
    "VLLM_FLASHINFER_DSV41_SM120_MOE_EP_TRANSPORT_TABLE": lambda: os.getenv(
        "VLLM_FLASHINFER_DSV41_SM120_MOE_EP_TRANSPORT_TABLE", "all_gin"
    ),
    # Small-batch nosync kernel limits and activation format ("mxfp8" W4A8 or
    # "mxfp4" W4A4).
    "VLLM_FLASHINFER_DSV41_SM120_MOE_EP_NOSYNC_MAX_TOKENS": lambda: int(
        os.getenv("VLLM_FLASHINFER_DSV41_SM120_MOE_EP_NOSYNC_MAX_TOKENS", "224")
    ),
    "VLLM_FLASHINFER_DSV41_SM120_MOE_EP_NOSYNC_MAX_TOKENS_PER_EXPERT": lambda: int(
        os.getenv(
            "VLLM_FLASHINFER_DSV41_SM120_MOE_EP_NOSYNC_MAX_TOKENS_PER_EXPERT", "128"
        )
    ),
    "VLLM_FLASHINFER_DSV41_SM120_MOE_EP_NOSYNC_ACTIVATION": lambda: os.getenv(
        "VLLM_FLASHINFER_DSV41_SM120_MOE_EP_NOSYNC_ACTIVATION", "mxfp8"
    ),
    # Opt-in SM120 local-expert MXFP4 x MXFP8 MoE backend from FlashInfer's
    # unified MoE API under moe_backend=auto: "sm12x_cutedsl" or "cutile".
    # Empty keeps the usual auto list. Non-EP only (the unified runners reject
    # expert-parallel shards).
    "VLLM_FLASHINFER_DSV41_SM120_UNIFIED_MOE": lambda: os.getenv(
        "VLLM_FLASHINFER_DSV41_SM120_UNIFIED_MOE", ""
    ),
    # Opt-in SM12x sequence-parallel collectives on FlashInfer's PCIe IPC
    # all-gather / reduce-scatter workspaces instead of b12x/NCCL.
    "VLLM_FLASHINFER_DSV41_SM120_PCIE_IPC_SP": lambda: bool(
        int(os.getenv("VLLM_FLASHINFER_DSV41_SM120_PCIE_IPC_SP", "0"))
    ),
    "VLLM_FLASHINFER_DSV41_SM120_PCIE_IPC_SP_MAX_TOKENS": lambda: int(
        os.getenv("VLLM_FLASHINFER_DSV41_SM120_PCIE_IPC_SP_MAX_TOKENS", "1024")
    ),
    # DeepSeek-V4/V4.1 indexer: under FULL_DECODE_ONLY, also take the
    # short-context top-k fast path in steps that carry decode rows (default
    # 1). The default top-k kernels (prefill and persistent top-k, candidate
    # selection) list a short row ascending, the same as the fast path, so this
    # only skips work. Set 0 with the `flashinfer` indexer decode backend,
    # whose CUB top-k is unordered: those steps then run the full scoring path
    # so a decode row's candidate order matches its captured step.
    "VLLM_DSV4_INDEXER_FAST_PATH_WITH_DECODE": lambda: bool(
        int(os.getenv("VLLM_DSV4_INDEXER_FAST_PATH_WITH_DECODE", "1"))
    ),
    # KV context length each adaptive-verification profiling request pretends to
    # carry, so the profiled step reads a realistic amount of cache.
    # Raise it for long-context deployments, where step cost is dominated by
    # attention over a much larger KV cache than the default assumes.
    # Clamped to max_model_len - query_len. Default: 8192 tokens
    "VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN": lambda: int(
        os.getenv("VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN", "8192")
    ),
    # How often live decode steps refresh the adaptive-verification cost
    # tables from measured timings. 0 keeps the startup profile only.
    "VLLM_ADAPTIVE_VERIFICATION_ONLINE_INTERVAL": lambda: int(
        os.getenv("VLLM_ADAPTIVE_VERIFICATION_ONLINE_INTERVAL", "0")
    ),
    # Runner steps between the timed steps that feed that refresh; 0 takes a
    # 64th of the refresh interval. Each size needs a few timings before it
    # replaces its startup cost, so a long interval wants a short sampling one.
    "VLLM_ADAPTIVE_VERIFICATION_ONLINE_SAMPLE_INTERVAL": lambda: int(
        os.getenv("VLLM_ADAPTIVE_VERIFICATION_ONLINE_SAMPLE_INTERVAL", "0")
    ),
    # Timed samples kept per (request count / token count) bucket when
    # refreshing the tables. Larger windows track slower drift but react less
    # to a sudden change in step cost.
    "VLLM_ADAPTIVE_VERIFICATION_ONLINE_WINDOW": lambda: int(
        os.getenv("VLLM_ADAPTIVE_VERIFICATION_ONLINE_WINDOW", "256")
    ),
    # With pipeline parallelism, how many steps before the newest relay of the
    # drafter's confidences a non-last stage's trim may read. 0 waits for the
    # newest one, which serializes the stages; the value is capped at the
    # decode stagger minus one.
    "VLLM_ADAPTIVE_VERIFICATION_PP_RELAY_LAG": lambda: int(
        os.getenv("VLLM_ADAPTIVE_VERIFICATION_PP_RELAY_LAG", "1")
    ),
    # Data-parallel load balancing by pending prefill work. By default a new
    # request goes to the engine with the fewest waiting + running requests.
    # With this set, the prefill an engine reports it has not finished adds to
    # its score, so a long prompt avoids an engine already busy prefilling. The
    # engine reports the remainder after cache hits, so a cached prompt costs
    # only what it still has to compute (a request that has not been scheduled
    # yet counts in full). With VLLM_PREFILL_STEP_BUDGET_MS set, that remainder
    # is priced in modelled milliseconds and measured in steps of the budget,
    # so what is left of a long-context prompt weighs by its cost; without a
    # budget it is priced in VLLM_DP_LB_PREFILL_TOKENS_PER_REQUEST tokens.
    # Admit extra drafts into the rows a FULL cudagraph pads anyway (under DP,
    # up to the largest rank's size). Off by default: padded rows are cheaper
    # than real ones, so the extra drafts are not free.
    "VLLM_ADAPTIVE_VERIFICATION_FILL_PADDING": lambda: bool(
        int(os.getenv("VLLM_ADAPTIVE_VERIFICATION_FILL_PADDING", "0"))
    ),
    # With FILL_PADDING: the part of a real row's forward cost that a filled row
    # adds, because the graph runs a padded row anyway and only attention, which
    # a padded row has no context for, differs. A draft is admitted while its
    # survival probability is at least the step's best accepted tokens per ms
    # times (this ratio times the average forward price of the drafts left, plus
    # the measured sampler price of a logit row). 0 makes the forward free.
    "VLLM_ADAPTIVE_VERIFICATION_FILL_COST_RATIO": lambda: float(
        os.getenv("VLLM_ADAPTIVE_VERIFICATION_FILL_COST_RATIO", "0.5")
    ),
    "VLLM_DP_LB_TOKEN_AWARE": lambda: bool(
        int(os.getenv("VLLM_DP_LB_TOKEN_AWARE", "0"))
    ),
    # With several API servers on one host, let them share their per-engine
    # in-flight and pending-prefill figures through shared memory, so each routes
    # from every server's dispatches rather than its own scaled by the server
    # count. Default: off.
    "VLLM_DP_LB_SHARED_LOAD": lambda: bool(
        int(os.getenv("VLLM_DP_LB_SHARED_LOAD", "0"))
    ),
    # With VLLM_DP_LB_TOKEN_AWARE: how many pending prefill tokens weigh as much
    # as one waiting/running request in an engine's score.
    "VLLM_DP_LB_PREFILL_TOKENS_PER_REQUEST": lambda: int(
        os.getenv("VLLM_DP_LB_PREFILL_TOKENS_PER_REQUEST", "2048")
    ),
    # With VLLM_DP_LB_TOKEN_AWARE: the most requests one engine's pending
    # prefill may weigh, so a single long prompt cannot make that engine
    # unroutable for the length of its prefill. The default bounds it at four
    # requests. Raise it when long prompts are rare and the other ranks have
    # spare capacity: with 2048 tokens per request, four requests saturate at
    # 8K tokens, so every longer prompt scores alike and the router cannot tell
    # a 16K prompt from a 128K one. 0 removes the cap.
    "VLLM_DP_LB_MAX_PENDING_REQUESTS": lambda: float(
        os.getenv("VLLM_DP_LB_MAX_PENDING_REQUESTS", "4")
    ),
    # Time budget in milliseconds of one scheduler step. When positive, the
    # scheduler caps the prefill tokens a step carries so the modelled step time
    # stays within it: fixed + per_token * (decode + prefill tokens)
    # + per_token_context * prefill * (context + prefill / 2). 0 keeps the
    # fixed max_num_batched_tokens cap. The cost coefficients below have no
    # defaults to guess from and must be fitted on the deployment.
    "VLLM_PREFILL_STEP_BUDGET_MS": lambda: float(
        os.getenv("VLLM_PREFILL_STEP_BUDGET_MS", "0")
    ),
    # Step time independent of the token count, in milliseconds.
    "VLLM_PREFILL_COST_FIXED_MS": lambda: float(
        os.getenv("VLLM_PREFILL_COST_FIXED_MS", "0")
    ),
    # Milliseconds one token adds to a step (required when the budget is set).
    "VLLM_PREFILL_COST_MS_PER_TOKEN": lambda: float(
        os.getenv("VLLM_PREFILL_COST_MS_PER_TOKEN", "0")
    ),
    # Milliseconds a prefill token adds per token of context it attends over.
    # 0 models a cost independent of the context length.
    "VLLM_PREFILL_COST_MS_PER_TOKEN_CONTEXT": lambda: float(
        os.getenv("VLLM_PREFILL_COST_MS_PER_TOKEN_CONTEXT", "0")
    ),
    # Fewest prefill tokens a step with a time budget still carries, so a
    # prefill advances when decodes alone fill the budget. Across data parallel
    # ranks the chunk size is the group's smallest, agreed with the DP state
    # sync, so a step does not wait on one rank's longer chunk.
    "VLLM_PREFILL_MIN_CHUNK_TOKENS": lambda: int(
        os.getenv("VLLM_PREFILL_MIN_CHUNK_TOKENS", "256")
    ),
    # With VLLM_PREFILL_STEP_BUDGET_MS: size every step's prefill chunk to fill
    # the step to a shared token target instead of pricing it with the cost
    # model. A rank takes `target - its decode tokens` of prefill, so ranks end
    # their steps together and a rank with few decodes fills the room it would
    # pad. The budget is then the step period the target steers toward. A chunk
    # is still capped by what its attention over the context costs in the
    # budget left after the target's token cost, so a rank with a long context
    # does not hold the others to its chunk, and they do not hold it to theirs.
    # With VLLM_PREFILL_TPOT_TARGET_MS set, chunks are sized by that decode
    # latency target instead, and no step budget or token target is used.
    "VLLM_PREFILL_FILL_TARGET": lambda: bool(
        int(os.getenv("VLLM_PREFILL_FILL_TARGET", "0"))
    ),
    # Starting value of that target in tokens; 0 is a quarter of
    # --max-num-batched-tokens.
    "VLLM_PREFILL_TARGET_INIT_TOKENS": lambda: int(
        os.getenv("VLLM_PREFILL_TARGET_INIT_TOKENS", "0")
    ),
    # How often a background thread moves the target toward the budget, in
    # milliseconds. The scheduler only reads the current value; the cost fit
    # round moves the target from the merged steps of the DP group as well.
    "VLLM_PREFILL_TARGET_UPDATE_MS": lambda: float(
        os.getenv("VLLM_PREFILL_TARGET_UPDATE_MS", "200")
    ),
    # With VLLM_PREFILL_FILL_TARGET: the step period the target steers toward
    # while the recent steps carry decode tokens, so a long prefill is split
    # into steps that leave the decodes waiting for this period rather than the
    # whole budget. With no decodes in the recent steps it steers toward the
    # budget again, where a bigger chunk costs nothing else. 0 (default) uses
    # the budget in both cases.
    "VLLM_PREFILL_TARGET_DECODE_MS": lambda: float(
        os.getenv("VLLM_PREFILL_TARGET_DECODE_MS", "0")
    ),
    # With VLLM_PREFILL_FILL_TARGET: size prefill chunks by one decode latency
    # target instead of the token target. While any request on the rank is
    # decoding, a step's chunk is the largest whose modelled step time (the
    # VLLM_PREFILL_COST_* model, kept current by VLLM_PREFILL_COST_FIT) keeps a
    # decoding request's step-to-step interval within this many milliseconds;
    # under PP that interval spans one step per decode microbatch, so a step
    # gets this target over their count. With no request decoding, a step takes
    # up to --max-num-batched-tokens, since nobody waits on it. The DP group
    # agrees on its smallest cap, so a rank without decodes does not hold
    # another rank's decodes. Replaces VLLM_PREFILL_STEP_BUDGET_MS and
    # VLLM_PREFILL_TARGET_DECODE_MS for chunk sizing. With speculative decoding
    # the per-token TPOT is this interval over the tokens a step accepts.
    # 0 (default) keeps the token target.
    # With VLLM_PREFILL_FILL_TARGET: the fewest prefill tokens a step's chunk
    # may be cut to. The token target never drops below it (it then moves
    # between this and its ceiling, the largest captured prefill graph or
    # --max-num-batched-tokens), and neither the decodes of a step, the
    # attention cost of a long context, nor the TPOT target cuts a chunk below
    # it, except that under a TPOT target the floor never makes a step's
    # modelled time longer than the whole target. 0 (default) keeps the floors
    # of VLLM_PREFILL_MIN_CHUNK_TOKENS (chunks) and twice that, at least 512
    # (the token target).
    "VLLM_PREFILL_FILL_MIN_TOKENS": lambda: int(
        os.getenv("VLLM_PREFILL_FILL_MIN_TOKENS", "0")
    ),
    "VLLM_PREFILL_TPOT_TARGET_MS": lambda: float(
        os.getenv("VLLM_PREFILL_TPOT_TARGET_MS", "0")
    ),
    # Adaptive compute fairness between local prefill and decode. The value is
    # the target fraction of contended model-execution time for prefill:
    # "auto", a number strictly between 0 and 1, or off/empty for the default
    # scheduler behavior. The matching CLI flag is --prefill-compute-share and
    # wins over this value when both are set.
    "VLLM_PREFILL_COMPUTE_SHARE": lambda: os.getenv("VLLM_PREFILL_COMPUTE_SHARE", ""),
    # Response half-life of the automatic share: "smooth" (2 s), "responsive"
    # (0.5 s), or a positive number of seconds. Only valid with share "auto".
    "VLLM_PREFILL_COMPUTE_HALF_LIFE": lambda: os.getenv(
        "VLLM_PREFILL_COMPUTE_HALF_LIFE", ""
    ),
    # Decode step interval, in milliseconds, above which the share is
    # enforced. 0 (the default) always enforces it. The interval is measured
    # between decode completions while decode stays runnable, so prefill-only
    # idle time does not count as decode latency.
    "VLLM_PREFILL_COMPUTE_DECODE_MS": lambda: os.getenv(
        "VLLM_PREFILL_COMPUTE_DECODE_MS", ""
    ),
    # Data parallel, V2 model runner: run a step eager instead of on a
    # PIECEWISE CUDA graph when the graph would pad at least this many rows
    # over the whole DP group. A graph pads every rank to the largest rank's
    # graph size G, and every padded row is carried by each MoE all-gather and
    # combine; eager runs each rank at its own graph-grid size instead, for a
    # roughly fixed launch cost. The group's padding is
    # `dp_size * G - sum(grid size of each rank's tokens)`, computed from the
    # DP all-reduce so every rank decides alike. FULL decode graphs are never
    # skipped. Set it to the launch cost over the per-row transfer cost of a
    # step (about 4096 on PCIe SM120 with DP4); 0 (default) disables it.
    "VLLM_DP_EAGER_PAD_TOKENS": lambda: int(os.getenv("VLLM_DP_EAGER_PAD_TOKENS", "0")),
    # With VLLM_PREFILL_STEP_BUDGET_MS: fit the cost model's three coefficients
    # (the VLLM_PREFILL_COST_* values are then the starting point, and the fit
    # only keeps them valid) to the measured step periods while
    # serving. Across data parallel ranks the steps are exchanged over an
    # asynchronous CPU collective, so every rank installs the same coefficients
    # at the same step. Default: off.
    "VLLM_PREFILL_COST_FIT": lambda: bool(int(os.getenv("VLLM_PREFILL_COST_FIT", "0"))),
    # Steps between two fits (and, across ranks, between the exchanges). Must be
    # equal on every DP rank.
    "VLLM_PREFILL_COST_FIT_INTERVAL": lambda: int(
        os.getenv("VLLM_PREFILL_COST_FIT_INTERVAL", "64")
    ),
    # With VLLM_PREFILL_COST_FIT: log each fit round whose coefficients moved
    # by more than 5%. Default: on; set to 0 to keep the log quiet.
    "VLLM_PREFILL_COST_FIT_LOG": lambda: bool(
        int(os.getenv("VLLM_PREFILL_COST_FIT_LOG", "1"))
    ),
    # Deprecated: use --keep-alive-on-engine-death instead.
    # This environment variable will be removed in v0.36.0.
    # If set, the OpenAI API server will stay alive even after the underlying
    # AsyncLLMEngine errors and stops serving requests
    "VLLM_KEEP_ALIVE_ON_ENGINE_DEATH": lambda: bool(
        int(os.getenv("VLLM_KEEP_ALIVE_ON_ENGINE_DEATH", "0"))
    ),
    # Deprecated: use --allow-long-max-model-len instead.
    # This environment variable will be removed in v0.38.0.
    # If the env var VLLM_ALLOW_LONG_MAX_MODEL_LEN is set, it allows
    # the user to specify a max sequence length greater than
    # the max length derived from the model's config.json.
    # To enable this, set VLLM_ALLOW_LONG_MAX_MODEL_LEN=1.
    "VLLM_ALLOW_LONG_MAX_MODEL_LEN": lambda: (
        os.environ.get("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "0").strip().lower()
        in ("1", "true")
    ),
    "VLLM_TEST_FORCE_LOAD_FORMAT": lambda: os.getenv(
        "VLLM_TEST_FORCE_LOAD_FORMAT", "dummy"
    ),
    # Queue size for fastsafetensors ParallelLoader pipelined weight
    # loading. Peak load-time VRAM is roughly
    # model_weights + (2 + queue_size) * chunk_size, where a chunk is a
    # shard, or part of one for shards over 5 GiB.
    # Default 0 preserves the non-pipelined memory footprint so this
    # change does not shrink the loadable-model envelope. Set to 1
    # (or higher) to overlap producing the next shard's device buffer
    # with the consumer copying the current shard into model params,
    # at the cost of `queue_size` extra chunk-sized buffers resident
    # at peak during loading.
    "VLLM_FASTSAFETENSORS_QUEUE_SIZE": lambda: int(
        os.getenv("VLLM_FASTSAFETENSORS_QUEUE_SIZE", "0")
    ),
    # Timeout in seconds for keeping HTTP connections alive in API server
    "VLLM_HTTP_TIMEOUT_KEEP_ALIVE": lambda: int(
        os.environ.get("VLLM_HTTP_TIMEOUT_KEEP_ALIVE", "5")
    ),
    # Maximum request body size in bytes accepted by the HTTP API server; 0
    # removes the limit. Only enforced by the Rust frontend; the Python
    # frontend has no limit.
    "VLLM_HTTP_MAX_REQUEST_BODY_SIZE": lambda: int(
        os.environ.get("VLLM_HTTP_MAX_REQUEST_BODY_SIZE", str(32 * 1024 * 1024))
    ),
    # Maximum allowed value for the `n` sampling parameter (number of output
    # sequences per request). Limits resource consumption to prevent
    # denial-of-service via excessively large fan-out. Default: 16384.
    "VLLM_MAX_N_SEQUENCES": lambda: int(
        os.environ.get("VLLM_MAX_N_SEQUENCES", "16384")
    ),
    # Maximum number of prompts allowed in a single /v1/completions request
    # when the prompt field is a list. Prevents unbounded fan-out of engine
    # requests from a single API call. Default: 1024.
    "VLLM_MAX_COMPLETION_PROMPTS": lambda: int(
        os.environ.get("VLLM_MAX_COMPLETION_PROMPTS", "1024")
    ),
    # Maximum number of stop strings allowed in a single request.
    "VLLM_MAX_STOP_STRINGS": lambda: int(os.environ.get("VLLM_MAX_STOP_STRINGS", "4")),
    # Maximum number of stop token IDs allowed in a single request.
    "VLLM_MAX_STOP_TOKEN_IDS": lambda: int(
        os.environ.get("VLLM_MAX_STOP_TOKEN_IDS", "128")
    ),
    # Maximum number of tokens allowed for /tokenize, /detokenize, and
    # /v1/messages/count_tokens requests. Defaults to max(max_model_len * 2, 131072);
    # set <= 0 to disable. The --max-tokenize-tokens CLI flag takes precedence.
    "VLLM_MAX_TOKENIZE_TOKENS": lambda: (
        int(val)
        if (val := os.environ.get("VLLM_MAX_TOKENIZE_TOKENS", "").strip())
        else None
    ),
    # Maximum number of bad-word token sequences generated per request.
    "VLLM_MAX_NUM_BAD_WORDS": lambda: int(
        os.environ.get("VLLM_MAX_NUM_BAD_WORDS", "128")
    ),
    # Maximum total number of bad-word tokens (summed across all bad words)
    # allowed per request. Bounds the per-request GPU buffer width.
    "VLLM_MAX_BAD_WORDS_TOTAL_TOKENS": lambda: int(
        os.environ.get("VLLM_MAX_BAD_WORDS_TOTAL_TOKENS", "1024")
    ),
    # a list of plugin names to load, separated by commas.
    # if this is not set, it means all plugins will be loaded
    # if this is set to an empty string, no plugins will be loaded
    "VLLM_PLUGINS": lambda: (
        None
        if "VLLM_PLUGINS" not in os.environ
        else os.environ["VLLM_PLUGINS"].split(",")
    ),
    # a local directory to look in for unrecognized LoRA adapters.
    # only works if plugins are enabled and
    # VLLM_ALLOW_RUNTIME_LORA_UPDATING is enabled.
    "VLLM_LORA_RESOLVER_CACHE_DIR": lambda: os.getenv(
        "VLLM_LORA_RESOLVER_CACHE_DIR", None
    ),
    # A remote HF repo(s) containing one or more LoRA adapters, which
    # may be downloaded and leveraged as needed. Only works if plugins
    # are enabled and VLLM_ALLOW_RUNTIME_LORA_UPDATING is enabled.
    # Values should be comma separated.
    "VLLM_LORA_RESOLVER_HF_REPO_LIST": lambda: os.getenv(
        "VLLM_LORA_RESOLVER_HF_REPO_LIST", None
    ),
    # If set, vLLM will use Triton implementations of AWQ.
    "VLLM_USE_TRITON_AWQ": lambda: bool(int(os.getenv("VLLM_USE_TRITON_AWQ", "0"))),
    # If set, monkey-patch triton.runtime.autotuner.Autotuner.run to skip
    # benchmarking and select the first valid config (walking past invalid
    # ones). Used to eliminate autotuning variability when measuring kernel
    # performance and applied before running any kernel.
    "VLLM_TRITON_FORCE_FIRST_CONFIG": lambda: (
        os.environ.get("VLLM_TRITON_FORCE_FIRST_CONFIG", "0").strip().lower()
        in ("1", "true")
    ),
    # Maximum compiler threads per worker for registered CUDA Triton JIT warmup.
    # Set to 1 for serial warmup. Does not affect runtime JIT or autotuning.
    "VLLM_TRITON_JIT_WARMUP_NUM_THREADS": lambda: int(
        os.getenv("VLLM_TRITON_JIT_WARMUP_NUM_THREADS", "4")
    ),
    # If set, allow loading or unloading lora adapters in runtime,
    "VLLM_ALLOW_RUNTIME_LORA_UPDATING": lambda: (
        os.environ.get("VLLM_ALLOW_RUNTIME_LORA_UPDATING", "0").strip().lower()
        in ("1", "true")
    ),
    # We assume drivers can report p2p status correctly.
    # If the program hangs when using custom allreduce,
    # potantially caused by a bug in the driver (535 series),
    # if might be helpful to set VLLM_SKIP_P2P_CHECK=0
    # so that vLLM can verify if p2p is actually working.
    # See https://github.com/vllm-project/vllm/blob/a9b15c606fea67a072416ea0ea115261a2756058/vllm/distributed/device_communicators/custom_all_reduce_utils.py#L101-L108 for details. # noqa
    "VLLM_SKIP_P2P_CHECK": lambda: os.getenv("VLLM_SKIP_P2P_CHECK", "1") == "1",
    # How a PP stage sends its intermediate tensors to the next stage (with CUDA
    # copy engines, also the last stage's sampled and draft tokens to the other
    # stages).
    # "copy_engine" uses copy engines instead of NCCL kernels: CUDA copy engines
    # over NVLink, or SDMA engines over xGMI on ROCm gfx950. It needs each PP
    # chain's GPUs directly connected: on one node, or with CUDA across nodes in
    # one multi-node NVLink domain with an IMEX channel. On one node, CUDA also
    # takes it over PCIe, synchronizing with interprocess events and carrying the
    # broadcasts only under DP > 1. It fails startup otherwise.
    # "auto" never picks the PCIe path. "mori_io" (ROCm, needs MoRI) writes them
    # into receive slots pre-registered on the next stage with MoRI-IO: over
    # xGMI on one node, over RDMA across nodes, for any PP size. "auto" uses
    # copy engines when every rank can, and NCCL otherwise; on ROCm it keeps
    # NCCL.
    "VLLM_PP_TRANSPORT": env_with_choices(
        "VLLM_PP_TRANSPORT", "auto", ["auto", "nccl", "copy_engine", "mori_io"]
    ),
    # List of quantization kernels that should be disabled, used for testing
    # and performance comparisons. Currently only affects MPLinearKernel
    # selection
    # (kernels: MacheteLinearKernel, MarlinLinearKernel, HummingLinearKernel)
    "VLLM_DISABLED_KERNELS": lambda: (
        []
        if "VLLM_DISABLED_KERNELS" not in os.environ
        else os.environ["VLLM_DISABLED_KERNELS"].split(",")
    ),
    # Selects hw-agnostic layers for HF transformer backend
    "VLLM_USE_HW_AGNOSTIC": lambda: (
        os.getenv("VLLM_USE_HW_AGNOSTIC", "False").lower() in ("true", "1")
    ),
    "VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE": lambda: bool(
        int(os.getenv("VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE", "1"))
    ),
    # Select the GDN MTP decode implementation. "cuda" uses the fused decode
    # kernel where supported and falls back to "triton" otherwise; setting it
    # explicitly to "cuda" raises when unsupported.
    "VLLM_GDN_DECODE_KERNEL": env_with_choices(
        "VLLM_GDN_DECODE_KERNEL",
        "cuda",
        ["cuda", "triton"],
        case_sensitive=False,
    ),
    # Disable pynccl (using torch.distributed instead)
    "VLLM_DISABLE_PYNCCL": lambda: (
        os.getenv("VLLM_DISABLE_PYNCCL", "False").lower() in ("true", "1")
    ),
    # Optional: enable external Oink custom ops (e.g., Blackwell RMSNorm).
    # Disabled by default.
    "VLLM_USE_OINK_OPS": lambda: (
        os.getenv("VLLM_USE_OINK_OPS", "False").lower() in ("true", "1")
    ),
    # Set to 1 to dequantize MXFP4 weights to BF16 once at load time and run as
    # a BF16 checkpoint (no per-step weight dequant). This improves emulation
    # latency at the cost of additional device memory. Default off.
    "VLLM_MXFP4_EMULATION_DEQUANT_AT_LOAD": lambda: (
        os.getenv("VLLM_MXFP4_EMULATION_DEQUANT_AT_LOAD", "False").lower()
        in ("true", "1")
    ),
    # On hardware without a native MXFP8 kernel (e.g. ROCm gfx942 / MI300), the
    # MXFP8 emulation path dequantizes weights MXFP8->BF16 once at load time and
    # runs as a BF16 checkpoint (no per-step dequant). Set to 0 to fall back to
    # per-step dequant: keeps the 1-byte MXFP8 weights (~half the weight memory)
    # at the cost of dequantizing every forward step (much slower). Default on.
    "VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD": lambda: (
        os.getenv("VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD", "True").lower()
        in ("true", "1")
    ),
    # GEMM runner the FlashInfer MXFP8 linear kernel passes to
    # `flashinfer.mm_mxfp8`. "cutlass" pins one runner and skips FlashInfer's
    # per-shape autotuner; "auto" lets it pick per shape (CUDA/ROCm `cudnn` on
    # SM12x, where it is 2-7x faster than the pinned CUTLASS runner for the
    # small-M decode GEMMs). See docs/configuration/env_vars.md.
    "VLLM_MXFP8_GEMM_BACKEND": lambda: os.getenv("VLLM_MXFP8_GEMM_BACKEND", "cutlass"),
    # Minimum tokens per forward for residual sequence parallelism in supported
    # models Default: 1024;
    "VLLM_RESIDUAL_SP_MIN_TOKENS": lambda: int(
        os.getenv("VLLM_RESIDUAL_SP_MIN_TOKENS", "1024")
    ),
    # Disable aiter ops unless specifically enabled.
    # Acts as a parent switch to enable the rest of the other operations.
    "VLLM_ROCM_USE_AITER": lambda: (
        os.getenv("VLLM_ROCM_USE_AITER", "False").lower() in ("true", "1")
    ),
    # Use AITER's CustomAllreduce as the custom-allreduce backend inside vLLM's
    # CudaCommunicator on ROCm. Also enables AITER AG/RS for DP communication.
    "VLLM_ROCM_USE_AITER_CUSTOM_AR": lambda: (
        os.getenv("VLLM_ROCM_USE_AITER_CUSTOM_AR", "True").lower() in ("true", "1")
    ),
    # Muse Spark on ROCm: dtype of the TP reduction before the post-expert norm.
    "VLLM_ROCM_MUSE_MOE_REDUCE_DTYPE": lambda: os.getenv(
        "VLLM_ROCM_MUSE_MOE_REDUCE_DTYPE", "fp32"
    ).lower(),
    # Muse Spark on ROCm: online-quantize routed experts ("" or "mxfp4"; first
    # and last layer stay BF16).
    "VLLM_ROCM_MUSE_MOE_ONLINE_QUANT": lambda: os.getenv(
        "VLLM_ROCM_MUSE_MOE_ONLINE_QUANT", ""
    ).lower(),
    # Muse Spark on ROCm with TP + expert parallelism: forwards of at least this
    # many tokens keep the residual stream sharded by token across the TP ranks.
    # Disabled by =0.
    "VLLM_ROCM_MUSE_SP_MIN_TOKENS": lambda: int(
        os.getenv(
            "VLLM_ROCM_MUSE_SP_MIN_TOKENS",
            os.getenv("VLLM_RESIDUAL_SP_MIN_TOKENS", "1024"),
        )
    ),
    # use aiter linear op if aiter ops are enabled
    # The following list of related ops
    # - scaled_mm (per-tensor / rowwise)
    # - use aiter tuned gemms for unquantized gemms
    "VLLM_ROCM_USE_AITER_LINEAR": lambda: (
        os.getenv("VLLM_ROCM_USE_AITER_LINEAR", "True").lower() in ("true", "1")
    ),
    "VLLM_ROCM_USE_AITER_LINEAR_HIPBMM": lambda: (
        os.getenv("VLLM_ROCM_USE_AITER_LINEAR_HIPBMM", "False").lower() in ("true", "1")
    ),
    # Whether to use aiter moe ops.
    # By default is enabled.
    # ROCm: re-quantize block-FP8 routed experts to MXFP4 at load (half the
    # expert bytes, aiter MXFP4 MoE kernels). _ACT picks the activation dtype:
    # a8w4 (fp8 per-token, FlyDSL interleaved kernels; default), a4w4 (MXFP4
    # activations, FlyDSL separated kernels) or a16w4 (bf16, aiter Triton).
    "VLLM_FP8_MOE_REQUANT": env_with_choices(
        "VLLM_FP8_MOE_REQUANT", "none", ["none", "mxfp4"], case_sensitive=False
    ),
    "VLLM_FP8_MOE_REQUANT_ACT": env_with_choices(
        "VLLM_FP8_MOE_REQUANT_ACT",
        "a8w4",
        ["a8w4", "a4w4", "a16w4"],
        case_sensitive=False,
    ),
    "VLLM_ROCM_USE_AITER_MOE": lambda: (
        os.getenv("VLLM_ROCM_USE_AITER_MOE", "True").lower() in ("true", "1")
    ),
    # Activation dtype for the Kimi-K3 SiTU MXFP4 MoE (AITER FlyDSL SiTUv2):
    # auto (= a4w4), a4w4, a8w4 or a16w4. Legacy 1/0 mean a4w4/a16w4.
    "VLLM_ROCM_USE_AITER_MOE_SITUV2": env_with_choices(
        "VLLM_ROCM_USE_AITER_MOE_SITUV2",
        "auto",
        ["auto", "a4w4", "a8w4", "a16w4", "0", "1"],
        case_sensitive=False,
    ),
    # Opt-in switch for a4w4 (FP4 activation) MoE on DeepSeek V4.1, AITER
    # MXFP4 backend. Default is a8w4 (FP8); set to "1" to enable a4w4
    # ("true" is not accepted -- only "0"/"1"). Raises if set for other
    # models.
    "VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4": lambda: maybe_convert_bool(
        os.getenv("VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4")
    ),
    # MoE sorting dispatch policy for AITER fused MoE kernels.
    #   0 = auto (default): single-pass for small batches, multi-pass
    #       for large batches
    #   1 = always single-pass: one kernel launch, no workspace,
    #       may be preferred for low-concurrency decode workloads
    #   2 = always multi-pass: can be faster for MoE-heavy models
    #       (e.g., +2-5% on Qwen3-Next, +1.5% on DeepSeek-V3 at TP4,
    #       see PR #39177 for benchmarks)
    "VLLM_ROCM_AITER_MOE_DISPATCH_POLICY": lambda: int(
        os.getenv("VLLM_ROCM_AITER_MOE_DISPATCH_POLICY", "0")
    ),
    # use aiter rms norm op if aiter ops are enabled.
    "VLLM_ROCM_USE_AITER_RMSNORM": lambda: (
        os.getenv("VLLM_ROCM_USE_AITER_RMSNORM", "True").lower() in ("true", "1")
    ),
    # Whether to use aiter mla ops.
    # By default is enabled.
    "VLLM_ROCM_USE_AITER_MLA": lambda: (
        os.getenv("VLLM_ROCM_USE_AITER_MLA", "True").lower() in ("true", "1")
    ),
    # Small-head (<16) AITER MLA decode kernel selection. Small head counts
    # (e.g. Kimi-K3: 12 heads/rank at TP8, 6 at TP16) can decode either through
    # the Gluon small-head kernel or through the padded persistent-scheduling
    # (PS) ASM kernel. "auto" (default) keeps Gluon for head counts that divide
    # 16 where a Gluon build exists (gfx950/CDNA4) and otherwise uses the padded
    # PS ASM decode; "gluon" forces the Gluon path wherever a build exists;
    # "asm" forces the padded PS ASM decode. On gfx942/CDNA3 there is no Gluon
    # build, so the ASM path is always used regardless of this setting.
    "VLLM_ROCM_AITER_MLA_ASM_PADDING": env_with_choices(
        "VLLM_ROCM_AITER_MLA_ASM_PADDING",
        "auto",
        ["auto", "gluon", "asm"],
        case_sensitive=False,
    ),
    # Whether to use aiter mha ops.
    # By default is enabled.
    "VLLM_ROCM_USE_AITER_MHA": lambda: (
        os.getenv("VLLM_ROCM_USE_AITER_MHA", "True").lower() in ("true", "1")
    ),
    # Whether sparse MLA prefill and decode run on aiter's Triton kernel, which
    # reads the KV cache as stored (bf16 or fp8, paged or flat). Used by the
    # ROCM_AITER_MLA_SPARSE backend (DeepSeek V3.2, GLM-5.x) and DeepSeek
    # V4 / V4.1. gfx950 only. By default is disabled.
    "VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA": lambda: (
        os.getenv("VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA", "False").lower()
        in ("true", "1")
    ),
    # Run the sparse MLA calls the FlyDSL kernel accepts (bf16 q, fp8_ds_mla
    # cache, no sinks: Kimi-K3.1 DSA) on it instead of Triton; others stay on
    # Triton. gfx950 only. Disabled by default.
    "VLLM_ROCM_USE_AITER_FLYDSL_SPARSE_MLA": lambda: (
        os.getenv("VLLM_ROCM_USE_AITER_FLYDSL_SPARSE_MLA", "False").lower()
        in ("true", "1")
    ),
    # Smallest query batch VLLM_ROCM_USE_AITER_FLYDSL_SPARSE_MLA sends to the
    # FlyDSL kernel; smaller ones (decode) stay on Triton, which is faster
    # there. 160 is the measured gfx950 crossover for 2048-key rows, H 8..16.
    "VLLM_ROCM_AITER_FLYDSL_SPARSE_MLA_MIN_TOKENS": lambda: int(
        os.getenv("VLLM_ROCM_AITER_FLYDSL_SPARSE_MLA_MIN_TOKENS", "160")
    ),
    # Context-token workspace budget per iteration in ROCM_AITER_FA chunked
    # extend attention (`extend_forward`). Raising this (e.g. 262144 on
    # 288 GiB MI355X, ~112 MiB workspace) collapses multi-pass 32K KV-gather
    # + merge_attn_states loops on long prefix-cached extends into 1-2 passes.
    # The workspace is allocated when the attention metadata builder is created,
    # after KV cache sizing, so leave room for it in --gpu-memory-utilization.
    "VLLM_ROCM_AITER_FA_CP_TOKENS_PER_ITER": lambda: int(
        os.getenv("VLLM_ROCM_AITER_FA_CP_TOKENS_PER_ITER", str(32 * 1024))
    ),
    # Whether to use aiter rope.
    # By default is disabled.
    "VLLM_ROCM_USE_AITER_TRITON_ROPE": lambda: (
        os.getenv("VLLM_ROCM_USE_AITER_TRITON_ROPE", "False").lower() in ("true", "1")
    ),
    # Whether to use aiter triton fp8 bmm kernel for MLA kv_b_proj.
    # By default is disabled: it re-quantizes the projection weights online,
    # regardless of the precision the checkpoint asked for.
    "VLLM_ROCM_USE_AITER_FP8BMM": lambda: (
        os.getenv("VLLM_ROCM_USE_AITER_FP8BMM", "False").lower() in ("true", "1")
    ),
    # Whether to use aiter triton fp4 bmm kernel for MLA kv_b_proj.
    # By default is disabled, for the same reason as the fp8 variant above.
    "VLLM_ROCM_USE_AITER_FP4BMM": lambda: (
        os.getenv("VLLM_ROCM_USE_AITER_FP4BMM", "False").lower() in ("true", "1")
    ),
    # Use AITER triton unified attention for V1 attention
    "VLLM_ROCM_USE_AITER_UNIFIED_ATTENTION": lambda: (
        os.getenv("VLLM_ROCM_USE_AITER_UNIFIED_ATTENTION", "False").lower()
        in ("true", "1")
    ),
    # Whether to use aiter fusion shared experts ops.
    # By default is disabled, except for GLM-5.x MXFP4 on gfx950 at TP4/TP8
    # (see GlmMoeDsaForCausalLM in vllm/model_executor/models/config.py).
    "VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS": lambda: (
        os.getenv("VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS", "False").lower()
        in ("true", "1")
    ),
    # Whether to use aiter triton kernels for gemm ops.
    # By default is enabled.
    "VLLM_ROCM_USE_AITER_TRITON_GEMM": lambda: (
        os.getenv("VLLM_ROCM_USE_AITER_TRITON_GEMM", "True").lower() in ("true", "1")
    ),
    # use rocm skinny gemms
    "VLLM_ROCM_USE_SKINNY_GEMM": lambda: (
        os.getenv("VLLM_ROCM_USE_SKINNY_GEMM", "True").lower() in ("true", "1")
    ),
    # Pad the fp8 weights to 256 bytes for ROCm
    "VLLM_ROCM_FP8_PADDING": lambda: bool(int(os.getenv("VLLM_ROCM_FP8_PADDING", "1"))),
    # Pad the weights for the moe kernel
    "VLLM_ROCM_MOE_PADDING": lambda: bool(int(os.getenv("VLLM_ROCM_MOE_PADDING", "1"))),
    # Whether to use the shuffled kv cache layout
    "VLLM_ROCM_SHUFFLE_KV_CACHE_LAYOUT": lambda: (
        os.getenv("VLLM_ROCM_SHUFFLE_KV_CACHE_LAYOUT", "False").lower() in ("true", "1")
    ),
    # Share DP-shared Engram host tables (EngramConfig.dp_shared_memory) as
    # HIP VMM host memory instead of /dev/shm. Disabled by default: on some
    # amdgpu drivers (e.g. 6.16.6) a peer's access to the imported memory
    # keeps it allocated after every process exits (ROCm/rocm-systems#13573).
    "VLLM_ROCM_ENGRAM_HIP_VMM": lambda: (
        os.getenv("VLLM_ROCM_ENGRAM_HIP_VMM", "False").lower() in ("true", "1")
    ),
    # Custom quick allreduce kernel for MI3* cards
    # Choice of quantization level: FP, INT8, INT6, INT4, INT3 or NONE
    # On PCIe-only TP4/TP8 groups, INT6 selects AITER's lossy FlyDSL ring with
    # INT6 reduce-scatter/all-gather codecs. INT4 selects the ring with AITER's
    # default codec pair (INT6 reduce-scatter and INT4 all-gather). Only
    # contiguous, 16-byte-aligned eager BF16 all-reduces of
    # VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB (default 4 MiB) or more use it.
    # Smaller payloads and graph capture use the other backends.
    # Recommended for large models to get allreduce
    "VLLM_ROCM_QUICK_REDUCE_QUANTIZATION": env_with_choices(
        "VLLM_ROCM_QUICK_REDUCE_QUANTIZATION",
        "NONE",
        ["FP", "INT8", "INT6", "INT4", "INT3", "NONE"],
    ),
    # Custom quick allreduce kernel for MI3* cards
    # Due to the lack of the bfloat16 asm instruction, bfloat16
    # kernels are slower than fp16,
    # If environment variable is set to 1, the input is converted to fp16
    "VLLM_ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16": lambda: (
        os.getenv("VLLM_ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16", "True").lower()
        in ("true", "1")
    ),
    # Custom quick allreduce kernel for MI3* cards.
    # Controls the maximum allowed number of data bytes(MB) for custom quick
    # allreduce communication.
    # Default: 2048 MB.
    # Data exceeding this size will use either custom allreduce or RCCL
    # communication.
    "VLLM_ROCM_QUICK_REDUCE_MAX_SIZE_BYTES_MB": lambda: maybe_convert_int(
        os.environ.get("VLLM_ROCM_QUICK_REDUCE_MAX_SIZE_BYTES_MB", None)
    ),
    # Custom quick allreduce kernel for MI3* cards.
    # Controls the minimum allowed number of data bytes(MB) required to use
    # custom quick allreduce communication.
    # If unset, HIP QuickReduce uses its built-in threshold table and the
    # FlyDSL PCIe route uses 4 MiB.
    "VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB": lambda: maybe_convert_int(
        os.environ.get("VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB", None)
    ),
    # Controls the minimum tensor size (KB, where 1 KB = 1024 bytes) required
    # to use the configured QuickReduce codec. Smaller tensors use FP
    # QuickReduce. This does not affect QuickReduce eligibility.
    "VLLM_ROCM_QUICK_REDUCE_QUANTIZATION_MIN_SIZE_KB": lambda: maybe_convert_int(
        os.environ.get("VLLM_ROCM_QUICK_REDUCE_QUANTIZATION_MIN_SIZE_KB", None)
    ),
    # Enable parallel decode top-16 selection for the MiniMax-M3.1 NVFP4
    # indexer on ROCm gfx950 (MI355X). Set to 1 to enable; disabled by default.
    # Uses runtime shape metadata for mixed batches. FP8 indexers (including
    # mono decode) bypass this path. Requires an image containing this kernel;
    # select the recipe's parallel_topk feature or set this variable explicitly.
    "VLLM_ROCM_PARALLEL_INDEX_TOPK": lambda: (
        os.getenv("VLLM_ROCM_PARALLEL_INDEX_TOPK", "0") == "1"
    ),
    # FP8 ViT attention on ROCm with the AITER backend
    # (--mm-encoder-attn-dtype fp8). 128 zero-pads Q/K/V head_dims below 128
    # to 128 and runs AITER's asm FP8 head_dim-128 kernel instead of its CK-tile
    # kernel (validated on gfx950 with head_dim 80 only; gfx942 is unmeasured).
    # 16 (default; empty or 0 also mean 16) pads only to a multiple of 16.
    # Other values are rejected.
    # Opt-in: it only pays off for large images (break-even about 5k patches
    # per single-image pass; 768x1024 is 0.86x vs BF16 on MI350X, 2048x1600
    # 1.72x). Remove it once AITER has a native head_dim-80 asm FP8 kernel.
    "VLLM_ROCM_VIT_FP8_PAD_HEAD_DIM": lambda: (
        int(
            env_with_choices(
                "VLLM_ROCM_VIT_FP8_PAD_HEAD_DIM", "16", ["", "0", "16", "128"]
            )()
            or 16
        )
        or 16
    ),
    # If set, enable multiprocessing in LLM for the V1 code path.
    "VLLM_ENABLE_V1_MULTIPROCESSING": lambda: bool(
        int(os.getenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1"))
    ),
    "VLLM_LOG_BATCHSIZE_INTERVAL": lambda: float(
        os.getenv("VLLM_LOG_BATCHSIZE_INTERVAL", "-1")
    ),
    "VLLM_DISABLE_COMPILE_CACHE": disable_compile_cache,
    # If set to "0", disable LayerName opaque type for layer_name
    # parameters in custom ops.
    "VLLM_USE_LAYERNAME": lambda: bool(int(os.getenv("VLLM_USE_LAYERNAME", "1"))),
    # Which frontend `vllm serve` runs: "1" the Rust frontend binary, "0" the
    # Python API server process(es), and "auto" (the default) the Rust frontend
    # when it can serve the configuration and the Python frontend otherwise,
    # with the choice and its reason logged.
    "VLLM_USE_RUST_FRONTEND": _use_rust_frontend,
    # If set, use the packaged Rust client for `vllm bench serve`.
    "VLLM_USE_RUST_BENCH": lambda: bool(int(os.getenv("VLLM_USE_RUST_BENCH", "0"))),
    # Path to the vllm-rs binary. Defaults to "auto" which discovers the
    # binary installed with the vllm package. Used when VLLM_USE_RUST_FRONTEND is
    # 1 or auto, or VLLM_USE_RUST_BENCH=1.
    "VLLM_RUST_FRONTEND_PATH": lambda: _resolve_rust_cli_path(),
    # If set, vllm will run in development mode, which will enable
    # some additional endpoints for developing and debugging,
    # e.g. `/reset_prefix_cache`, and default `--enable-scale-out` to on
    "VLLM_SERVER_DEV_MODE": lambda: bool(int(os.getenv("VLLM_SERVER_DEV_MODE", "0"))),
    # If set, expose deployment details through the API: the exact version and
    # commit, parallelism in `system_fingerprint`, `vllm:cache_config_info`,
    # KV connector metrics, and `/server_info`. Disabled by default so that
    # clients cannot fingerprint the deployment.
    "VLLM_EXPOSE_DEPLOYMENT_INFO": lambda: bool(
        int(os.getenv("VLLM_EXPOSE_DEPLOYMENT_INFO", "0"))
    ),
    # Controls the maximum number of requests to handle in a
    # single asyncio task when processing per-token outputs in the
    # V1 AsyncLLM interface. It is applicable when handling a high
    # concurrency of streaming requests.
    # Setting this too high can result in a higher variance of
    # inter-message latencies. Setting it too low can negatively impact
    # TTFT and overall throughput.
    "VLLM_V1_OUTPUT_PROC_CHUNK_SIZE": lambda: int(
        os.getenv("VLLM_V1_OUTPUT_PROC_CHUNK_SIZE", "128")
    ),
    # If set, vLLM will disable the MLA attention optimizations.
    "VLLM_MLA_DISABLE": lambda: bool(int(os.getenv("VLLM_MLA_DISABLE", "0"))),
    # Number of GPUs per worker in Ray, if it is set to be a fraction,
    # it allows ray to schedule multiple actors on a single GPU,
    # so that users can colocate other actors on the same GPUs as vLLM.
    "VLLM_RAY_PER_WORKER_GPUS": lambda: float(
        os.getenv("VLLM_RAY_PER_WORKER_GPUS", "1.0")
    ),
    # Bundle indices for Ray, if it is set, it can control precisely
    # which indices are used for the Ray bundle, for every worker.
    # Format: comma-separated list of integers, e.g. "0,1,2,3"
    "VLLM_RAY_BUNDLE_INDICES": lambda: os.getenv("VLLM_RAY_BUNDLE_INDICES", ""),
    # In some system, find_loaded_library() may not work. So we allow users to
    # specify the path through environment variable VLLM_CUDART_SO_PATH.
    "VLLM_CUDART_SO_PATH": lambda: os.getenv("VLLM_CUDART_SO_PATH", None),
    # Rank of the process in the data parallel setting
    "VLLM_DP_RANK": lambda: int(os.getenv("VLLM_DP_RANK", "0")),
    # Rank of the process in the data parallel setting.
    # Defaults to VLLM_DP_RANK when not set.
    "VLLM_DP_RANK_LOCAL": lambda: int(
        os.getenv("VLLM_DP_RANK_LOCAL", sys.modules[__name__].VLLM_DP_RANK)
    ),
    # World size of the data parallel setting
    "VLLM_DP_SIZE": lambda: int(os.getenv("VLLM_DP_SIZE", "1")),
    # IP address of the master node in the data parallel setting
    "VLLM_DP_MASTER_IP": lambda: os.getenv("VLLM_DP_MASTER_IP", "127.0.0.1"),
    # Port of the master node in the data parallel setting
    "VLLM_DP_MASTER_PORT": lambda: int(os.getenv("VLLM_DP_MASTER_PORT", "0")),
    # Randomize inputs during dummy runs when using Data Parallel
    "VLLM_RANDOMIZE_DP_DUMMY_INPUTS": lambda: (
        os.environ.get("VLLM_RANDOMIZE_DP_DUMMY_INPUTS", "0") == "1"
    ),
    # Strategy to pack the data parallel ranks for Ray.
    # Available options:
    # - "fill":
    #   for DP master node, allocate exactly data-parallel-size-local DP ranks,
    #   for non-master nodes, allocate as many DP ranks as can fit;
    # - "strict":
    #   allocate exactly data-parallel-size-local DP ranks to each picked node;
    # - "span":
    #   Should be used only when a single DP rank requires multiple nodes.
    #   allocate one DP rank over as many nodes as required for set world_size;
    # This environment variable is ignored if data-parallel-backend is not Ray.
    "VLLM_RAY_DP_PACK_STRATEGY": lambda: os.getenv(
        "VLLM_RAY_DP_PACK_STRATEGY", "strict"
    ),
    # Optional comma-separated list of node IPs that Ray data-parallel
    # placement groups may use. When set, create_dp_placement_groups only
    # considers these nodes (the DP master node is always included).
    # This environment variable is ignored if data-parallel-backend is not Ray.
    "VLLM_RAY_DP_PLACEMENT_NODE_IPS": lambda: os.getenv(
        "VLLM_RAY_DP_PLACEMENT_NODE_IPS", ""
    ),
    # Comma-separated *additional* prefixes of env vars to copy from the
    # driver to Ray workers.  These are merged with the built-in defaults
    # defined in ``vllm.ray.ray_env`` (VLLM_, etc.).  Example: "MYLIB_,OTHER_"
    "VLLM_RAY_EXTRA_ENV_VAR_PREFIXES_TO_COPY": lambda: os.getenv(
        "VLLM_RAY_EXTRA_ENV_VAR_PREFIXES_TO_COPY", ""
    ),
    # Comma-separated *additional* individual env var names to copy from
    # the driver to Ray workers.  Merged with the built-in defaults
    # defined in ``vllm.ray.ray_env`` (PYTHONHASHSEED).
    # Example: "MY_SECRET,MY_FLAG"
    "VLLM_RAY_EXTRA_ENV_VARS_TO_COPY": lambda: os.getenv(
        "VLLM_RAY_EXTRA_ENV_VARS_TO_COPY", ""
    ),
    # Use model_redirect to redirect the model name to a local folder.
    # `model_redirect` can be a json file mapping the model between
    # repo_id and local folder:
    # {"meta-llama/Llama-3.2-1B": "/tmp/Llama-3.2-1B"}
    # or a space separated values table file:
    # meta-llama/Llama-3.2-1B   /tmp/Llama-3.2-1B
    "VLLM_MODEL_REDIRECT_PATH": lambda: os.environ.get(
        "VLLM_MODEL_REDIRECT_PATH", None
    ),
    # Whether to use atomicAdd reduce in gptq/awq marlin kernel.
    "VLLM_MARLIN_USE_ATOMIC_ADD": lambda: (
        os.environ.get("VLLM_MARLIN_USE_ATOMIC_ADD", "0") == "1"
    ),
    # The online quantization dtype for humming kernel
    "VLLM_HUMMING_ONLINE_QUANT_CONFIG": lambda: maybe_convert_json_str_or_file(
        os.environ.get("VLLM_HUMMING_ONLINE_QUANT_CONFIG", None)
    ),
    # The activation dtype config for humming kernel. Explicit schemas disable
    # fallback unless the config includes "allow_fallback": true.
    "VLLM_HUMMING_INPUT_QUANT_CONFIG": lambda: maybe_convert_json_str_or_file(
        os.environ.get("VLLM_HUMMING_INPUT_QUANT_CONFIG", None)
    ),
    # Whether to use fp16 accumulator mma
    "VLLM_HUMMING_USE_F16_ACCUM": lambda: maybe_convert_bool(
        os.environ.get("VLLM_HUMMING_USE_F16_ACCUM", "0")
    ),
    # Whether to use indexed gemm for humming moe
    # if 1, force use indexed gemm
    # if 0, force use grouped gemm
    # if None, choose better gemm type automatically
    "VLLM_HUMMING_MOE_GEMM_TYPE": lambda: os.environ.get(
        "VLLM_HUMMING_MOE_GEMM_TYPE", None
    ),
    # Whether to use DeepEPLL kernels for NVFP4 quantization and dispatch method
    # only supported on Blackwell GPUs and with
    # https://github.com/deepseek-ai/DeepEP/pull/341
    "VLLM_DEEPEPLL_NVFP4_DISPATCH": lambda: bool(
        int(os.getenv("VLLM_DEEPEPLL_NVFP4_DISPATCH", "0"))
    ),
    # Whether to turn on the outlines cache for V1
    # This cache is unbounded and on disk, so it's not safe to use in
    # an environment with potentially malicious users.
    "VLLM_V1_USE_OUTLINES_CACHE": lambda: (
        os.environ.get("VLLM_V1_USE_OUTLINES_CACHE", "0") == "1"
    ),
    # Whether using Pathways
    "VLLM_TPU_USING_PATHWAYS": lambda: bool(
        "proxy" in os.getenv("JAX_PLATFORMS", "").lower()
    ),
    # Allow use of DeepGemm kernels for fused moe ops.
    "VLLM_USE_DEEP_GEMM": lambda: bool(int(os.getenv("VLLM_USE_DEEP_GEMM", "1"))),
    # Allow use of DeepGemm specifically for MoE fused ops (overrides only MoE).
    "VLLM_MOE_USE_DEEP_GEMM": lambda: bool(
        int(os.getenv("VLLM_MOE_USE_DEEP_GEMM", "1"))
    ),
    # Whether to use E8M0 scaling when DeepGEMM is used on Blackwell GPUs.
    "VLLM_USE_DEEP_GEMM_E8M0": lambda: bool(
        int(os.getenv("VLLM_USE_DEEP_GEMM_E8M0", "1"))
    ),
    # Whether to create TMA-aligned scale tensor when DeepGEMM is used.
    "VLLM_USE_DEEP_GEMM_TMA_ALIGNED_SCALES": lambda: bool(
        int(os.getenv("VLLM_USE_DEEP_GEMM_TMA_ALIGNED_SCALES", "1"))
    ),
    # Deprecated in favor of -tp.q_proj. Remove in v0.38.0.
    "VLLM_DCP_Q_REPLICATE": lambda: bool(int(os.getenv("VLLM_DCP_Q_REPLICATE", "0"))),
    # DeepGemm JITs the kernels on-demand. The warmup attempts to make DeepGemm
    # JIT all the required kernels before model execution so there is no
    # JIT'ing in the hot-path. However, this warmup increases the engine
    # startup time by a couple of minutes.
    # Available options:
    #  - "skip"  : Skip warmup.
    #  - "full"  : Warmup deepgemm by running all possible gemm shapes the
    #   engine could encounter.
    #  - "relax" : Select gemm shapes to run based on some heuristics. The
    #   heuristic aims to have the same effect as running all possible gemm
    #   shapes, but provides no guarantees.
    "VLLM_DEEP_GEMM_WARMUP": env_with_choices(
        "VLLM_DEEP_GEMM_WARMUP",
        "relax",
        [
            "skip",
            "full",
            "relax",
        ],
    ),
    # Whether to use fused grouped_topk used for MoE expert selection.
    "VLLM_USE_FUSED_MOE_GROUPED_TOPK": lambda: bool(
        int(os.getenv("VLLM_USE_FUSED_MOE_GROUPED_TOPK", "1"))
    ),
    # Skip cudagraph/DP padding tokens in the MoE path by forcing their expert
    # ids to -1 so the dispatch and experts drop them. Requires a MoE kernel that
    # treats topk_id == -1 as a skip sentinel. Grouped routers apply it too;
    # on ROCm AITER only with the model's opt-in under DeepEP v2.
    # Under DP, TRT-LLM block-FP8/MXFP8 monolithic MoE then takes vLLM's
    # routing instead of routing from logits; 0 restores the kernel's routing.
    "VLLM_MOE_SKIP_PADDING": lambda: bool(int(os.getenv("VLLM_MOE_SKIP_PADDING", "1"))),
    # DeepSeek-V4.1 on ROCm with the AITER MegaMoE experts: a directory to write
    # each DP rank's routed-expert load into (`expert_counts_dp<rank>.npz`,
    # rewritten every 60 s and at exit), the input of the expert placement
    # planner `python -m vllm.models.deepseek_v41.amd.expert_placement_plan`.
    # Empty: nothing is counted.
    "VLLM_DSV41_EXPERT_COUNTS": lambda: os.getenv("VLLM_DSV41_EXPERT_COUNTS", ""),
    # Step5 SP dense/shared MLPs: opt into TP-sharded weights with AG/RS
    # instead of replicated weights and local-token computation.
    "VLLM_STEP5_SHARD_SP_SHARED_EXPERT": lambda: bool(
        int(os.getenv("VLLM_STEP5_SHARD_SP_SHARED_EXPERT", "0"))
    ),
    # Kimi-K3 only. Under sequence-parallel MoE the dense and shared-expert MLPs
    # are replicated on every rank, so each rank streams the whole weight to
    # serve its own token shard. Shard them across TP instead: the MLP then
    # all-gathers the full token set, computes this rank's partial, and
    # reduce-scatters (which both sums across TP and restores the sequence
    # sharding). Trades weight bandwidth and resident memory for two collectives
    # per layer, so it only wins at low token counts: intended for decode
    # instances in a P/D disaggregated deployment, not for prefill or unified
    # serving.
    "VLLM_KIMI_K3_SHARD_SP_SHARED_EXPERT": lambda: bool(
        int(os.getenv("VLLM_KIMI_K3_SHARD_SP_SHARED_EXPERT", "0"))
    ),
    # Kimi K3 hybrid decode (TP attention + sequence-parallel MegaMoE layers with a
    # replicated shared expert): run each MoE layer through the DEP MoE schedule
    # (EpMoeLayer) up to its FRONT_MAX tokens per rank.
    "VLLM_KIMI_K3_HYBRID_EP_MOE": lambda: bool(
        int(os.getenv("VLLM_KIMI_K3_HYBRID_EP_MOE", "0"))
    ),
    # Kimi K3 specialized decode: the opt-in options for low-latency TP8 x DCP8
    # verify steps (DSpark k = 4, one to eight requests): the tensor-core sparse
    # decode, the DCP8 value spread, top-k digits and local split, the scorer
    # prefetch, 40-row query tiles, KdaSplitB and four-CTA KDA clusters, the o_proj
    # options and the TP8 x DCP8 target-logits HeadGather. Some change the
    # reduction order. Validated on GB300 only.
    "VLLM_KIMI_K3_LOW_LATENCY_DECODE": lambda: bool(
        int(os.getenv("VLLM_KIMI_K3_LOW_LATENCY_DECODE", "0"))
    ),
    # Kimi K3 only, and unrelated to the MoE flags above. Tap the pre-norm
    # AttnRes mixture, rather than the post-mixture sum, as the auxiliary
    # hidden state handed to a DFlash drafter. This changes the numerics the
    # speculator sees, so it is off by default while the effect is measured.
    "VLLM_KIMI_K3_AUX_ATTN_RES_STREAM": lambda: bool(
        int(os.getenv("VLLM_KIMI_K3_AUX_ATTN_RES_STREAM", "0"))
    ),
    # Use the SM100 BF16 GEMM-AR kernel for eligible Kimi-K3 row-parallel
    # attention projections. All TP ranks must belong to one NVLink domain.
    "VLLM_KIMI_K3_GEMM_AR": lambda: bool(int(os.getenv("VLLM_KIMI_K3_GEMM_AR", "1"))),
    # Fuse eligible sequence-parallel row-parallel projections with their TP
    # reduce-scatter using the SM100 BF16/MXFP8 GEMM-RS kernel (Kimi-K3
    # attention/shared-expert projections, DeepSeek-V4.1 ``wo_b``, Ergo
    # attention ``wo``). All TP ranks must belong to one NVLink domain.
    "VLLM_ENABLE_GEMM_RS": lambda: bool(int(os.getenv("VLLM_ENABLE_GEMM_RS", "0"))),
    # Allow use of FlashInfer FP8 block-scale GEMM for linear layers.
    # This uses TensorRT-LLM kernels and requires SM90+ (Hopper).
    "VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER": lambda: bool(
        int(os.getenv("VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER", "1"))
    ),
    # Force b12x FP4 MoE to use BF16 activations.
    "VLLM_B12X_MOE_FP4_FORCE_A16": lambda: bool(
        int(os.getenv("VLLM_B12X_MOE_FP4_FORCE_A16", "0"))
    ),
    # Forbid kernels that run a different activation quantization than the
    # checkpoint or quantization config requests (e.g. Marlin running FP8 W8A8
    # layers as W8A16). Otherwise such fallbacks are allowed with a warning.
    "VLLM_STRICT_QUANT_SCHEME": lambda: bool(
        int(os.getenv("VLLM_STRICT_QUANT_SCHEME", "0"))
    ),
    # Allow use of FlashInfer MxInt4 MoE kernels for fused moe ops.
    "VLLM_USE_FLASHINFER_MOE_INT4": lambda: bool(
        int(os.getenv("VLLM_USE_FLASHINFER_MOE_INT4", "0"))
    ),
    # Split Rubin NVFP4 MoE across locality domains. Requires cuda-bindings >= 13.4,
    # a PyTorch build with torch.cuda.execute_on_streams, and FlashInfer with
    # locality-domain MoE support (see vllm/distributed/localization.py).
    "VLLM_USE_LOCALITY_DOMAINS": lambda: bool(
        int(os.getenv("VLLM_USE_LOCALITY_DOMAINS", "0"))
    ),
    # Give each compute partition an equal share of all SMs, allowing remote SMs.
    "VLLM_MOE_LOCALIZE_BACKFILL": lambda: bool(
        int(os.getenv("VLLM_MOE_LOCALIZE_BACKFILL", "0"))
    ),
    # FlashInfer CuteDSL NVFP4 MoE only: with locality domains, overlap the
    # output memset with FC1 on an auxiliary stream.
    "VLLM_FLASHINFER_CUTEDSL_MOE_LOCALIZE_MEMSET_OVERLAP": lambda: bool(
        int(os.getenv("VLLM_FLASHINFER_CUTEDSL_MOE_LOCALIZE_MEMSET_OVERLAP", "1"))
    ),
    # FlashInfer CuteDSL NVFP4 MoE only: with locality domains, release the
    # full-width weight storage after sharding, disabling the full-width
    # fallback. EPLB uses the registered shards instead of the originals.
    "VLLM_FLASHINFER_CUTEDSL_MOE_LOCALIZE_FREE_FULL_WEIGHTS": lambda: bool(
        int(os.getenv("VLLM_FLASHINFER_CUTEDSL_MOE_LOCALIZE_FREE_FULL_WEIGHTS", "0"))
    ),
    # Control the cache sized used by the xgrammar compiler. The default
    # of 512 MB should be enough for roughly 1000 JSON schemas.
    # It can be changed with this variable if needed for some reason.
    "VLLM_XGRAMMAR_CACHE_MB": lambda: int(os.getenv("VLLM_XGRAMMAR_CACHE_MB", "512")),
    # Maximum time in seconds allowed for regex compilation in structured
    # output backends (xgrammar, outlines). Prevents ReDoS attacks where
    # adversarial patterns cause exponential DFA state-space explosion.
    # Set to 0 to disable the timeout (not recommended in production).
    "VLLM_REGEX_COMPILATION_TIMEOUT_S": lambda: int(
        os.getenv("VLLM_REGEX_COMPILATION_TIMEOUT_S", "5")
    ),
    # Control the threshold for msgspec to use 'zero copy' for
    # serialization/deserialization of tensors. Tensors below
    # this limit will be encoded into the msgpack buffer, and
    # tensors above will instead be sent via a separate message.
    # While the sending side still actually copies the tensor
    # in all cases, on the receiving side, tensors above this
    # limit will actually be zero-copy decoded. The unit is bytes.
    "VLLM_MSGPACK_ZERO_COPY_THRESHOLD": lambda: int(
        os.getenv("VLLM_MSGPACK_ZERO_COPY_THRESHOLD", "256")
    ),
    # If set, allow insecure serialization using pickle.
    # This is useful for environments where it is deemed safe to use the
    # insecure method and it is needed for some reason.
    "VLLM_ALLOW_INSECURE_SERIALIZATION": lambda: bool(
        int(os.getenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "0"))
    ),
    # Temporary: skip adding random suffix to internal request IDs. May be
    # needed for KV connectors that match request IDs across instances.
    "VLLM_DISABLE_REQUEST_ID_RANDOMIZATION": lambda: bool(
        int(os.getenv("VLLM_DISABLE_REQUEST_ID_RANDOMIZATION", "0"))
    ),
    # IP address used for NIXL handshake between remote agents.
    "VLLM_NIXL_SIDE_CHANNEL_HOST": lambda: os.getenv(
        "VLLM_NIXL_SIDE_CHANNEL_HOST", "localhost"
    ),
    # Port used for NIXL handshake between remote agents.
    "VLLM_NIXL_SIDE_CHANNEL_PORT": lambda: int(
        os.getenv("VLLM_NIXL_SIDE_CHANNEL_PORT", "5600")
    ),
    # Address the P2P KV-offload control socket binds to. Defaults to
    # ``localhost`` (loopback only); must be set to the node IP for
    # cross-host P2P so remote peers can reach the socket.
    "VLLM_P2P_SIDE_CHANNEL_HOST": lambda: os.getenv(
        "VLLM_P2P_SIDE_CHANNEL_HOST", "localhost"
    ),
    # Port the P2P KV-offload control socket binds to.
    "VLLM_P2P_SIDE_CHANNEL_PORT": lambda: int(
        os.getenv("VLLM_P2P_SIDE_CHANNEL_PORT", "5710")
    ),
    # Maximum number of concurrent P2P peer sessions. Limits ZMQ socket
    # consumption to prevent denial-of-service via unbounded peer
    # creation from client-supplied kv_transfer_params. Default: 128.
    "VLLM_P2P_MAX_PEERS": lambda: int(os.getenv("VLLM_P2P_MAX_PEERS", "128")),
    # Seconds to wait for a P2P peer handshake to complete (connected
    # but not yet ready). Sessions exceeding this deadline are reaped.
    # Prevents never-responding peers from accumulating indefinitely.
    "VLLM_P2P_HANDSHAKE_TIMEOUT_S": lambda: int(
        os.getenv("VLLM_P2P_HANDSHAKE_TIMEOUT_S", "30")
    ),
    # Seconds a P2P session may remain idle (no pending work, no
    # messages) before it is eligible for eviction. Idle eviction runs
    # only when remaining peer slots are within 8 of VLLM_P2P_MAX_PEERS.
    # Default: 300. Set to 0 to disable.
    "VLLM_P2P_IDLE_TIMEOUT_S": lambda: int(os.getenv("VLLM_P2P_IDLE_TIMEOUT_S", "300")),
    # Seconds a P2P WRITE may stay in progress before the source treats its
    # peer as faulted: no new WRITEs to it, and the session is torn down.
    # The stalled transfer and its pins are held until it stops. Default:
    # 20. Set to 0 to disable.
    "VLLM_P2P_TRANSFER_STALL_TIMEOUT_S": lambda: float(
        os.getenv("VLLM_P2P_TRANSFER_STALL_TIMEOUT_S", "20")
    ),
    # Optional EC control address override; otherwise use get_ip().
    "VLLM_EC_SIDE_CHANNEL_HOST": lambda: os.getenv("VLLM_EC_SIDE_CHANNEL_HOST", ""),
    # EC control base port plus DP index. Zero requests an OS-assigned port.
    "VLLM_EC_SIDE_CHANNEL_PORT": lambda: int(
        os.getenv("VLLM_EC_SIDE_CHANNEL_PORT", "0")
    ),
    # Per-request timeout (seconds) when a prefiller worker registers with
    # the Mooncake bootstrap server.
    "VLLM_MOONCAKE_CONNECTOR_TIMEOUT": lambda: float(
        os.getenv("VLLM_MOONCAKE_CONNECTOR_TIMEOUT", "30.0")
    ),
    # Port used for Mooncake handshake between remote agents.
    "VLLM_MOONCAKE_BOOTSTRAP_PORT": lambda: int(
        os.getenv("VLLM_MOONCAKE_BOOTSTRAP_PORT", "8998")
    ),
    # Log per-batch memory/disk tier breakdown on external GETs.
    "VLLM_MOONCAKE_STORE_TIER_LOG": lambda: (
        os.getenv("VLLM_MOONCAKE_STORE_TIER_LOG", "False").lower() in ("true", "1")
    ),
    # Probe prefix-lookup keys without a read lease and lease only the keys the
    # hit loads. Requires Mooncake >= 0.3.14.
    "VLLM_MOONCAKE_STORE_SELECTIVE_LEASE": lambda: (
        os.getenv("VLLM_MOONCAKE_STORE_SELECTIVE_LEASE", "False").lower()
        in ("true", "1")
    ),
    # Number of parallel KV-load receive threads per worker rank. Lets the
    # per-request control overhead (Python prep + master key lookup) of one
    # request overlap with the RDMA transfer of another, keeping the transfer
    # engine's queue pairs busy. Helps when that overhead is significant or
    # per-request batches are too small to saturate the link on their own.
    "VLLM_MOONCAKE_LOAD_RECV_THREADS": lambda: int(
        os.getenv("VLLM_MOONCAKE_LOAD_RECV_THREADS", "1")
    ),
    # Fraction of the owner's DirectIO staging buffer to fill per GET batch.
    "VLLM_MOONCAKE_DISK_STAGING_USABLE_RATIO": lambda: float(
        os.getenv("VLLM_MOONCAKE_DISK_STAGING_USABLE_RATIO", "0.9")
    ),
    # Pin this rank to a specific owner segment ("host:port").
    "MOONCAKE_PREFERRED_SEGMENT": lambda: os.getenv("MOONCAKE_PREFERRED_SEGMENT"),
    # Override the hostname the rank registers as a Mooncake requester.
    "MOONCAKE_REQUESTER_LOCAL_HOSTNAME": lambda: os.getenv(
        "MOONCAKE_REQUESTER_LOCAL_HOSTNAME"
    ),
    # Root directory for Triton launch configs tuned during kernel warmup.
    # Defaults to $VLLM_CACHE_ROOT/triton_autotune.
    "VLLM_TRITON_AUTOTUNE_CACHE_DIR": lambda: os.getenv(
        "VLLM_TRITON_AUTOTUNE_CACHE_DIR", None
    ),
    # If set, retune even when a tuned, user, or bundled config already exists.
    "VLLM_TRITON_AUTOTUNE_FORCE": lambda: bool(
        int(os.getenv("VLLM_TRITON_AUTOTUNE_FORCE", "0"))
    ),
    # Override the directory for the FlashInfer autotune config cache.
    "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR": lambda: os.getenv(
        "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR", None
    ),
    # Comma-separated FlashInfer op names to exclude from autotuning, using
    # the heuristic fallback tactic instead. Unset: skip "fp4_gemm" when the
    # CuTe-DSL NVFP4 linear kernel is selected. Empty: skip nothing.
    "VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS": lambda: (
        None
        if "VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS" not in os.environ
        else [
            v.strip()
            for v in os.environ["VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS"].split(",")
            if v.strip()
        ]
    ),
    # Flashinfer fused allreduce backend.
    "VLLM_FLASHINFER_ALLREDUCE_BACKEND": env_with_choices(
        "VLLM_FLASHINFER_ALLREDUCE_BACKEND",
        "auto",
        ["auto", "trtllm", "mnnvl"],
    ),
    # Control the workspace buffer size for the FlashInfer backend.
    "VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE": lambda: int(
        os.getenv("VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE", str(394 * 1024 * 1024))
    ),
    # Transmit MoE all-to-all combine (expert-output) payloads in FP8 instead
    # of BF16, halving NVLink traffic on the combine leg. Only takes effect
    # when the installed FlashInfer MoeAlltoAll kernel supports it.
    "VLLM_FLASHINFER_MOE_A2A_LOW_PRECISION_COMBINE": lambda: bool(
        int(os.getenv("VLLM_FLASHINFER_MOE_A2A_LOW_PRECISION_COMBINE", "0"))
    ),
    # Pack the `dispatch` tensors of the allgather-reducescatter MoE all2all
    # backend (hidden states, top-k weights/ids, and any per-token extras) into
    # one buffer so the AllGatherv moves them in a single collective. With
    # ragged per-rank token counts the ragged AllGatherv is emulated with one
    # broadcast per rank, so packing cuts N x world_size broadcasts down to
    # world_size. Numerically identical either way. Default off.
    "VLLM_MOE_AG_RS_PACKED_DISPATCH": lambda: bool(
        int(os.getenv("VLLM_MOE_AG_RS_PACKED_DISPATCH", "0"))
    ),
    # Combine of the allgather-reducescatter MoE all2all backend: sum the
    # ranks' partial expert outputs in a fixed rank order (fp32 accumulator)
    # after an all-to-all, instead of NCCL's reduce-scatter. NCCL adds the
    # partials in an order set by the destination rank, so with three or more
    # ranks a token's output can move by one ulp when it lands on another
    # rank (e.g. a sequence-parallel shard boundary shifting with the batch).
    # Same bytes on the wire as the ring reduce-scatter. Default off.
    "VLLM_MOE_AG_RS_FIXED_ORDER_COMBINE": lambda: bool(
        int(os.getenv("VLLM_MOE_AG_RS_FIXED_ORDER_COMBINE", "0"))
    ),
    # Control the maximum number of tokens per expert supported by the
    # NVFP4 MoE CUTLASS Kernel. This value is used to create a buffer for
    # the blockscale tensor of activations NVFP4 Quantization.
    # This is used to prevent the kernel from running out of memory.
    "VLLM_MAX_TOKENS_PER_EXPERT_FP4_MOE": lambda: int(
        os.getenv("VLLM_MAX_TOKENS_PER_EXPERT_FP4_MOE", "163840")
    ),
    # MoE routing strategy selector.
    # See `RoutingSimulator.get_available_strategies()` # for available
    # strategies.
    # Custom routing strategies can be registered by
    # RoutingSimulator.register_strategy()
    # Note: custom strategies may not produce correct model outputs
    "VLLM_MOE_ROUTING_SIMULATION_STRATEGY": lambda: os.environ.get(
        "VLLM_MOE_ROUTING_SIMULATION_STRATEGY", ""
    ).lower(),
    # Regex timeout for use by the vLLM tool parsing plugins.
    "VLLM_TOOL_PARSE_REGEX_TIMEOUT_SECONDS": lambda: int(
        os.getenv("VLLM_TOOL_PARSE_REGEX_TIMEOUT_SECONDS", "1")
    ),
    # Enforce function parameter schemas in structural-tag based tool calling.
    "VLLM_ENFORCE_STRICT_TOOL_CALLING": lambda: (
        os.getenv("VLLM_ENFORCE_STRICT_TOOL_CALLING", "True").lower() in ("true", "1")
    ),
    # Constrain every `beam` output to its response template's format, also
    # without tool or structured output constraints.
    "VLLM_BEAM_ALWAYS_CONSTRAIN_OUTPUT": lambda: (
        os.getenv("VLLM_BEAM_ALWAYS_CONSTRAIN_OUTPUT", "True").lower() in ("true", "1")
    ),
    # Control the max chunk bytes (in MB) for the rpc message queue.
    # Object larger than this threshold will be broadcast to worker
    # processes via zmq.
    "VLLM_MQ_MAX_CHUNK_BYTES_MB": lambda: int(
        os.getenv("VLLM_MQ_MAX_CHUNK_BYTES_MB", "16")
    ),
    # Timeout in seconds for execute_model RPC calls in multiprocessing
    # executor (only applies when TP > 1).
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": lambda: int(
        os.getenv("VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS", "300")
    ),
    # Timeout in seconds for engine and worker process shutdown
    "VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS": lambda: int(
        os.getenv("VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS", "5")
    ),
    # KV Cache layout used throughout vllm.
    # Some common values are:
    # - LBNHC
    # - LBHNC
    # Where N=num_states, H=num_heads and C=state_content. The default value will
    # leave the layout choice to the backend. Mind that backends may only
    # implement and support a subset of all possible layouts.
    # LHBNC hoists the head dim outside the block dim; backends must opt in via
    # AttentionBackend.supported_kv_cache_layouts().
    "VLLM_KV_CACHE_LAYOUT": env_with_choices(
        "VLLM_KV_CACHE_LAYOUT",
        None,
        ["LBNHC", "LBHNC", "LHBNC", "NHD", "HND", "BLHNC", "BLNHC", "BHLNC"],
    ),
    # SSM conv state layout used for Mamba models.
    # - SD: (state_len, dim) — dim contiguous (default)
    # - DS: (dim, state_len) — TP-sharded dim on dim1,
    #   consistent with SSM temporal state and LBHNC KV cache layout.
    "VLLM_SSM_CONV_STATE_LAYOUT": env_with_choices(
        "VLLM_SSM_CONV_STATE_LAYOUT", None, ["SD", "DS"]
    ),
    # Enable checking whether the generated logits contain NaNs,
    # indicating corrupted output. Useful for debugging low level bugs
    # or bad hardware but it may add compute overhead.
    "VLLM_COMPUTE_NANS_IN_LOGITS": lambda: bool(
        int(os.getenv("VLLM_COMPUTE_NANS_IN_LOGITS", "0"))
        or int(os.getenv("VLLM_RAISE_ON_LOGIT_NANS", "0"))
    ),
    # Raise an exception when generated logits contain NaNs. Enabling this
    # also enables the NaN computation required to detect them.
    "VLLM_RAISE_ON_LOGIT_NANS": lambda: bool(
        int(os.getenv("VLLM_RAISE_ON_LOGIT_NANS", "0"))
    ),
    # Override NVIDIA Confidential Computing detection. Unset (default)
    # auto-detects via NVML; "1" forces it on, "0" forces it off. Gates the
    # Confidential Computing copy paths (see vllm.v1.conf_compute_utils).
    "VLLM_CONFIDENTIAL_COMPUTE": lambda: os.getenv("VLLM_CONFIDENTIAL_COMPUTE"),
    # Timeout (in seconds) for MooncakeConnector in PD disaggregated setup.
    "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT": lambda: int(
        os.getenv("VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", "480")
    ),
    # If set, it means we pre-downloaded cubin files and flashinfer will
    # read the cubin files directly.
    "VLLM_HAS_FLASHINFER_CUBIN": lambda: bool(
        int(os.getenv("VLLM_HAS_FLASHINFER_CUBIN", "0"))
    ),
    # Controls garbage collection during CUDA graph capture.
    # If set to 0 (default), enables GC freezing to speed up capture time.
    # If set to 1, allows GC to run during capture.
    "VLLM_ENABLE_CUDAGRAPH_GC": lambda: bool(
        int(os.getenv("VLLM_ENABLE_CUDAGRAPH_GC", "0"))
    ),
    # Used to set the process name prefix for vLLM processes.
    # This is useful for debugging and monitoring purposes.
    # The default value is "VLLM".
    "VLLM_PROCESS_NAME_PREFIX": lambda: os.getenv("VLLM_PROCESS_NAME_PREFIX", "VLLM"),
    # Allow chunked local attention with hybrid kv cache manager.
    # Enabled by default; set to 0 to disable chunked local attention when using
    # the hybrid KV cache manager.
    "VLLM_ALLOW_CHUNKED_LOCAL_ATTN_WITH_HYBRID_KV_CACHE": lambda: bool(
        int(os.getenv("VLLM_ALLOW_CHUNKED_LOCAL_ATTN_WITH_HYBRID_KV_CACHE", "1"))
    ),
    # Enables support for the "store" option in the OpenAI Responses API.
    # When set to 1, vLLM's OpenAI server will retain the input and output
    # messages for those requests in memory. By default, this is disabled (0),
    # and the "store" option is ignored.
    # NOTE/WARNING:
    # 1. Messages are kept in memory only (not persisted to disk) and will be
    #    lost when the vLLM server shuts down.
    # 2. Enabling this option will cause a memory leak, as stored messages are
    #    never removed from memory until the server terminates.
    "VLLM_ENABLE_RESPONSES_API_STORE": lambda: bool(
        int(os.getenv("VLLM_ENABLE_RESPONSES_API_STORE", "0"))
    ),
    # If set to 1, expose the Cohere Chat v2 API at ``POST /cohere/v2/chat``
    # and its render endpoint at ``POST /cohere/v2/chat/render``.
    # Default off
    "VLLM_ENABLE_COHERE_API": lambda: bool(
        int(os.getenv("VLLM_ENABLE_COHERE_API", "0"))
    ),
    # If set, use the fp8 mfma in rocm paged attention.
    "VLLM_ROCM_FP8_MFMA_PAGE_ATTN": lambda: bool(
        int(os.getenv("VLLM_ROCM_FP8_MFMA_PAGE_ATTN", "0"))
    ),
    # Whether to use pytorch symmetric memory for allreduce
    "VLLM_ALLREDUCE_USE_SYMM_MEM": lambda: bool(
        int(os.getenv("VLLM_ALLREDUCE_USE_SYMM_MEM", "1"))
    ),
    # Whether to use FlashInfer allreduce
    "VLLM_ALLREDUCE_USE_FLASHINFER": lambda: bool(
        int(os.getenv("VLLM_ALLREDUCE_USE_FLASHINFER", "1"))
    ),
    # Whether to use FlashInfer's single-node PCIe CUDA-IPC all-reduce for small
    # messages. On by default where auto-detected as supported (single-node PCIe
    # P2P GPUs of compute capability 12.0); otherwise falls back to another
    # backend. Set to 0 to disable.
    "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC": lambda: bool(
        int(os.getenv("VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC", "1"))
    ),
    # Opt-in SM12x TP all-reduce over PCIe: FlashInfer's b12x
    # `comm.pcie.AllReduce` oneshot runtime (TP2/4/6/8, one node) for
    # all-reduces whose row count is a CUDA graph capture size and whose size
    # is at most VLLM_ALLREDUCE_B12X_PCIE_MAX_BYTES; others keep NCCL. Takes
    # precedence over VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC when both are set.
    "VLLM_ALLREDUCE_USE_B12X_PCIE": lambda: bool(
        int(os.getenv("VLLM_ALLREDUCE_USE_B12X_PCIE", "0"))
    ),
    # Largest all-reduce (bytes) the b12x PCIe all-reduce takes; also sizes its
    # IPC staging buffers. 4 MiB covers a 384-row BF16 decode step at hidden
    # 5120 (3.75 MiB).
    "VLLM_ALLREDUCE_B12X_PCIE_MAX_BYTES": lambda: int(
        os.getenv("VLLM_ALLREDUCE_B12X_PCIE_MAX_BYTES", "4194304")
    ),
    # Opt-in SM12x TP all-reduce over PCIe for prefill sizes: FlashInfer's
    # b12x `comm.pcie.DmaAllReduce` copy-engine ring (TP2/4/6/8, one node) for
    # contiguous all-reduces of
    # VLLM_ALLREDUCE_B12X_PCIE_DMA_MIN_BYTES..._MAX_BYTES. Checked after the
    # b12x oneshot all-reduce and before the other backends. The wire is
    # lossless BF16/FP16 unless a compressed mode is selected below.
    "VLLM_ALLREDUCE_USE_B12X_PCIE_DMA": lambda: bool(
        int(os.getenv("VLLM_ALLREDUCE_USE_B12X_PCIE_DMA", "0"))
    ),
    "VLLM_ALLREDUCE_B12X_PCIE_DMA_MIN_BYTES": lambda: int(
        os.getenv("VLLM_ALLREDUCE_B12X_PCIE_DMA_MIN_BYTES", "4194304")
    ),
    # Also sizes the IPC ring scratch (2 * (TP - 1) / TP of it). 80 MiB covers
    # an 8192-token BF16 prefill all-reduce at hidden 5120.
    "VLLM_ALLREDUCE_B12X_PCIE_DMA_MAX_BYTES": lambda: int(
        os.getenv("VLLM_ALLREDUCE_B12X_PCIE_DMA_MAX_BYTES", "83886080")
    ),
    # Largest eager all-reduce (bytes) the b12x DMA all-reduce serves from its
    # pre-captured replay rings (capped at ..._DMA_MAX_BYTES; the replay
    # buffers take twice it per dtype). Larger eager calls launch the ring
    # directly; 0 disables replay.
    "VLLM_ALLREDUCE_B12X_PCIE_DMA_REPLAY_MAX_BYTES": lambda: int(
        os.getenv("VLLM_ALLREDUCE_B12X_PCIE_DMA_REPLAY_MAX_BYTES", "8388608")
    ),
    # Eager (non-captured) calls below this many bytes keep the next
    # all-reduce backend; 0 keeps the DMA for every eager size. Captured
    # graphs ignore it. The DMA's eager launch has a ~0.4-0.8 ms floor on
    # SM120, so 1.3-10.5 MB lose to NCCL; the measured crossover is about
    # 24 MiB for i8_ring and 15 MiB for the lossless wire.
    "VLLM_ALLREDUCE_B12X_PCIE_DMA_EAGER_MIN_BYTES": lambda: int(
        os.getenv("VLLM_ALLREDUCE_B12X_PCIE_DMA_EAGER_MIN_BYTES", "0")
    ),
    # Compressed wire mode for the b12x DMA all-reduce: "off" (default,
    # lossless BF16/FP16), "ag", "ring", "a2a", "i8", "i8_ring", "i8_a2a",
    # "mx", "mx_ring", or "mx_a2a". The i8/mx modes are lossy and only apply
    # to BF16 all-reduces whose per-rank shard is a multiple of 128 elements;
    # other calls keep the lossless path. When unset, b12x's own
    # B12X_PCIE_DMA_FP8 is honored, and an empty value keeps the lossless
    # wire. The CLI has no flag for this: it is an environment-only switch.
    "VLLM_ALLREDUCE_B12X_PCIE_DMA_FP8": lambda: os.getenv(
        "VLLM_ALLREDUCE_B12X_PCIE_DMA_FP8", ""
    ),
    # Give the b12x DMA all-reduce only those issued on overlap (side) streams,
    # such as the DSv4.1 chunked all-reduce's; the main stream keeps the
    # backends it uses without the DMA. Off by default.
    "VLLM_ALLREDUCE_B12X_PCIE_DMA_SIDE_STREAM_ONLY": lambda: bool(
        int(os.getenv("VLLM_ALLREDUCE_B12X_PCIE_DMA_SIDE_STREAM_ONLY", "0"))
    ),
    # Experimental: use this to enable MCP tool calling for non harmony models
    "VLLM_USE_EXPERIMENTAL_PARSER_CONTEXT": lambda: bool(
        int(os.getenv("VLLM_USE_EXPERIMENTAL_PARSER_CONTEXT", "0"))
    ),
    # User override folder for tuned Triton-kernel configs. Shared by MoE,
    # Mamba SSU, and LoRA. Filenames are distinct so one folder can hold all.
    # Each component first checks this folder, then the configs shipped with
    # vLLM (if any). If no JSON matches, it uses a hard-coded heuristic.
    # A matching LoRA shrink config takes precedence over VLLM_BATCH_INVARIANT
    # and --lora-split-k-reduction as an explicit user override.
    "VLLM_TUNED_CONFIG_FOLDER": lambda: os.getenv("VLLM_TUNED_CONFIG_FOLDER", None),
    # Opt-in persistence of the startup plan. When enabled, each worker
    # saves the memory-profiling result (the suggested --kv-cache-memory value
    # and the free-memory baseline) under VLLM_CACHE_ROOT/startup_plan/,
    # keyed by a hardware+config fingerprint, and later boots auto-apply it
    # -- skipping memory profiling -- when the fingerprint matches and
    # current free memory >= the recorded baseline.
    # See vllm/v1/worker/startup_plan.py.
    "VLLM_ENABLE_STARTUP_PLAN": lambda: bool(
        int(os.getenv("VLLM_ENABLE_STARTUP_PLAN", "0"))
    ),
    # If set, each worker writes its startup timing (phase durations and the
    # kernel compile/autotune time inside them) as JSON to this directory.
    "VLLM_STARTUP_TIMING_DIR": lambda: os.getenv("VLLM_STARTUP_TIMING_DIR", None),
    # Valid values are container,code_interpreter,web_search_preview
    # ex VLLM_GPT_OSS_SYSTEM_TOOL_MCP_LABELS=container,code_interpreter
    # If the server_label of your mcp tool is not in this list it will
    # be completely ignored.
    "VLLM_GPT_OSS_SYSTEM_TOOL_MCP_LABELS": env_set_with_choices(
        "VLLM_GPT_OSS_SYSTEM_TOOL_MCP_LABELS",
        default=[],
        choices=["container", "code_interpreter", "web_search_preview"],
    ),
    # Allows harmony instructions to be injected on system messages
    "VLLM_GPT_OSS_HARMONY_SYSTEM_INSTRUCTIONS": lambda: bool(
        int(os.getenv("VLLM_GPT_OSS_HARMONY_SYSTEM_INSTRUCTIONS", "0"))
    ),
    # Pin the conversation start date injected into the Harmony system
    # message. When unset the current date is used, which introduces
    # non-determinism (different tokens -> different model behaviour at
    # temperature=0). Set to an ISO date string, e.g. "2023-09-12",
    # for reproducible inference or testing.
    "VLLM_SYSTEM_START_DATE": lambda: os.getenv("VLLM_SYSTEM_START_DATE", None),
    # Enable automatic retry when tool call JSON parsing fails
    # If enabled, returns an error message to the model to retry
    # If disabled (default), raises an exception and fails the request
    "VLLM_TOOL_JSON_ERROR_AUTOMATIC_RETRY": lambda: bool(
        int(os.getenv("VLLM_TOOL_JSON_ERROR_AUTOMATIC_RETRY", "0"))
    ),
    # Add optional custom scopes for profiling, disable to avoid overheads
    "VLLM_CUSTOM_SCOPES_FOR_PROFILING": lambda: bool(
        int(os.getenv("VLLM_CUSTOM_SCOPES_FOR_PROFILING", "0"))
    ),
    # Add optional nvtx scopes for profiling, disable to avoid overheads
    "VLLM_NVTX_SCOPES_FOR_PROFILING": lambda: bool(
        int(os.getenv("VLLM_NVTX_SCOPES_FOR_PROFILING", "0"))
    ),
    # Represent block hashes in KV cache events as 64-bit integers instead of
    # raw bytes. Defaults to True for backward compatibility.
    "VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES": lambda: bool(
        int(os.getenv("VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES", "1"))
    ),
    # Deprecated: use mm_config.mm_shm_cache_buffer_name instead.
    # This environment variable will be removed in v0.36.0.
    "VLLM_OBJECT_STORAGE_SHM_BUFFER_NAME": lambda: os.getenv(
        "VLLM_OBJECT_STORAGE_SHM_BUFFER_NAME"
    ),
    # The size in MB of the buffers (NVL and RDMA) used by DeepEP
    "VLLM_DEEPEP_BUFFER_SIZE_MB": lambda: int(
        os.getenv("VLLM_DEEPEP_BUFFER_SIZE_MB", "1024")
    ),
    # Force DeepEP to use intranode kernel for inter-node communication in
    # high throughput mode. This is useful archive higher prefill throughput
    # on system supports multi-node nvlink (e.g GB200).
    "VLLM_DEEPEP_HIGH_THROUGHPUT_FORCE_INTRA_NODE": lambda: bool(
        int(os.getenv("VLLM_DEEPEP_HIGH_THROUGHPUT_FORCE_INTRA_NODE", "0"))
    ),
    # MoRI EPv2 for --all2all-backend mori. Unset prefers EPv2 and falls back to
    # EPv1 where EPv2 is unsupported; 1 forces EPv2; 0 selects EPv1.
    "VLLM_MORI_EP_V2": lambda: maybe_convert_bool(os.getenv("VLLM_MORI_EP_V2")),
    # With --all2all-backend mori on MoRI EPv1 across nodes, use InterNodeV1LL
    # when the per-rank token budget is at most this, else InterNodeV1.
    "VLLM_MORI_DISPATCH_INTER_KERNEL_SWITCH_THRESHOLD": lambda: int(
        os.getenv("VLLM_MORI_DISPATCH_INTER_KERNEL_SWITCH_THRESHOLD", "256")
    ),
    # Allow DeepEP to use MNNVL (multi-node nvlink) for internode_ll kernel,
    # turn this for better latency on GB200 like system
    "VLLM_DEEPEP_LOW_LATENCY_USE_MNNVL": lambda: bool(
        int(os.getenv("VLLM_DEEPEP_LOW_LATENCY_USE_MNNVL", "0"))
    ),
    # DeepEP v2: use NVLink+RDMA hybrid communication across NVLink domains.
    #   * hybrid mode = multi-node RDMA
    #   * non hybrid mode = nvlink
    # Set to 1 (the default) to allow DeepEP to autoselect hybrid vs non-hybrid.
    # Set to 0 to disable hybrid mode.
    "VLLM_DEEPEP_V2_ALLOW_HYBRID_MODE": lambda: bool(
        int(os.getenv("VLLM_DEEPEP_V2_ALLOW_HYBRID_MODE", "1"))
    ),
    # DeepEP v2: use fewer SMs at slight throughput cost
    "VLLM_DEEPEP_V2_PREFER_OVERLAP": lambda: bool(
        int(os.getenv("VLLM_DEEPEP_V2_PREFER_OVERLAP", "0"))
    ),
    # DeepEP v2: trade precision for transfer size in combine
    "VLLM_DEEPEP_V2_ALLOW_MULTIPLE_REDUCTION": lambda: bool(
        int(os.getenv("VLLM_DEEPEP_V2_ALLOW_MULTIPLE_REDUCTION", "0"))
    ),
    # The number of SMs/CUs to allocate for communication kernels when
    # running DBO; the rest will be allocated to compute.
    # Default: 20 on CUDA (SMs), 64 on ROCm (CUs).
    "VLLM_DBO_COMM_SMS": lambda: int(
        os.getenv(
            "VLLM_DBO_COMM_SMS",
            "64"
            if hasattr(__import__("torch").version, "hip")
            and __import__("torch").version.hip is not None
            else "20",
        )
    ),
    # Enable max_autotune & coordinate_descent_tuning in inductor_config
    # to compile static shapes passed from compile_sizes in compilation_config
    # If set to 1, enable max_autotune; By default, this is enabled (1)
    "VLLM_ENABLE_INDUCTOR_MAX_AUTOTUNE": lambda: bool(
        int(os.getenv("VLLM_ENABLE_INDUCTOR_MAX_AUTOTUNE", "1"))
    ),
    # If set to 1, enable coordinate_descent_tuning;
    # By default, this is enabled (1)
    "VLLM_ENABLE_INDUCTOR_COORDINATE_DESCENT_TUNING": lambda: bool(
        int(os.getenv("VLLM_ENABLE_INDUCTOR_COORDINATE_DESCENT_TUNING", "1"))
    ),
    # Flag to enable NCCL symmetric memory allocation and registration
    "VLLM_USE_NCCL_SYMM_MEM": lambda: bool(
        int(os.getenv("VLLM_USE_NCCL_SYMM_MEM", "0"))
    ),
    # NCCL header path
    "VLLM_NCCL_INCLUDE_PATH": lambda: os.environ.get("VLLM_NCCL_INCLUDE_PATH", None),
    # GC debug config
    # - VLLM_GC_DEBUG=0: disable GC debugger
    # - VLLM_GC_DEBUG=1: enable GC debugger with gc.collect elapsed times
    # - VLLM_GC_DEBUG='{"top_objects":5}': enable GC debugger with
    #                                      top 5 collected objects
    "VLLM_GC_DEBUG": lambda: os.getenv("VLLM_GC_DEBUG", ""),
    # Debug workspace allocations.
    # logging of workspace resize operations.
    "VLLM_DEBUG_WORKSPACE": lambda: bool(int(os.getenv("VLLM_DEBUG_WORKSPACE", "0"))),
    # Disables parallel execution of shared_experts via separate cuda stream
    "VLLM_DISABLE_SHARED_EXPERTS_STREAM": lambda: bool(
        int(os.getenv("VLLM_DISABLE_SHARED_EXPERTS_STREAM", "0"))
    ),
    # Emergency rollback for the DeepSeek-V4 NVIDIA MegaMoE path. By default,
    # DeepGEMM computes replicated FP8 shared experts in the same persistent
    # SM100 kernel as the routed FP4 experts.
    "VLLM_DISABLE_DSV4_MEGAMOE_SHARED_EXPERT_FUSION": lambda: bool(
        int(os.getenv("VLLM_DISABLE_DSV4_MEGAMOE_SHARED_EXPERT_FUSION", "0"))
    ),
    # Size cap for the lm_head skinny-GEMM (wvSplitK) weight guard: weights
    # larger than this skip the skinny path at 1 < n <= 5 (see
    # vllm.model_executor.layers.utils.lmhead_skinny_guard_permits).
    # wvSplitK's cost at n activation rows scales as ~n passes over the
    # weight, so once the weight exceeds the last-level (memory-side)
    # cache those extra passes are HBM round trips. 0 (the default)
    # derives the cap from that cache size once at first use (256 MiB on
    # MI355X, 128 MiB on MI300X-class parts), with a 256 MiB fallback
    # where the size cannot be read. Hardware without a memory-side cache
    # has no automatic cap — see the guard for how it's read.
    # The portable device-properties API cannot be used: it exposes only
    # the far smaller L2 (4 MiB on gfx950), which would disable the
    # fastpath on every real lm_head shard. Set a value explicitly to
    # override the hardware-derived cap; set it very large (e.g. 2**60)
    # to disable the guard.
    "VLLM_SKINNY_GEMM_MAX_WEIGHT_BYTES": lambda: int(
        os.getenv("VLLM_SKINNY_GEMM_MAX_WEIGHT_BYTES", "0")
    ),
    # Limits when we run shared_experts in a separate stream.
    # We found out that for large batch sizes, the separate stream
    # execution is not beneficial (most likely because of the input clone)
    # TODO(alexm-redhat): Tune to be more dynamic based on GPU type
    "VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD": lambda: int(
        int(os.getenv("VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD", 256))
    ),
    # Decode steps replay FULL graphs, where the MoE all-to-all is also on the
    # critical path, so the useful cutoff can differ from the prefill one. The
    # cutoff applies while the FULL graph is recorded, since replay runs no
    # Python. Unset falls back to VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD.
    "VLLM_SHARED_EXPERTS_STREAM_DECODE_TOKEN_THRESHOLD": lambda: int(
        int(
            os.getenv(
                "VLLM_SHARED_EXPERTS_STREAM_DECODE_TOKEN_THRESHOLD",
                os.getenv("VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD", 256),
            )
        )
    ),
    # Token-count cutoff for multi-stream overlap of the attention input
    # GEMM with auxiliary GEMMs (e.g. fused_wqa_wkv overlapped with indexer
    # weights / kv-score projections in DeepSeek-V4). At or below this many
    # tokens the FP8 main GEMM has idle SMs to share with the bf16 aux GEMMs
    # and overlap is a 5-45% win; above it the FP8 GEMM saturates the device
    # and the cross-stream sync becomes pure overhead. Set to 0 to disable
    # the multi-stream path entirely. See #PR 41526 for the empirical result
    # for the default value of 1024 tokens.
    "VLLM_MULTI_STREAM_GEMM_TOKEN_THRESHOLD": lambda: int(
        os.getenv("VLLM_MULTI_STREAM_GEMM_TOKEN_THRESHOLD", "1024")
    ),
    # DeepSeek-V4.1 decode overlap experiments, off by default.
    # EARLY_PDL_TRIGGER: the TileLang mHC kernels and the fused Q/KV norm +
    # MXFP8 quant trigger their PDL dependents right after their own
    # grid-dependency wait instead of after their last store, so a dependent
    # launched with PDL runs the part before its own wait (e.g. loading its
    # weights) while they finish. Dependents still wait for their inputs.
    "VLLM_DSV41_EARLY_PDL_TRIGGER": lambda: bool(
        int(os.getenv("VLLM_DSV41_EARLY_PDL_TRIGGER", "0"))
    ),
    # INDEXER_Q_OVERLAP: project the sparse indexer's queries (wq_b, RoPE and
    # quant) on an aux stream beside the attention Q chain and the compressor,
    # instead of after the Q chain. FULL CUDA graph capture only; at most
    # VLLM_MULTI_STREAM_GEMM_TOKEN_THRESHOLD tokens.
    "VLLM_DSV41_INDEXER_Q_OVERLAP": lambda: bool(
        int(os.getenv("VLLM_DSV41_INDEXER_Q_OVERLAP", "0"))
    ),
    # ENGRAM_KV_LOOKAHEAD: before the layer that precedes an Engram layer, run
    # that Engram's wkv on a side stream, so it overlaps the preceding layer.
    # 1: only the GEMM moves; the row and output all-gathers stay on the main
    # stream. 2: the row gather, GEMM and output gather all move, the gathers
    # on the side stream's own NCCL communicator. FULL CUDA graph capture only.
    "VLLM_DSV41_ENGRAM_KV_LOOKAHEAD": lambda: int(
        os.getenv("VLLM_DSV41_ENGRAM_KV_LOOKAHEAD", "0")
    ),
    # DP_SEQUENCE_PARALLEL: DeepSeek-V4.1 with DP, TP and expert parallel
    # shards the token stream across a DP rank's TP ranks. Set to 0 to keep the
    # whole batch on each of them, as at DP 1: wo_b then ends in a TP
    # all-reduce, which CHUNKED_AR_TOKENS can overlap, and decoder SWA bounded
    # replay can run. MegaMoE backends shard either way.
    "VLLM_DSV41_DP_SEQUENCE_PARALLEL": lambda: bool(
        int(os.getenv("VLLM_DSV41_DP_SEQUENCE_PARALLEL", "1"))
    ),
    # CHUNKED_AR_TOKENS: batches of at least this many tokens produce the
    # attention output projection (wo_b), the MoE output and the Engram wkv
    # in CHUNKED_AR_CHUNKS row chunks, each chunk's TP collective (all-reduce,
    # or Engram's all-gathers) running on a side stream beside another
    # chunk's compute. 0 disables it.
    "VLLM_DSV41_CHUNKED_AR_TOKENS": lambda: int(
        os.getenv("VLLM_DSV41_CHUNKED_AR_TOKENS", "0")
    ),
    "VLLM_DSV41_CHUNKED_AR_CHUNKS": lambda: int(
        os.getenv("VLLM_DSV41_CHUNKED_AR_CHUNKS", "2")
    ),
    # CUDA priority of the CHUNKED_AR side stream (lower is higher; values past
    # the device's range clamp to it, so -1 is enough for the highest on most
    # GPUs). A higher priority lets its collective kernels take the SMs a wave
    # of the main stream's GEMM frees, instead of waiting for the whole GEMM.
    "VLLM_DSV41_CHUNKED_AR_STREAM_PRIORITY": lambda: int(
        os.getenv("VLLM_DSV41_CHUNKED_AR_STREAM_PRIORITY", "0")
    ),
    # Chunk weights of the MoE output under CHUNKED_AR, e.g. "0.7,0.3": the MoE
    # takes longer than its all-reduce, so a short last chunk leaves less of it
    # exposed. Empty: CHUNKED_AR_CHUNKS even chunks, as at the other sites.
    "VLLM_DSV41_CHUNKED_AR_MOE_SPLIT": lambda: os.getenv(
        "VLLM_DSV41_CHUNKED_AR_MOE_SPLIT", ""
    ),
    # Chunk weights of wo_b under CHUNKED_AR, e.g. "0.3,0.7": its all-reduce
    # outlasts its GEMM, so the GEMM after the first chunk hides more of the
    # all-reduces the larger it is. Empty: CHUNKED_AR_CHUNKS even chunks.
    "VLLM_DSV41_CHUNKED_AR_WO_B_SPLIT": lambda: os.getenv(
        "VLLM_DSV41_CHUNKED_AR_WO_B_SPLIT", ""
    ),
    # DP > 1 with CHUNKED_AR and allgather_reducescatter: every chunk's MoE
    # dispatch is issued first, and dispatches and combines run on a side
    # stream beside other chunks' experts. Off by default.
    "VLLM_DSV41_CHUNKED_AR_DP_PIPELINE": lambda: bool(
        int(os.getenv("VLLM_DSV41_CHUNKED_AR_DP_PIPELINE", "0"))
    ),
    # Log, once per reason and shape, why the b12x PCIe oneshot all-reduce
    # passed an all-reduce on to the next backend (NCCL), and the current
    # config's capture sizes when it finds none. For diagnosis only.
    "VLLM_B12X_PCIE_LOG_REJECTS": lambda: bool(
        int(os.getenv("VLLM_B12X_PCIE_LOG_REJECTS", "0"))
    ),
    # Cohere2 MoE runs the MLP/MoE of its parallel blocks on a side CUDA stream,
    # overlapping it with attention, for batches of at most this many tokens.
    # Larger batches and piecewise CUDA graphs (prefill / mixed batches) run
    # the MLP inline. Set to 0 to disable the dual stream.
    "VLLM_COHERE2_ATTN_MOE_DUAL_STREAM_TOKEN_THRESHOLD": lambda: int(
        os.getenv("VLLM_COHERE2_ATTN_MOE_DUAL_STREAM_TOKEN_THRESHOLD", "256")
    ),
    # Format for saving torch.compile cache artifacts
    # - "binary": saves as binary file
    #     Safe for multiple vllm serve processes accessing the same torch compile cache.
    # - "unpacked": saves as directory structure (for inspection/debugging)
    #     NOT multiprocess safe - race conditions may occur with multiple processes.
    #     Allows viewing and setting breakpoints in Inductor's code output files.
    "VLLM_COMPILE_CACHE_SAVE_FORMAT": env_with_choices(
        "VLLM_COMPILE_CACHE_SAVE_FORMAT", "binary", ["binary", "unpacked"]
    ),
    # Log model inspection after loading.
    # If enabled, logs a transformers-style hierarchical view of the model
    # with quantization methods and attention backends.
    "VLLM_LOG_MODEL_INSPECTION": lambda: bool(
        int(os.getenv("VLLM_LOG_MODEL_INSPECTION", "0"))
    ),
    # Debug logging for --enable-mfu-metrics
    "VLLM_DEBUG_MFU_METRICS": lambda: bool(
        int(os.getenv("VLLM_DEBUG_MFU_METRICS", "0"))
    ),
    # Disable using pytorch's pin memory for CPU offloading.
    "VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY": lambda: bool(
        int(os.getenv("VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY", "0"))
    ),
    # Disable using UVA (Unified Virtual Addressing) for CPU offloading.
    "VLLM_WEIGHT_OFFLOADING_DISABLE_UVA": lambda: bool(
        int(os.getenv("VLLM_WEIGHT_OFFLOADING_DISABLE_UVA", "0"))
    ),
    # How weight updates reload the model: "layerwise" rebuilds each layer
    # from the checkpoint tensors; "direct" writes them into the live
    # tensors and reruns post-load processing in place; "auto" reloads
    # directly with runtime weight updates where supported, else layerwise.
    "VLLM_RELOAD_MODE": env_with_choices(
        "VLLM_RELOAD_MODE", "auto", ["auto", "layerwise", "direct"]
    ),
    # Max descriptors per CPU-KV-offload batch-memcpy call. 0 = platform default
    # (ROCm chunks at 8192, since hipMemcpyBatchAsync faults above that on
    # rocm 7.14/7.15 when batch copy is optimized; CUDA uncapped). Set >0 to override.
    "VLLM_KV_OFFLOAD_MAX_BATCH_DESCRIPTORS": lambda: int(
        os.getenv("VLLM_KV_OFFLOAD_MAX_BATCH_DESCRIPTORS", "0")
    ),
    # On WSL2 with a compatible kernel (>= 4.19.121), pinned memory is
    # supported but disabled by default due to a small performance regression.
    # Set to 1 when pinned memory or UVA is required (e.g. CPU offloading
    # or v2 model runner).
    "VLLM_WSL2_ENABLE_PIN_MEMORY": lambda: bool(
        int(os.getenv("VLLM_WSL2_ENABLE_PIN_MEMORY", "0"))
    ),
    # Disable logging of vLLM logo at server startup time.
    "VLLM_DISABLE_LOG_LOGO": lambda: bool(int(os.getenv("VLLM_DISABLE_LOG_LOGO", "0"))),
    # Enable CUDA compatibility mode for datacenter GPUs with older
    # driver versions than the CUDA toolkit major version of vLLM.
    "VLLM_ENABLE_CUDA_COMPATIBILITY": lambda: (
        os.environ.get("VLLM_ENABLE_CUDA_COMPATIBILITY", "0").strip().lower()
        in ("1", "true")
    ),
    # Path to the CUDA compatibility libraries when CUDA compatibility is enabled.
    "VLLM_CUDA_COMPATIBILITY_PATH": lambda: os.environ.get(
        "VLLM_CUDA_COMPATIBILITY_PATH", None
    ),
    # Deprecated: use --skip-model-name-validation instead.
    # This environment variable will be removed in v0.36.0.
    # Skip model name validation in OpenAI API requests.
    # When set to 1, any model name will be accepted in the 'model' field
    # of API requests. This is useful for proxy/gateway scenarios where
    # the actual model is served but different names may be used in requests.
    "VLLM_SKIP_MODEL_NAME_VALIDATION": lambda: (
        os.getenv("VLLM_SKIP_MODEL_NAME_VALIDATION", "0").strip().lower()
        in ("1", "true")
    ),
    # Whether it is a scale up launch engine for elastic EP,
    # Should only be set by EngineCoreClient.
    "VLLM_ELASTIC_EP_SCALE_UP_LAUNCH": lambda: bool(
        int(os.getenv("VLLM_ELASTIC_EP_SCALE_UP_LAUNCH", "0"))
    ),
    # Whether to wait for all requests to drain before sending the
    # scaling command in elastic EP.
    "VLLM_ELASTIC_EP_DRAIN_REQUESTS": lambda: bool(
        int(os.getenv("VLLM_ELASTIC_EP_DRAIN_REQUESTS", "0"))
    ),
    # If set to 1, enable CUDA graph memory estimation during memory profiling.
    # This profiles CUDA graph memory usage to provide more accurate KV cache
    # memory allocation. Enabled by default as of v0.21.0
    "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS": lambda: bool(
        int(os.getenv("VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS", "1"))
    ),
    # whether use xpu specific sample kernel
    # Whether XPU attention takes an FP8 query. If unset, enabled on Xe3p
    # (native FP8) and disabled otherwise.
    "VLLM_XPU_SUPPORT_FP8_QUERY": lambda: (
        bool(int(os.environ["VLLM_XPU_SUPPORT_FP8_QUERY"]))
        if "VLLM_XPU_SUPPORT_FP8_QUERY" in os.environ
        else None
    ),
    "VLLM_XPU_USE_SAMPLER_KERNEL": lambda: bool(
        int(os.getenv("VLLM_XPU_USE_SAMPLER_KERNEL", "1"))
    ),
    # Kernel backend for INC weight-only intN (WNA16) linear layers on XPU.
    # "auto" keeps the default preference order (ARK when importable, else the
    # oneDNN w4a16 path). "ark" forces the auto_round_kernel backend, "w4a16"
    # forces oneDNN int4_gemm_w4a16, and "w4a8" additionally quantizes
    # activations to per-token int8 (int4_gemm_w4a8) for large token counts.
    # The two oneDNN backends are int4-only; ARK also serves int2.
    # Which one is fastest is device-dependent, so this is left as an opt-in.
    "VLLM_XPU_INC_WNA16_BACKEND": env_with_choices(
        "VLLM_XPU_INC_WNA16_BACKEND", "auto", ["auto", "ark", "w4a16", "w4a8"]
    ),
    # Enable simple KV offload.
    "VLLM_USE_SIMPLE_KV_OFFLOAD": lambda: bool(
        int(os.getenv("VLLM_USE_SIMPLE_KV_OFFLOAD", "0"))
    ),
    # Direct DCP ops default on when applicable. Set to 1 to bypass feature
    # heuristics (but not topology safety), or 0 to disable.
    "VLLM_USE_DIRECT_DCP_A2A": lambda: maybe_convert_bool(
        os.getenv("VLLM_USE_DIRECT_DCP_A2A")
    ),
    "VLLM_USE_DIRECT_DCP_Q_GATHER": lambda: maybe_convert_bool(
        os.getenv("VLLM_USE_DIRECT_DCP_Q_GATHER")
    ),
    "VLLM_USE_DIRECT_DCP_KV_GATHER": lambda: maybe_convert_bool(
        os.getenv("VLLM_USE_DIRECT_DCP_KV_GATHER")
    ),
    # If set to 1, use Python spinloop extension to poll in a more efficient
    # way when using the mp backend.
    "VLLM_USE_SPINLOOP_EXT": lambda: bool(int(os.getenv("VLLM_USE_SPINLOOP_EXT", "0"))),
    # Comma-separated GPU_BDF=NIC_BDF pairs for RDMA NIC selection.
    # Must be set together with VLLM_NIC_SELECTION_VARS.
    "VLLM_GPU_NIC_PCIE_MAPPING": lambda: os.getenv("VLLM_GPU_NIC_PCIE_MAPPING", ""),
    # Comma-separated list of env vars to set from the GPU-NIC mapping.
    # Each entry is VAR_NAME or VAR_NAME:<suffix> (suffix appended to
    # RDMA device name). Must be set together with VLLM_GPU_NIC_PCIE_MAPPING.
    "VLLM_NIC_SELECTION_VARS": lambda: os.getenv("VLLM_NIC_SELECTION_VARS", ""),
    # If set to 1, fuse the HY V4 gated-MLA output gating
    # (attn_out * sigmoid(gate projection)) into HPC's gated_mla_gemm. Requires
    # the hpc package and an sm100/sm103 device; elementwise gating only. Falls
    # back to the eager path when its shape / dtype constraints do not hold.
    "VLLM_ENABLE_HPC_OPS": lambda: bool(int(os.getenv("VLLM_ENABLE_HPC_OPS", "0"))),
    # Whether to skip version suffix when building package
    "VLLM_SKIP_VERSION_SUFFIX": lambda: bool(
        int(os.getenv("VLLM_SKIP_VERSION_SUFFIX", "0"))
    ),
    # Logging level for request JSON body.
    "VLLM_REQUEST_BODY_LOG_LEVEL": lambda: os.getenv(
        "VLLM_REQUEST_BODY_LOG_LEVEL", "DEBUG"
    ).upper(),
}


# --8<-- [end:env-vars-definition]


def __getattr__(name: str):
    """Gets environment variables lazily.

    NOTE: After enable_envs_cache() invocation (which triggered after service
    initialization), all environment variables will be cached.
    """
    if name in environment_variables:
        return environment_variables[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _is_envs_cache_enabled() -> bool:
    """Checked if __getattr__ is wrapped with functools.cache."""
    global __getattr__
    return hasattr(__getattr__, "cache_clear")


def enable_envs_cache() -> None:
    """Enables caching of environment variables. This is useful for performance
    reasons, as it avoids the need to re-evaluate environment variables on
    every call.

    NOTE: Currently, it's invoked after service initialization to reduce
    runtime overhead. This also means that environment variables should NOT
    be updated after the service is initialized.
    """
    if _is_envs_cache_enabled():
        # Avoid wrapping functools.cache multiple times
        return
    # Tag __getattr__ with functools.cache
    global __getattr__
    __getattr__ = functools.cache(__getattr__)

    # Cache all environment variables
    for key in environment_variables:
        __getattr__(key)


def disable_envs_cache() -> None:
    """Resets the environment variables cache. It could be used to isolate environments
    between unit tests.
    """
    global __getattr__
    # If __getattr__ is wrapped by functions.cache, unwrap the caching layer.
    if _is_envs_cache_enabled():
        assert hasattr(__getattr__, "__wrapped__")
        __getattr__ = __getattr__.__wrapped__


def __dir__():
    return list(environment_variables.keys())


def is_set(name: str):
    """Check if an environment variable is explicitly set."""
    if name in environment_variables:
        return name in os.environ
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def compile_factors() -> dict[str, object]:
    """Return env vars used for torch.compile cache keys.

    Start with every known vLLM env var; drop entries in `ignored_factors`;
    hash everything else. This keeps the cache key aligned across workers."""
    ignored_factors: set[str] = {
        "MAX_JOBS",
        "VLLM_PP_TRANSPORT",
        "VLLM_TRITON_JIT_WARMUP_NUM_THREADS",
        # Capture warmup frequency does not change the compiled model.
        "VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME",
        "VLLM_RPC_BASE_PATH",
        "VLLM_USE_MODELSCOPE",
        "VLLM_RINGBUFFER_WARNING_INTERVAL",
        "VLLM_DEBUG_DUMP_PATH",
        # Expert-load dump directory; the counting runs in eager or CUDA graph
        # regions only (DeepSeek-V4.1 on ROCm is not torch.compiled).
        "VLLM_DSV41_EXPERT_COUNTS",
        "VLLM_PORT",
        "VLLM_CACHE_ROOT",
        "VLLM_STARTUP_TIMING_DIR",
        # Runtime memory-plan persistence; does not affect compiled graphs.
        "VLLM_ENABLE_STARTUP_PLAN",
        # PP scheduling, send buffering and step timing run outside the model.
        "VLLM_PP_NUM_MICROBATCHES",
        "VLLM_PP_MICROBATCH_BALANCE",
        "VLLM_PP_PACK_MAX_SEQS",
        "VLLM_PP_PACK_DECODE_STEP_PREFILL_TOKENS",
        "VLLM_PP_PACK_FREE_STEP_PREFILL_TOKENS",
        "VLLM_PP_SEND_BUFFERS",
        "VLLM_PP_RECV_SIDE_STREAM",
        "VLLM_PP_COPY_ENGINE_TP_GATHER",
        "VLLM_PP_COPY_ENGINE_TP_GATHER_MIN_TOKENS",
        "VLLM_PP_STEP_PROFILE_INTERVAL",
        # Location-only derived paths: where a cache/config directory lives
        # cannot affect compiled artifacts, and hashing them means relocating
        # HOME or the XDG roots silently invalidates every compile cache
        # (VLLM_CACHE_ROOT above and VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR below
        # are already ignored for the same reason).
        "VLLM_XLA_CACHE_PATH",
        "VLLM_CONFIG_ROOT",
        "LD_LIBRARY_PATH",
        "VLLM_SERVER_DEV_MODE",
        "VLLM_EXPOSE_DEPLOYMENT_INFO",
        "VLLM_DP_MASTER_IP",
        "VLLM_DP_MASTER_PORT",
        "VLLM_NIXL_SIDE_CHANNEL_HOST",
        "VLLM_RANDOMIZE_DP_DUMMY_INPUTS",
        "VLLM_MODEL_REDIRECT_PATH",
        "VLLM_HOST_IP",
        "VLLM_RAY_BUNDLE_INDICES",
        "VLLM_CHAT_TEMPLATE_FUEL",
        "VLLM_ELASTIC_EP_SCALE_UP_LAUNCH",
        "VLLM_FORCE_AOT_LOAD",
        "S3_ACCESS_KEY_ID",
        "S3_SECRET_ACCESS_KEY",
        "S3_ENDPOINT_URL",
        # Azure Blob connection settings and credentials are frontend-only.
        "AZURE_STORAGE_CONNECTION_STRING",
        "AZURE_STORAGE_ACCOUNT_NAME",
        "AZURE_STORAGE_ENDPOINT_SUFFIX",
        "AZURE_STORAGE_SAS_TOKEN",
        "AZURE_STORAGE_ACCOUNT_KEY",
        # Credential; never affects compiled artifacts and must not be
        # persisted in cache_key_factors.json.
        "VLLM_API_KEY",
        "VLLM_USAGE_STATS_SERVER",
        "VLLM_NO_USAGE_STATS",
        "VLLM_DO_NOT_TRACK",
        "VLLM_LOGGING_LEVEL",
        "VLLM_LOGGING_PREFIX",
        "VLLM_LOGGING_STREAM",
        "VLLM_LOGGING_CONFIG_PATH",
        "VLLM_LOGGING_COLOR",
        "VLLM_LOG_STATS_INTERVAL",
        "VLLM_DEBUG_LOG_API_SERVER_RESPONSE",
        "VLLM_TUNED_CONFIG_FOLDER",
        "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR",
        "VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS",
        "VLLM_TRITON_AUTOTUNE_CACHE_DIR",
        "VLLM_TRITON_AUTOTUNE_FORCE",
        "VLLM_HTTP_TIMEOUT_KEEP_ALIVE",
        "VLLM_HTTP_MAX_REQUEST_BODY_SIZE",
        "VLLM_MAX_TOKENIZE_TOKENS",
        "VLLM_POOLING_PREPROCESSING_TIMEOUT_S",
        "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS",
        "VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS",
        "VLLM_KEEP_ALIVE_ON_ENGINE_DEATH",
        "VLLM_ALLOW_LONG_MAX_MODEL_LEN",
        "VLLM_IMAGE_FETCH_TIMEOUT",
        "VLLM_VIDEO_FETCH_TIMEOUT",
        "VLLM_AUDIO_FETCH_TIMEOUT",
        "VLLM_MEDIA_CACHE",
        "VLLM_MEDIA_CACHE_MAX_SIZE_MB",
        "VLLM_MEDIA_CACHE_TTL_HOURS",
        "VLLM_MEDIA_FETCH_MAX_RETRIES",
        "VLLM_MEDIA_URL_ALLOW_REDIRECTS",
        "VLLM_MEDIA_LOADING_THREAD_COUNT",
        "VLLM_MAX_AUDIO_CLIP_FILESIZE_MB",
        "VLLM_MAX_AUDIO_DECODE_DURATION_S",
        "VLLM_MAX_AUDIO_DECODE_BYTES",
        "VLLM_MAX_AUDIO_PREPROCESS_WORKERS",
        "VLLM_MAX_EMBED_DECODE_BYTES",
        "VLLM_MAX_IMAGE_PIXELS",
        "VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB",
        "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES",
        "VLLM_MAX_MEDIA_PREPROCESSING_BYTES",
        "VLLM_MAX_MEDIA_REQUEST_DOWNLOAD_SIZE_MB",
        "VLLM_VIDEO_LOADER_BACKEND",
        "VLLM_MEDIA_CONNECTOR",
        "VLLM_OBJECT_STORAGE_SHM_BUFFER_NAME",
        "VLLM_ASSETS_CACHE",
        "VLLM_ASSETS_CACHE_MODEL_CLEAN",
        "VLLM_WORKER_MULTIPROC_METHOD",
        "VLLM_ENABLE_V1_MULTIPROCESSING",
        "VLLM_V1_OUTPUT_PROC_CHUNK_SIZE",
        "VLLM_CPU_KVCACHE_SPACE",
        "VLLM_ZENTORCH_WEIGHT_PREPACK",
        "VLLM_TEST_FORCE_LOAD_FORMAT",
        "VLLM_RELOAD_MODE",
        "VLLM_ENABLE_CUDA_COMPATIBILITY",
        "VLLM_CUDA_COMPATIBILITY_PATH",
        "VLLM_SKIP_MODEL_NAME_VALIDATION",
        "LOCAL_RANK",
        "CUDA_VISIBLE_DEVICES",
        "NO_COLOR",
        "VLLM_SKIP_VERSION_SUFFIX",
        # Install-time switches, like VLLM_SKIP_VERSION_SUFFIX above.
        "VLLM_USE_PRECOMPILED",
        "VLLM_USE_PRECOMPILED_RUST",
        "VLLM_SKIP_PRECOMPILED_VERSION_SUFFIX",
        # Frontend selection: the Python and Rust frontends drive the same
        # engine graphs.
        "VLLM_USE_RUST_FRONTEND",
        "VLLM_USE_RUST_BENCH",
        "VLLM_RUST_FRONTEND_PATH",
        "FORCE_COLOR",
        "VLLM_REQUEST_BODY_LOG_LEVEL",
        # Where Engram host tables live; the GPU views and graphs are the same.
        "VLLM_ROCM_ENGRAM_HIP_VMM",
    }

    from vllm.config.utils import normalize_value

    factors: dict[str, object] = {}
    for factor, getter in environment_variables.items():
        if factor in ignored_factors:
            continue

        try:
            raw = getter()
        except Exception as exc:  # pragma: no cover - defensive logging
            logger.warning(
                "Skipping environment variable %s while hashing compile factors: %s",
                factor,
                exc,
            )
            continue

        factors[factor] = normalize_value(raw)

    ray_noset_env_vars = [
        # Refer to
        # https://github.com/ray-project/ray/blob/c584b1ea97b00793d1def71eaf81537d70efba42/python/ray/_private/accelerators/nvidia_gpu.py#L11
        # https://github.com/ray-project/ray/blob/c584b1ea97b00793d1def71eaf81537d70efba42/python/ray/_private/accelerators/amd_gpu.py#L11
        # https://github.com/ray-project/ray/blob/b97d21dab233c2bd8ed7db749a82a1e594222b5c/python/ray/_private/accelerators/amd_gpu.py#L10
        # https://github.com/ray-project/ray/blob/c584b1ea97b00793d1def71eaf81537d70efba42/python/ray/_private/accelerators/npu.py#L12
        # https://github.com/ray-project/ray/blob/c584b1ea97b00793d1def71eaf81537d70efba42/python/ray/_private/accelerators/hpu.py#L12
        # https://github.com/ray-project/ray/blob/c584b1ea97b00793d1def71eaf81537d70efba42/python/ray/_private/accelerators/neuron.py#L14
        # https://github.com/ray-project/ray/blob/c584b1ea97b00793d1def71eaf81537d70efba42/python/ray/_private/accelerators/tpu.py#L38
        # https://github.com/ray-project/ray/blob/c584b1ea97b00793d1def71eaf81537d70efba42/python/ray/_private/accelerators/intel_gpu.py#L10
        # https://github.com/ray-project/ray/blob/c584b1ea97b00793d1def71eaf81537d70efba42/python/ray/_private/accelerators/rbln.py#L10
        "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES",
        "RAY_EXPERIMENTAL_NOSET_ROCR_VISIBLE_DEVICES",
        "RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES",
        "RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES",
        "RAY_EXPERIMENTAL_NOSET_HABANA_VISIBLE_MODULES",
        "RAY_EXPERIMENTAL_NOSET_NEURON_RT_VISIBLE_CORES",
        "RAY_EXPERIMENTAL_NOSET_TPU_VISIBLE_CHIPS",
        "RAY_EXPERIMENTAL_NOSET_ONEAPI_DEVICE_SELECTOR",
        "RAY_EXPERIMENTAL_NOSET_RBLN_RT_VISIBLE_DEVICES",
    ]

    for var in ray_noset_env_vars:
        factors[var] = normalize_value(os.getenv(var))

    return factors
