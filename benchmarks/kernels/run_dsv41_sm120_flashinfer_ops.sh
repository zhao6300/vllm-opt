#!/usr/bin/env bash
# Run the full DSv4.1 SM120 FlashInfer offline benchmarks and save the log.
#
# Run this with the serving processes stopped (or on a free SM120 machine).
# The script refuses to start when any GPU has less than MIN_FREE_MIB free,
# unless FORCE=1 is set.
#
# Overridable environment variables:
#   PYTHON_BIN          Python interpreter (default: /opt/venv/bin/python)
#   SINGLE_GPU          GPU used by mhc / moe_local (default: 0)
#   MULTI_GPUS          GPUs used by pcie_sp / moe_ep (default: 0,1,2,3)
#   WORLD               World size for pcie_sp / moe_ep (default: 4)
#   MOE_LOCAL_BACKENDS  Comma list for moe_local; auto-detected when unset
#   LOG_FILE            Output log path (default: timestamped file under results/)
#   MIN_FREE_MIB        Required free memory per GPU (default: 30000)
#   FORCE               Set to 1 to skip the free-memory guard

set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-/opt/venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="$(command -v python)"
fi

SINGLE_GPU="${SINGLE_GPU:-0}"
MULTI_GPUS="${MULTI_GPUS:-0,1,2,3}"
WORLD="${WORLD:-4}"
MIN_FREE_MIB="${MIN_FREE_MIB:-30000}"

RESULTS_DIR="$ROOT/benchmarks/kernels/results"
mkdir -p "$RESULTS_DIR"
if [[ -z "${LOG_FILE:-}" ]]; then
  LOG_FILE="$RESULTS_DIR/dsv41_sm120_flashinfer_ops_$(date +%Y%m%d_%H%M%S).log"
fi
LOG_FILE="$(realpath -m "$LOG_FILE")"
mkdir -p "$(dirname "$LOG_FILE")"
: > "$LOG_FILE"
ln -sfn "$LOG_FILE" "$RESULTS_DIR/latest.log"

log() {
  echo "$*" | tee -a "$LOG_FILE"
}

log "===== DSv4.1 SM120 FlashInfer benchmark run ====="
log "date: $(date '+%F %T %Z')"
log "host: $(hostname)"
log "git: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
log "python: $PYTHON_BIN ($("$PYTHON_BIN" -V 2>&1))"
log "single_gpu: $SINGLE_GPU multi_gpus: $MULTI_GPUS world: $WORLD"
log "log_file: $LOG_FILE"

log ""
log "===== GPU state ====="
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu \
  --format=csv,noheader 2>&1 | tee -a "$LOG_FILE" || true

if [[ "${FORCE:-0}" != "1" ]]; then
  low="$(
    nvidia-smi --query-gpu=index,memory.used,memory.total \
      --format=csv,noheader,nounits 2>/dev/null |
      awk -F', ' -v min="$MIN_FREE_MIB" \
        '$3 - $2 < min {printf "%s:%dMiB ", $1, $3 - $2}'
  )"
  if [[ -n "$low" ]]; then
    log ""
    log "ERROR: GPUs with < ${MIN_FREE_MIB} MiB free: $low"
    log "Stop the serving processes first, or set FORCE=1 to override."
    exit 1
  fi
fi

log ""
log "===== environment ====="
env | grep -E \
  '^(VLLM_FLASHINFER_DSV41_SM120|VLLM_FLASHINFER_MOE_EP_SM120|VLLM_MXFP8_GEMM_BACKEND|NCCL_HOME|CUDA_VISIBLE_DEVICES)' \
  | sort | tee -a "$LOG_FILE" || true

log ""
log "===== preflight (Python / FlashInfer / device support) ====="
CUDA_VISIBLE_DEVICES="$SINGLE_GPU" "$PYTHON_BIN" - <<'PY' 2>&1 | tee -a "$LOG_FILE"
import torch
import vllm.envs as envs
from vllm.model_executor.layers.fused_moe.experts.flashinfer_unified_mxfp4_moe import (
    FlashInferCutileMxfp4Experts,
    FlashInferSm12xMxfp4Experts,
)
from vllm.model_executor.layers.fused_moe.flashinfer_moe_ep import (
    _has_sm120_cake_megamoe,
    sm120_moe_ep_kernel,
)
from vllm.models.deepseek_v41.nvidia.ops.flashinfer_mega_mhc import (
    sm120_mega_mhc_supported,
)

print("torch:", torch.__version__, "cuda:", torch.version.cuda)
try:
    import flashinfer
    print("flashinfer:", flashinfer.__version__)
except Exception as err:  # noqa: BLE001
    print("flashinfer import failed:", err)
print("device:", torch.cuda.get_device_name(0))
print("sm120_mega_mhc_supported:", sm120_mega_mhc_supported(5120, 4))
print("sm12x_cutedsl supported:", FlashInferSm12xMxfp4Experts._supports_current_device())
print("cutile supported:", FlashInferCutileMxfp4Experts._supports_current_device())
print("moe_ep kernel:", sm120_moe_ep_kernel())
print("sm120 cake available:", _has_sm120_cake_megamoe())
print("env defaults:", {
    "MEGA_MHC": envs.VLLM_FLASHINFER_DSV41_SM120_MEGA_MHC,
    "MOE_EP_KERNEL": envs.VLLM_FLASHINFER_DSV41_SM120_MOE_EP_KERNEL,
    "UNIFIED_MOE": envs.VLLM_FLASHINFER_DSV41_SM120_UNIFIED_MOE,
    "PCIE_IPC_SP": envs.VLLM_FLASHINFER_DSV41_SM120_PCIE_IPC_SP,
})
PY

# Auto-select moe_local backends when not provided.
if [[ -z "${MOE_LOCAL_BACKENDS:-}" ]]; then
  MOE_LOCAL_BACKENDS="sm12x_cutedsl"
  if CUDA_VISIBLE_DEVICES="$SINGLE_GPU" "$PYTHON_BIN" - <<'PY' >/dev/null 2>&1
from vllm.model_executor.layers.fused_moe.experts.flashinfer_unified_mxfp4_moe import (
    FlashInferCutileMxfp4Experts,
)
raise SystemExit(0 if FlashInferCutileMxfp4Experts._supports_current_device() else 1)
PY
  then
    MOE_LOCAL_BACKENDS="${MOE_LOCAL_BACKENDS},cutile"
  fi
fi
log ""
log "moe_local backends: $MOE_LOCAL_BACKENDS"

RESULTS=()

run_case() {
  local name="$1"
  shift
  log ""
  log "===== [$(date '+%F %T')] CASE: $name ====="
  log "CMD: $*"
  local start
  start="$(date +%s)"
  "$@" 2>&1 | tee -a "$LOG_FILE"
  local status="${PIPESTATUS[0]}"
  local elapsed=$(( $(date +%s) - start ))
  log "===== CASE $name EXIT=$status ELAPSED=${elapsed}s ====="
  RESULTS+=("$name|exit=$status|elapsed=${elapsed}s")
}

run_case mhc \
  env CUDA_VISIBLE_DEVICES="$SINGLE_GPU" \
  "$PYTHON_BIN" benchmarks/kernels/benchmark_dsv41_sm120_flashinfer_ops.py mhc

run_case moe_local \
  env CUDA_VISIBLE_DEVICES="$SINGLE_GPU" \
  "$PYTHON_BIN" benchmarks/kernels/benchmark_dsv41_sm120_flashinfer_ops.py moe_local \
  --experts 384 --backends "$MOE_LOCAL_BACKENDS"

run_case pcie_sp \
  env CUDA_VISIBLE_DEVICES="$MULTI_GPUS" \
  "$PYTHON_BIN" benchmarks/kernels/benchmark_dsv41_sm120_flashinfer_ops.py pcie_sp \
  --world "$WORLD"

if "$PYTHON_BIN" - <<'PY' >/dev/null 2>&1
import importlib.util
raise SystemExit(0 if importlib.util.find_spec("nvshmem") is not None else 1)
PY
then
  run_case moe_ep_cutedsl \
    env CUDA_VISIBLE_DEVICES="$MULTI_GPUS" \
    "$PYTHON_BIN" benchmarks/kernels/benchmark_dsv41_sm120_flashinfer_ops.py \
    moe_ep_cutedsl --world "$WORLD" --experts 384
else
  log ""
  log "===== SKIP moe_ep_cutedsl: nvshmem4py is not installed ====="
  RESULTS+=("moe_ep_cutedsl|exit=skip|reason=no nvshmem4py")
fi

if CUDA_VISIBLE_DEVICES="$SINGLE_GPU" "$PYTHON_BIN" - <<'PY' >/dev/null 2>&1
from vllm.model_executor.layers.fused_moe.flashinfer_moe_ep import (
    _has_sm120_cake_megamoe,
)
raise SystemExit(0 if _has_sm120_cake_megamoe() else 1)
PY
then
  run_case moe_ep \
    env CUDA_VISIBLE_DEVICES="$MULTI_GPUS" \
    "$PYTHON_BIN" benchmarks/kernels/benchmark_dsv41_sm120_flashinfer_ops.py moe_ep \
    --world "$WORLD" --experts 384 --transport auto
else
  log ""
  log "===== SKIP moe_ep: SM120 cake/nosync needs NCCL 2.30.7 ====="
  RESULTS+=("moe_ep|exit=skip|reason=no NCCL 2.30.7")
fi

log ""
log "===== SUMMARY ====="
for row in "${RESULTS[@]}"; do
  log "$row"
done
log "LOG_FILE=$LOG_FILE"
log "LATEST=$RESULTS_DIR/latest.log"
