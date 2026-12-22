#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# A/B of the decode overlap experiments, one server per configuration:
#
#   base          all three flags off
#   pdl           VLLM_DSV41_EARLY_PDL_TRIGGER=1 (TileLang mHC + Q/KV norm-quant
#                 trigger their PDL dependents early)
#   idxq          VLLM_DSV41_INDEXER_Q_OVERLAP=1 (indexer queries on an aux
#                 stream beside the Q chain)
#   engram        VLLM_DSV41_ENGRAM_KV_LOOKAHEAD=1 (Engram wkv GEMM one layer
#                 early on a side stream)
#   engram2       VLLM_DSV41_ENGRAM_KV_LOOKAHEAD=2 (also its row and output
#                 all-gathers, on the side stream's own NCCL communicator)
#   all           the first three flags
#   dbo           --enable-dbo on the PP layout (all-reduce-overlap per stage)
#   dbo_all       dbo with the three flags (ENGRAM_KV_LOOKAHEAD is off while a
#                 step is split)
#   nopp_base     PP_SIZE=1 TP_SIZE=$NOPP_TP, DBO off
#   nopp_dbo      the same with --enable-dbo
#
# DBO_DECODE_TOKENS / DBO_PREFILL_TOKENS set the split thresholds (serve.sh).
#
# Every server logs the PP step profile (VLLM_PP_STEP_PROFILE_INTERVAL); compare
# `step`, `execute`, `token_wait` and `recv_wait` next to the bench results.
# The flags only take effect in FULL CUDA graph replays of decode-size steps
# (at most VLLM_MULTI_STREAM_GEMM_TOKEN_THRESHOLD tokens).
#
#   MODEL=/models/DeepSeek-V4.1-Flash PP_SIZE=2 TP_SIZE=4 DP_SIZE=1 \
#       bash bench_overlap_ab.sh
#   ONLY="base idxq" ...   runs a subset.
#
# The flags change scheduling and kernel launch order only, but the overlaps
# also change which kernels run concurrently: run a short accuracy check
# (e.g. lm_eval gsm8k) on the winning configuration before adopting it.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MODEL=${MODEL:?set MODEL}
PORT=${PORT:-8000}
RESULT_DIR=${RESULT_DIR:-$HERE/results/overlap-$(date +%Y%m%d-%H%M%S)}
CONCURRENCIES=${CONCURRENCIES:-"1 16 32 64"}
PROMPTS_PER_CONCURRENCY=${PROMPTS_PER_CONCURRENCY:-8}
MIN_PROMPTS=${MIN_PROMPTS:-32}
INPUT_LEN=${INPUT_LEN:-2048}
OUTPUT_LEN=${OUTPUT_LEN:-512}
# The live layout by default; serve.sh's own defaults are PP2 x TP1 x DP4.
export PP_SIZE=${PP_SIZE:-2}
export TP_SIZE=${TP_SIZE:-4}
export DP_SIZE=${DP_SIZE:-1}
# Tensor parallel size of the no-PP pair (all GPUs in one stage).
NOPP_TP=${NOPP_TP:-$((PP_SIZE * TP_SIZE))}
export VLLM_PP_STEP_PROFILE_INTERVAL=${VLLM_PP_STEP_PROFILE_INTERVAL:-200}
mkdir -p "$RESULT_DIR"

# name EARLY_PDL INDEXER_Q ENGRAM_KV PP TP DBO
CONFIGS=(
    "base 0 0 0 $PP_SIZE $TP_SIZE 0"
    "pdl 1 0 0 $PP_SIZE $TP_SIZE 0"
    "idxq 0 1 0 $PP_SIZE $TP_SIZE 0"
    "engram 0 0 1 $PP_SIZE $TP_SIZE 0"
    "engram2 0 0 2 $PP_SIZE $TP_SIZE 0"
    "all 1 1 1 $PP_SIZE $TP_SIZE 0"
    "dbo 0 0 0 $PP_SIZE $TP_SIZE 1"
    "dbo_all 1 1 1 $PP_SIZE $TP_SIZE 1"
    "nopp_base 0 0 0 1 $NOPP_TP 0"
    "nopp_dbo 0 0 0 1 $NOPP_TP 1"
)
if [ -n "${ONLY:-}" ]; then
    filtered=()
    for config in "${CONFIGS[@]}"; do
        for want in $ONLY; do
            [ "${config%% *}" = "$want" ] && filtered+=("$config")
        done
    done
    CONFIGS=("${filtered[@]}")
fi

wait_ready() {
    local pid=$1
    for _ in $(seq 1 360); do
        if curl -sf "http://localhost:$PORT/health" >/dev/null; then
            return 0
        fi
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "server exited during startup" >&2
            return 1
        fi
        sleep 10
    done
    echo "server not ready after 1h" >&2
    return 1
}

for config in "${CONFIGS[@]}"; do
    read -r name early_pdl indexer_q engram_kv pp tp dbo <<<"$config"
    echo "=== $name ==="
    VLLM_DSV41_EARLY_PDL_TRIGGER=$early_pdl \
        VLLM_DSV41_INDEXER_Q_OVERLAP=$indexer_q \
        VLLM_DSV41_ENGRAM_KV_LOOKAHEAD=$engram_kv \
        PP_SIZE=$pp TP_SIZE=$tp DBO=$dbo PORT=$PORT MODEL=$MODEL \
        bash "$HERE/serve.sh" >"$RESULT_DIR/$name.server.log" 2>&1 &
    pid=$!
    if wait_ready "$pid"; then
        for c in $CONCURRENCIES; do
            n=$((c * PROMPTS_PER_CONCURRENCY))
            vllm bench serve \
                --model "$MODEL" --port "$PORT" \
                --dataset-name random \
                --random-input-len "$INPUT_LEN" --random-output-len "$OUTPUT_LEN" \
                --num-prompts $((n > MIN_PROMPTS ? n : MIN_PROMPTS)) \
                --max-concurrency "$c" --ignore-eos \
                --percentile-metrics ttft,tpot,itl,e2el \
                --save-result --result-dir "$RESULT_DIR" \
                --result-filename "${name}_c${c}.json"
        done
        grep "PP step profile" "$RESULT_DIR/$name.server.log" \
            >"$RESULT_DIR/$name.step_profile.txt" || true
    fi
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
done

echo "Results in $RESULT_DIR"
python "$HERE/summarize_results.py" "$RESULT_DIR" || true
