#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Capture a hung server's state for offline analysis: GPU state, two py-spy
# dumps of every vLLM and LMCache process INTERVAL seconds apart, optional
# cuda-gdb kernel lists, log excerpts, the relevant environment and versions.
# Run it as root (py-spy and cuda-gdb attach with ptrace) once the log shows
# "No available shared memory broadcast block", before
# VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS (300 s by default) kills the workers.
#
#   LOG=vllm-dsv41-<date>.log bash capture_hang.sh
#   CUDA_GDB=1 LOG=... bash capture_hang.sh   # also list the running kernels
#
# Writes $OUT/ and $OUT.tar.gz. Plaintext --api-key values are redacted.
set -uo pipefail

OUT=${OUT:-hang-$(date +%Y%m%d-%H%M%S)}
LOG=${LOG:-$(find . -maxdepth 1 -name 'vllm-dsv41-*.log' -printf '%T@ %p\n' | sort -nr | head -n 1 | cut -d' ' -f2-)}
LMCACHE_LOG=${LMCACHE_LOG:-}
INTERVAL=${INTERVAL:-30}
PYSPY=${PYSPY:-py-spy}
CUDA_GDB=${CUDA_GDB:-0}
CUDA_GDB_BIN=${CUDA_GDB_BIN:-cuda-gdb}
PROC_PATTERN=${PROC_PATTERN:-'VLLM::|vllm serve|vllm-rs|lmcache server'}

mkdir -p "$OUT"/pyspy/1 "$OUT"/pyspy/2 "$OUT"/cuda_gdb "$OUT"/logs
exec 3>&1 4>&2 > >(tee "$OUT/capture.txt") 2>&1

redact() {
    sed -E 's/(--api-key[= ])[^ ]+/\1<redacted>/g'
}

name_of() {
    ps -o args= -p "$1" 2>/dev/null \
        | awk '{n = split($1, a, "/"); s = a[n]; if ($2 != "" && $2 !~ /^-/) s = s "_" $2; print s}' \
        | cut -c1-48 | tr -c 'A-Za-z0-9_.:\n-' '_'
}

gpu_snapshot() {
    nvidia-smi --query-gpu=index,pci.bus_id,utilization.gpu,power.draw,memory.used,clocks.sm,clocks_throttle_reasons.active \
        --format=csv >"$OUT/nvidia_smi_$1.csv" 2>&1
}

echo "== capture into $OUT at $(date -Is) on $(uname -n)"
uname -a >"$OUT/host.txt"
uptime >>"$OUT/host.txt"

echo "== processes"
# Skip shells, tee and the like whose command line merely mentions the pattern.
mapfile -t PIDS < <(for pid in $(pgrep -f "$PROC_PATTERN"); do
    case "$(ps -o comm= -p "$pid")" in
        bash | sh | zsh | tee | grep | timeout | sudo | tmux* | screen | bwrap | "") ;;
        *) echo "$pid" ;;
    esac
done)
if [ "${#PIDS[@]}" -eq 0 ]; then
    echo "no process matches PROC_PATTERN=$PROC_PATTERN"
    exit 1
fi
ps -o pid,ppid,stat,pcpu,rss,etime,args -p "$(IFS=,; echo "${PIDS[*]}")" | redact \
    | tee "$OUT/processes.txt" | cut -c1-160

echo "== GPU state"
gpu_snapshot 1
nvidia-smi --query-compute-apps=pid,gpu_bus_id,used_memory --format=csv >"$OUT/nvidia_smi_apps.csv" 2>&1
nvidia-smi topo -m >"$OUT/nvidia_smi_topo.txt" 2>&1
cat "$OUT/nvidia_smi_1.csv"

dump_round() {
    local round=$1 pid jobs=()
    for pid in "${PIDS[@]}"; do
        timeout 60 "$PYSPY" dump --pid "$pid" 2>&1 | redact \
            >"$OUT/pyspy/$round/$pid-$(name_of "$pid").txt" &
        jobs+=($!)
    done
    wait "${jobs[@]}"
}

echo "== py-spy round 1"
command -v "$PYSPY" >/dev/null || echo "py-spy not found (PYSPY=$PYSPY): pip install py-spy"
dump_round 1
echo "   waiting ${INTERVAL}s"
sleep "$INTERVAL"
echo "== py-spy round 2"
dump_round 2
gpu_snapshot 2

if [ "$CUDA_GDB" = 1 ]; then
    # Attaching stops the process while cuda-gdb reads the GPU state.
    echo "== cuda-gdb: running kernels per worker"
    for pid in "${PIDS[@]}"; do
        case "$(ps -o args= -p "$pid")" in *Worker*) ;; *) continue ;; esac
        timeout 180 "$CUDA_GDB_BIN" -q -p "$pid" -batch \
            -ex "info cuda devices" -ex "info cuda kernels" \
            >"$OUT/cuda_gdb/$pid-$(name_of "$pid").txt" 2>&1
    done
fi

echo "== logs"
LOG_PATTERN='<preempted>|Rearranging experts|Async EPLB|did not finish within|Some keys not found|wrapped onto worker slot|Traceback|ERROR|RPC call to|No available shared memory broadcast block|PP transport|PP send ring|kv_layout=|mega mHC|NCCL_'
for f in "$LOG" "$LMCACHE_LOG"; do
    if [ -z "$f" ] || [ ! -f "$f" ]; then continue; fi
    base=$(basename "$f")
    grep -nE "$LOG_PATTERN" "$f" | redact | tail -n 400 >"$OUT/logs/$base.matches"
    tail -n 500 "$f" | redact >"$OUT/logs/$base.tail"
    echo "   $f: $(wc -l <"$OUT/logs/$base.matches") matching lines"
done
[ -n "$LOG" ] || echo "   LOG not set and no vllm-dsv41-*.log here"
dmesg -T 2>/dev/null | grep -iE 'xid|nvrm' | tail -n 100 >"$OUT/dmesg_xid.txt"
echo "   dmesg Xid/NVRM lines: $(wc -l <"$OUT/dmesg_xid.txt")"

echo "== environment and versions"
WORKER=$(for pid in "${PIDS[@]}"; do
    case "$(ps -o args= -p "$pid")" in *Worker*) echo "$pid" ;; esac
done | head -n 1)
for pid in "${PIDS[@]}"; do
    case "$pid:$(ps -o args= -p "$pid")" in
        "$WORKER:"* | *"lmcache server"*) ;;
        *) continue ;;
    esac
    tr '\0' '\n' <"/proc/$pid/environ" 2>/dev/null \
        | grep -E '^(VLLM_|NCCL_|CUDA_|LMCACHE_|PYTORCH_|TORCH_|FLASHINFER_)' \
        | grep -viE 'KEY|TOKEN|SECRET|PASSWORD' | sort >"$OUT/env_$pid-$(name_of "$pid").txt"
done
PY=${PY:-$(readlink -f "/proc/${WORKER:-${PIDS[0]}}/exe")}
"$PY" - >"$OUT/versions.txt" 2>&1 <<'EOF'
import importlib

for name in ("vllm", "lmcache", "flashinfer", "torch"):
    try:
        mod = importlib.import_module(name)
        print(f"{name} {getattr(mod, '__version__', '?')} {mod.__file__}")
    except Exception as e:
        print(f"{name}: {e!r}")
import torch

print("torch cuda", torch.version.cuda, "nccl", torch.cuda.nccl.version())
EOF
cat "$OUT/versions.txt"

echo
echo "== summary (py-spy round 2; 'same' = no change across ${INTERVAL}s)"
classify() {
    local f=$1 main
    main=$(awk '/^Thread .*"MainThread"/{p=1; print; next} /^Thread /{p=0} p' "$f")
    [ -n "$main" ] || { head -n 1 "$f"; return; }
    local state
    state=$(echo "$main" | head -n 1 | grep -oE '\((active\+gil|active|idle)[^)]*\)')
    if echo "$main" | grep -qE 'ShmCpuAllReduce|cpu_all_reduce|sync_cudagraph_and_dp_padding'; then
        echo "DP CPU all-reduce, waiting for the DP peer $state"
    elif echo "$main" | grep -q 'collective_rpc'; then
        echo "engine: waiting for workers ($(echo "$main" | grep -oE 'execute_dummy_batch|execute_model|sample_tokens' | head -n 1)) $state"
    elif echo "$main" | grep -qE 'worker_busy_loop' && echo "$main" | grep -qE 'dequeue|acquire_read'; then
        echo "worker idle, waiting for the next RPC $state"
    elif echo "$main" | grep -qE 'irecv|recv_tensor_dict|wait_for_comm'; then
        echo "waiting for the PP activations $state"
    elif echo "$main" | grep -qE 'forward|_dummy_run|execute_model|sample_tokens|propose'; then
        echo "launching GPU work; if 'same', the CUDA queue is full: GPU stuck $state"
        echo "$main" | sed -n '2,4p' | sed 's/^/        /'
    else
        echo "$state"
        echo "$main" | sed -n '2,3p' | sed 's/^/        /'
    fi
}
for f in "$OUT"/pyspy/2/*.txt; do
    [ -f "$f" ] || continue
    first="$OUT/pyspy/1/$(basename "$f")"
    if ! grep -q '^Thread ' "$f"; then
        printf '%-60s %s\n' "$(basename "$f" .txt)" "py-spy failed: $(grep -v '^Process\|^Python\|^$' "$f" | head -n 1)"
        continue
    fi
    same=changed
    if diff -q <(grep -v '^Process\|^Python' "$first") <(grep -v '^Process\|^Python' "$f") >/dev/null 2>&1; then
        same=same
    fi
    printf '%-60s [%s] %s\n' "$(basename "$f" .txt)" "$same" "$(classify "$f" | head -n 1)"
    classify "$f" | sed -n '2,$p'
done
echo
echo "GPU utilization / power, round 1 -> round 2:"
paste -d' ' <(cut -d, -f1,3,4 "$OUT/nvidia_smi_1.csv") <(cut -d, -f3,4 "$OUT/nvidia_smi_2.csv")
if [ "$CUDA_GDB" = 1 ]; then
    echo
    echo "Running kernels (cuda-gdb):"
    for f in "$OUT"/cuda_gdb/*.txt; do
        [ -f "$f" ] || continue
        echo "  $(basename "$f" .txt):"
        grep -E 'Active|Sleeping|No CUDA kernels|rror' "$f" | cut -c1-200 | sed 's/^/    /'
    done
fi

echo
echo "== writing $OUT.tar.gz"
exec 1>&3 2>&4 3>&- 4>&-
sleep 1
tar czf "$OUT.tar.gz" "$OUT" && echo "wrote $OUT.tar.gz"
