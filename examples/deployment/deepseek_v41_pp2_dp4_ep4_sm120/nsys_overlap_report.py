# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-GPU communication/compute overlap of the steps in an Nsight Systems trace.

Reads the SQLite export of a trace taken with `--profiler-config
'{"profiler":"cuda"}'` (see NSYS_GUIDE.md). Each worker step is an NVTX range
`execute_context_<n>(<tokens>)_generation_<m>(<tokens>)`; a step owns the
kernels and memcpys launched from that thread inside the range. Per GPU it
reports, averaged over the selected steps:

  wall      first start to last end of the step's GPU work
  compute   union of non-communication kernels
  comm      union of communication kernels and peer (PtoP) copies
  overlap   comm that runs while compute runs
  exposed   comm - overlap: communication on the critical path
  idle      wall - (compute | comm): nothing runs (host, launch or waits)

and per stream the busy time and top kernels, to tell the main stream from the
side streams.

    nsys export --type sqlite -o run.sqlite run.nsys-rep
    python nsys_overlap_report.py run.sqlite --min-ctx-tokens 2048
"""

import argparse
import re
import sqlite3
from collections import defaultdict

DEFAULT_COMM = (
    r"(?i)nccl|b12x|allreduce|all_reduce|allgather|all_gather"
    r"|reducescatter|reduce_scatter|flaglaunch"
)
STEP = re.compile(r"execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)")
PTOP = 10  # CUPTI_ACTIVITY_MEMCPY_KIND_PTOP


def union(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def length(merged):
    return sum(end - start for start, end in merged)


def intersect(a, b):
    """Total length where two merged interval lists overlap."""
    i = j = total = 0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if lo < hi:
            total += hi - lo
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def columns(db, table):
    return {row[1] for row in db.execute(f"PRAGMA table_info({table})")}


def load_steps(db, min_ctx_tokens, max_ctx_tokens):
    cols = columns(db, "NVTX_EVENTS")
    text = "COALESCE(e.text, s.value)" if "textId" in cols else "e.text"
    join = "LEFT JOIN StringIds s ON s.id = e.textId" if "textId" in cols else ""
    rows = db.execute(
        f"SELECT e.start, e.end, e.globalTid, {text} FROM NVTX_EVENTS e {join} "
        "WHERE e.end IS NOT NULL"
    )
    steps = []
    for start, end, tid, name in rows:
        match = STEP.search(name or "")
        if match is None:
            continue
        ctx_tokens = int(match.group(2))
        if min_ctx_tokens <= ctx_tokens <= max_ctx_tokens:
            steps.append((start, end, tid, name))
    return steps


def load_names(db):
    return dict(db.execute("SELECT id, value FROM StringIds"))


def step_activity(db, step, names, comm, slack_ns):
    """(device, stream, start, end, name, is_comm) of a step's GPU work: what
    any thread of the step's process launched inside its NVTX range (DBO runs
    microbatches on threads of their own), run within `slack_ns` after it."""
    start, end, tid, _ = step
    pid = tid >> 24
    corr = {
        row[0]
        for row in db.execute(
            "SELECT correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME "
            "WHERE (globalTid >> 24) = ? AND start >= ? AND start <= ?",
            (pid, start, end),
        )
    }
    if not corr:
        return []
    name_col = (
        "demangledName"
        if "demangledName" in columns(db, "CUPTI_ACTIVITY_KIND_KERNEL")
        else "shortName"
    )
    window = (start, end + slack_ns)
    out = []
    for row in db.execute(
        f"SELECT deviceId, streamId, start, end, {name_col}, correlationId, globalPid "
        "FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start >= ? AND start <= ?",
        window,
    ):
        device, stream, k_start, k_end, name_id, cid, gpid = row
        if cid in corr and gpid >> 24 == pid:
            name = names.get(name_id, str(name_id))
            out.append((device, stream, k_start, k_end, name, bool(comm.search(name))))
    for row in db.execute(
        "SELECT deviceId, streamId, start, end, copyKind, correlationId, globalPid "
        "FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE start >= ? AND start <= ?",
        window,
    ):
        device, stream, m_start, m_end, kind, cid, gpid = row
        if cid in corr and gpid >> 24 == pid:
            name = "Memcpy PtoP" if kind == PTOP else f"Memcpy kind {kind}"
            out.append((device, stream, m_start, m_end, name, kind == PTOP))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("sqlite")
    parser.add_argument("--min-ctx-tokens", type=int, default=0)
    parser.add_argument("--max-ctx-tokens", type=int, default=1 << 62)
    parser.add_argument("--comm-regex", default=DEFAULT_COMM)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument(
        "--slack-ms",
        type=float,
        default=2000.0,
        help="how long after its NVTX range a step's GPU work may still run",
    )
    args = parser.parse_args()

    db = sqlite3.connect(args.sqlite)
    comm = re.compile(args.comm_regex)
    names = load_names(db)
    steps = load_steps(db, args.min_ctx_tokens, args.max_ctx_tokens)
    steps = sorted(steps)[: args.max_steps]
    print(f"{len(steps)} steps selected")
    if not steps:
        return

    totals = defaultdict(lambda: defaultdict(float))
    counts = defaultdict(int)
    streams = defaultdict(lambda: defaultdict(float))
    stream_kernels = defaultdict(lambda: defaultdict(float))
    for step in steps:
        by_device = defaultdict(list)
        for item in step_activity(db, step, names, comm, args.slack_ms * 1e6):
            by_device[item[0]].append(item)
        for device, items in by_device.items():
            comp = union([(s, e) for _, _, s, e, _, c in items if not c])
            com = union([(s, e) for _, _, s, e, _, c in items if c])
            wall = max(e for *_, e, _, _ in items) - min(s for _, _, s, *_ in items)
            busy = length(union(comp + com))
            ov = intersect(comp, com)
            t = totals[device]
            t["wall"] += wall
            t["compute"] += length(comp)
            t["comm"] += length(com)
            t["overlap"] += ov
            t["exposed"] += length(com) - ov
            t["idle"] += wall - busy
            counts[device] += 1
            for _, stream, s, e, name, _ in items:
                streams[device][stream] += e - s
                stream_kernels[(device, stream)][name] += e - s

    ms = 1e-6
    header = ("gpu", "steps", "wall", "compute", "comm", "overlap", "exposed", "idle")
    print("\nper-step averages in ms")
    print("{:>4} {:>6} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9}".format(*header))
    for device in sorted(totals):
        n = counts[device]
        t = totals[device]
        print(
            f"{device:>4} {n:>6} "
            + " ".join(
                f"{t[k] / n * ms:>9.2f}"
                for k in ("wall", "compute", "comm", "overlap", "exposed", "idle")
            )
        )
    computes = [totals[d]["compute"] / counts[d] for d in totals]
    if len(computes) > 1:
        print(
            f"\ncompute spread across GPUs: {(max(computes) - min(computes)) * ms:.2f}"
            " ms per step (rank imbalance; ranks of different PP stages differ "
            "by design)"
        )

    print("\nstreams (busy ms per step, top kernels)")
    for device in sorted(streams):
        n = counts[device]
        for stream, busy in sorted(streams[device].items(), key=lambda x: -x[1]):
            top = sorted(stream_kernels[(device, stream)].items(), key=lambda x: -x[1])
            top_text = "; ".join(
                f"{name[:60]} {t / n * ms:.2f}" for name, t in top[: args.top]
            )
            print(f"  gpu {device} stream {stream}: {busy / n * ms:.2f}  | {top_text}")


if __name__ == "__main__":
    main()
