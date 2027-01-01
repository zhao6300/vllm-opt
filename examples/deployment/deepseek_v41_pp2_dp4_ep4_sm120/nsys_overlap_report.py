# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-GPU communication/compute overlap over a window of an Nsight Systems trace.

Reads the SQLite export of a trace (see NSYS_GUIDE.md) and, per GPU, over the
whole capture or a `--start`/`--end` window (seconds from the first GPU
activity), reports:

  span      first start to last end of the GPU's work in the window
  compute   union of non-communication kernels
  comm      union of communication kernels and peer (PtoP) copies
  overlap   comm that runs while compute runs
  exposed   comm - overlap: communication on the critical path
  idle      span - (compute | comm): nothing runs (host, launch, PP waits)

plus per stream the busy time and top kernels, and the kernel names counted as
communication, to check the classification. Steps are not matched to their
host-side NVTX ranges: with async scheduling the GPU runs tens of ms behind
the host, so capture each phase (prefill, decode) on its own instead.

    nsys export --type sqlite -o run.sqlite run.nsys-rep
    python nsys_overlap_report.py run.sqlite
"""

import argparse
import re
import sqlite3
from collections import defaultdict

# b12x's GEMM, mHC and MoE kernels are compute; only its comm kernels count.
DEFAULT_COMM = (
    r"(?i)nccl|b12xcomm|cross_device_reduce|all_?reduce|all_?gather"
    r"|reduce_?scatter|flaglaunch"
)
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


def load_activity(db, comm, start_s, end_s):
    """(device, stream, start, end, name, is_comm) in the window, clipped to it."""
    names = dict(db.execute("SELECT id, value FROM StringIds"))
    kernel_cols = {
        r[1] for r in db.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")
    }
    name_col = "demangledName" if "demangledName" in kernel_cols else "shortName"
    rows = [
        (device, stream, start, end, names.get(name_id, str(name_id)))
        for device, stream, start, end, name_id in db.execute(
            f"SELECT deviceId, streamId, start, end, {name_col} "
            "FROM CUPTI_ACTIVITY_KIND_KERNEL"
        )
    ]
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master")}
    if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
        rows += [
            (device, stream, start, end, "Memcpy PtoP")
            for device, stream, start, end in db.execute(
                "SELECT deviceId, streamId, start, end "
                "FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind = ?",
                (PTOP,),
            )
        ]
    if not rows:
        return []
    origin = min(r[2] for r in rows)
    lo = origin + int(start_s * 1e9)
    hi = origin + int(end_s * 1e9) if end_s is not None else None
    out = []
    for device, stream, start, end, name in rows:
        start, end = max(start, lo), end if hi is None else min(end, hi)
        if start < end:
            is_comm = name == "Memcpy PtoP" or bool(comm.search(name))
            out.append((device, stream, start, end, name, is_comm))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("sqlite")
    parser.add_argument("--start", type=float, default=0.0, help="window start (s)")
    parser.add_argument("--end", type=float, default=None, help="window end (s)")
    parser.add_argument("--comm-regex", default=DEFAULT_COMM)
    parser.add_argument("--top", type=int, default=5)
    args = parser.parse_args()

    db = sqlite3.connect(args.sqlite)
    items = load_activity(db, re.compile(args.comm_regex), args.start, args.end)
    if not items:
        print("no GPU activity in the window")
        return
    by_device = defaultdict(list)
    for item in items:
        by_device[item[0]].append(item)

    ms = 1e-6
    keys = ("span", "compute", "comm", "overlap", "exposed", "idle")
    print("per GPU, ms (percent of comm for overlap/exposed)")
    print("{:>4} ".format("gpu") + " ".join(f"{k:>14}" for k in keys))
    for device in sorted(by_device):
        rows = by_device[device]
        comp = union([(s, e) for _, _, s, e, _, c in rows if not c])
        com = union([(s, e) for _, _, s, e, _, c in rows if c])
        span = max(r[3] for r in rows) - min(r[2] for r in rows)
        overlap = intersect(comp, com)
        values = {
            "span": span,
            "compute": length(comp),
            "comm": length(com),
            "overlap": overlap,
            "exposed": length(com) - overlap,
            "idle": span - length(union(comp + com)),
        }
        cells = []
        for key in keys:
            cell = f"{values[key] * ms:.1f}"
            if key in ("overlap", "exposed") and values["comm"]:
                cell += f" ({100 * values[key] / values['comm']:.0f}%)"
            cells.append(f"{cell:>14}")
        print(f"{device:>4} " + " ".join(cells))

    print("\nstreams: busy ms, top kernels ([c] = counted as comm)")
    for device in sorted(by_device):
        per_stream = defaultdict(lambda: defaultdict(float))
        flags = {}
        for _, stream, s, e, name, is_comm in by_device[device]:
            per_stream[stream][name] += e - s
            flags[name] = is_comm
        for stream, kernels in sorted(
            per_stream.items(), key=lambda x: -sum(x[1].values())
        ):
            top = sorted(kernels.items(), key=lambda x: -x[1])[: args.top]
            text = "; ".join(
                f"{'[c] ' if flags[n] else ''}{n[:50]} {t * ms:.1f}" for n, t in top
            )
            print(
                f"  gpu {device} s{stream}: {sum(kernels.values()) * ms:.1f} | {text}"
            )

    comm_names = defaultdict(float)
    for _, _, s, e, name, is_comm in items:
        if is_comm:
            comm_names[name] += e - s
    print("\nkernels counted as comm (all GPUs, ms):")
    for name, t in sorted(comm_names.items(), key=lambda x: -x[1])[:20]:
        print(f"  {t * ms:10.1f}  {name[:100]}")


if __name__ == "__main__":
    main()
