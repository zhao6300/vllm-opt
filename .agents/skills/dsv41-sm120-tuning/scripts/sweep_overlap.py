# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sweep DSv4.1 overlap/streaming env switches with `vllm bench forward`."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

DEFAULTS = {
    "VLLM_DSV41_EARLY_PDL_TRIGGER": "0",
    "VLLM_DSV41_INDEXER_Q_OVERLAP": "0",
    "VLLM_DSV41_CHUNKED_AR_TOKENS": "0",
    "VLLM_DSV41_CHUNKED_AR_CHUNKS": "2",
    "VLLM_DSV41_CHUNKED_AR_MOE_SPLIT": "",
    "VLLM_DSV41_CHUNKED_AR_WO_B_SPLIT": "",
    "VLLM_DSV41_CHUNKED_AR_STREAM_PRIORITY": "0",
    "VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD": "256",
    "VLLM_SHARED_EXPERTS_STREAM_DECODE_TOKEN_THRESHOLD": "256",
}

CHUNKED = {
    "VLLM_DSV41_CHUNKED_AR_TOKENS": "2048",
    "VLLM_DSV41_CHUNKED_AR_CHUNKS": "2",
    "VLLM_DSV41_CHUNKED_AR_MOE_SPLIT": "0.7,0.3",
    "VLLM_DSV41_CHUNKED_AR_WO_B_SPLIT": "0.2,0.8",
    "VLLM_DSV41_CHUNKED_AR_STREAM_PRIORITY": "0",
}

CONFIGS: dict[str, dict[str, str]] = {
    "base": {},
    "pdl": {"VLLM_DSV41_EARLY_PDL_TRIGGER": "1"},
    "idxq": {"VLLM_DSV41_INDEXER_Q_OVERLAP": "1"},
    "shared128": {
        "VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD": "128",
        "VLLM_SHARED_EXPERTS_STREAM_DECODE_TOKEN_THRESHOLD": "128",
    },
    "shared512": {
        "VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD": "512",
        "VLLM_SHARED_EXPERTS_STREAM_DECODE_TOKEN_THRESHOLD": "512",
    },
    "chunked_256": {
        **CHUNKED,
        "VLLM_DSV41_CHUNKED_AR_TOKENS": "256",
    },
    "chunked_2048": dict(CHUNKED),
    "chunked_2048_even": {
        **CHUNKED,
        "VLLM_DSV41_CHUNKED_AR_MOE_SPLIT": "",
        "VLLM_DSV41_CHUNKED_AR_WO_B_SPLIT": "",
    },
    "chunked_2048_prio": {
        **CHUNKED,
        "VLLM_DSV41_CHUNKED_AR_STREAM_PRIORITY": "-1",
    },
    "all": {
        "VLLM_DSV41_EARLY_PDL_TRIGGER": "1",
        "VLLM_DSV41_INDEXER_Q_OVERLAP": "1",
        **CHUNKED,
    },
}

DEFAULT_CASES = (
    "decode=64*1@8192",
    "prefill=8192",
    "mix=4096,32*1@8192",
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


def _torchrun() -> str:
    found = shutil.which("torchrun")
    if found:
        return found
    candidate = Path(sys.executable).with_name("torchrun")
    if candidate.is_file():
        return str(candidate)
    return "torchrun"


def _service_running() -> bool:
    try:
        out = subprocess.run(
            ["pgrep", "-af", "vllm serve"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return False
    return bool(out.stdout.strip())


def _run_config(
    name: str,
    overrides: dict[str, str],
    args: argparse.Namespace,
    output_dir: Path,
    cases: list[str],
) -> tuple[bool, str]:
    out_json = output_dir / f"{name}.json"
    log_path = output_dir / f"{name}.log"
    env = os.environ.copy()
    env.update(DEFAULTS)
    env.update(overrides)
    cmd = [
        _torchrun(),
        f"--nproc-per-node={args.nproc_per_node}",
        "-m",
        "vllm.entrypoints.cli.main",
        "bench",
        "forward",
        "--model",
        args.model,
        "--pipeline-parallel-size",
        str(args.pp),
        "--tensor-parallel-size",
        str(args.tp),
        "--data-parallel-size",
        str(args.dp),
        "--routing",
        args.routing,
        "--iters",
        str(args.iters),
        "--samples",
        str(args.samples),
        "--output-json",
        str(out_json),
    ]
    if not args.no_ep:
        cmd.append("--enable-expert-parallel")
    for case in cases:
        cmd.extend(["--case", case])
    cmd.extend(args.bench_arg or [])
    if args.dry_run:
        print(f"[{name}] env={overrides}")
        print("  " + " ".join(cmd))
        return True, ""
    with log_path.open("w") as log:
        log.write(f"CMD: {' '.join(cmd)}\n")
        log.write(f"ENV: {overrides}\n")
        log.flush()
        started = time.monotonic()
        proc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        elapsed = time.monotonic() - started
    if proc.returncode != 0:
        return False, f"exit={proc.returncode} elapsed={elapsed:.1f}s log={log_path}"
    return True, f"elapsed={elapsed:.1f}s"


def _load_results(path: Path) -> dict[str, float]:
    if not path.is_file():
        return {}
    data = json.loads(path.read_text())
    return {row["case"]: float(row["median_us"]) for row in data}


def _write_summary(
    output_dir: Path,
    configs: list[str],
    cases: list[str],
    results: dict[str, dict[str, float]],
    status: dict[str, str],
) -> None:
    lines = [
        "# DSv4.1 overlap sweep",
        "",
        "| case | " + " | ".join(configs) + " |",
        "| --- | " + " | ".join("---:" for _ in configs) + " |",
    ]
    base = results.get("base", {})
    for case in cases:
        cells = []
        for name in configs:
            value = results.get(name, {}).get(case)
            if value is None:
                cells.append("n/a")
                continue
            base_value = base.get(case)
            if name != "base" and base_value:
                cells.append(f"{value:.1f} ({(value / base_value - 1) * 100:+.1f}%)")
            else:
                cells.append(f"{value:.1f}")
        lines.append(f"| {case} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Run status",
        "",
        *[f"- {name}: {status[name]}" for name in configs],
        "",
        "## Notes",
        "",
        "- Values are `median_us` from `vllm bench forward` (lower is better).",
        "- `INDEXER_Q_OVERLAP` only applies to FULL-graph decode-size captures.",
        "- `CHUNKED_AR_*` requires TP>1, no sequence parallelism, no fused mHC",
        "  all-reduce, no DBO, and tokens >= `VLLM_DSV41_CHUNKED_AR_TOKENS`.",
        (
            "- FULL-graph captures use "
            "`VLLM_SHARED_EXPERTS_STREAM_DECODE_TOKEN_THRESHOLD`;"
        ),
        "  this sweep sets it together with the prefill threshold.",
        "- `EARLY_PDL_TRIGGER` affects TileLang mHC and Q/KV norm-quant; with mega",
        "  mHC enabled only the attention side still changes.",
        "- Validate the winning configuration with a short accuracy check; overlap",
        "  changes kernel concurrency and launch order.",
        "",
    ]
    (output_dir / "summary.md").write_text("\n".join(lines))
    (output_dir / "summary.json").write_text(
        json.dumps({"results": results, "status": status}, indent=2)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", default=os.environ.get("MODEL"), help="Model path or name."
    )
    parser.add_argument("--pp", type=int, default=2)
    parser.add_argument("--tp", type=int, default=4)
    parser.add_argument("--dp", type=int, default=1)
    parser.add_argument(
        "--nproc-per-node",
        type=int,
        default=None,
        help="torchrun processes; defaults to pp * tp * dp.",
    )
    parser.add_argument("--no-ep", action="store_true")
    parser.add_argument("--routing", default="balanced")
    parser.add_argument("--case", action="append", dest="cases")
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument(
        "--bench-arg",
        action="append",
        default=[],
        help="Extra vllm bench forward arg; use --bench-arg=--flag form.",
    )
    parser.add_argument(
        "--configs",
        default=",".join(CONFIGS),
        help="Comma-separated subset of config names.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Default: benchmarks/kernels/results/overlap_sweep_<timestamp>",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if not args.model:
        parser.error("--model or MODEL is required")
    if args.nproc_per_node is None:
        args.nproc_per_node = args.pp * args.tp * args.dp
    if not args.force and _service_running():
        parser.error("a vllm serve process is running; stop it or pass --force")
    configs = [name.strip() for name in args.configs.split(",") if name.strip()]
    unknown = [name for name in configs if name not in CONFIGS]
    if unknown:
        parser.error(f"unknown config(s): {', '.join(unknown)}")
    cases = args.cases or list(DEFAULT_CASES)
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        output_dir = (
            _repo_root()
            / "benchmarks"
            / "kernels"
            / "results"
            / f"overlap_sweep_{stamp}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict[str, float]] = {}
    status: dict[str, str] = {}
    for name in configs:
        ok, detail = _run_config(name, CONFIGS[name], args, output_dir, cases)
        status[name] = "ok " + detail if ok else "FAILED " + detail
        if ok and not args.dry_run:
            results[name] = _load_results(output_dir / f"{name}.json")
        print(f"[{name}] {status[name]}", flush=True)
    if not args.dry_run:
        _write_summary(output_dir, configs, cases, results, status)
        print(f"Summary: {output_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
