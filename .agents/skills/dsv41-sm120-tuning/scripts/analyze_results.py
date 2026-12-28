# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Turn a DSv4.1 SM120 benchmark log into recommended parameter settings."""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path

import regex as re

CASE_RE = re.compile(r"^===== .*CASE: (\w+) =====$", re.MULTILINE)


def _case_text(log: str, name: str) -> str:
    marker = f"CASE: {name} ====="
    start = log.find(marker)
    if start < 0:
        return ""
    start = log.find("\n", start) + 1
    next_case = CASE_RE.search(log, start)
    end = next_case.start() if next_case else len(log)
    return log[start:end]


def _tables(text: str) -> list[tuple[list[str], list[list[str]]]]:
    lines = [line for line in text.splitlines() if line.strip().startswith("|")]
    if not lines:
        return []
    headers, rows = _table_from_lines(lines)
    return [(headers, rows)] if headers else []


def _table_from_lines(lines: list[str]) -> tuple[list[str], list[list[str]]]:
    rows = [
        [cell.strip() for cell in line.strip().strip("|").split("|")] for line in lines
    ]
    if len(rows) < 2:
        return [], []
    sep = rows[1]
    if not all(cell and set(cell) <= set("-: ") for cell in sep):
        return [], []
    return rows[0], rows[2:]


def _find_table(
    tables: list[tuple[list[str], list[list[str]]]], *columns: str
) -> tuple[list[str], list[list[str]]]:
    for headers, rows in tables:
        if all(any(col in h for h in headers) for col in columns):
            return headers, rows
    return [], []


def _col(headers: list[str], needle: str) -> int | None:
    for i, header in enumerate(headers):
        if needle in header:
            return i
    return None


def _num(text: str) -> float | None:
    text = text.strip().replace(",", "")
    if text.endswith("x"):
        text = text[:-1]
    try:
        value = float(text)
    except ValueError:
        return None
    return value if value == value else None


def _median(values: list[float]) -> float:
    return statistics.median(values) if values else float("nan")


def _fmt(value: float, digits: int = 2) -> str:
    return "n/a" if value != value else f"{value:.{digits}f}"


def _parse_preflight(log: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for line in log.splitlines():
        for key in (
            "sm120_mega_mhc_supported",
            "sm12x_cutedsl supported",
            "cutile supported",
            "moe_ep kernel",
            "sm120 cake available",
        ):
            if line.startswith(f"{key}:"):
                result[key] = line.split(":", 1)[1].strip()
    return result


def _mhc_recommendation(
    log: str, pipeline: str
) -> tuple[bool, int, list[str], list[str]]:
    """`(enable, min_tokens, notes, evidence)` for SM120 mega mHC."""
    text = _case_text(log, "mhc")
    headers, rows = _find_table(_tables(text), "mega/TileLang")
    if not headers:
        return False, 0, ["mHC benchmark table not found."], []
    t_col = _col(headers, "T")
    ratio_col = _col(headers, "mega/TileLang")
    diff_col = _col(headers, "maxdiff mega")
    ratios: list[float] = []
    by_tokens: list[tuple[float, float]] = []
    diffs: list[float] = []
    evidence: list[str] = []
    for row in rows:
        if ratio_col is None or len(row) <= ratio_col:
            continue
        ratio = _num(row[ratio_col])
        diff = _num(row[diff_col]) if diff_col is not None else None
        tokens = _num(row[t_col]) if t_col is not None and len(row) > t_col else None
        if ratio is not None:
            ratios.append(ratio)
            if tokens is not None:
                by_tokens.append((tokens, ratio))
        if diff is not None:
            diffs.append(diff)
        if t_col is not None and len(row) > t_col:
            evidence.append(
                f"T={row[t_col]}: mega/TileLang={row[ratio_col]}, "
                f"maxdiff={row[diff_col] if diff_col is not None else 'n/a'}"
            )
    median = _median(ratios)
    max_diff = max(diffs) if diffs else float("nan")
    # Smallest tested T from which mega mHC wins at every larger tested T.
    min_tokens = 0
    for tokens, ratio in sorted(by_tokens, reverse=True):
        if ratio < 1.0:
            break
        min_tokens = int(tokens)
    measured = median >= 1.1 and max_diff <= 0.05 and min_tokens > 0
    enable = measured and pipeline in ("none", "copy-engine")
    notes: list[str] = []
    if pipeline == "nccl":
        notes.append(
            "Keep mega mHC off: its cooperative grid needs every SM, so it waits "
            "for NCCL kernels the PP broadcasts and sends leave resident on side "
            "streams. PP over NCCL deadlocked with DP + EP + DSpark (see "
            "examples/deployment/deepseek_v41_pp2_dp4_ep4_sm120/coop_mhc_sim)."
        )
    elif pipeline == "unknown":
        notes.append(
            "Not enabling mega mHC: pass --pipeline. It is only safe without PP "
            "or with copy-engine PP broadcasts."
        )
    elif enable:
        notes.append(
            f"Enable mega mHC from {min_tokens} tokens; keep B12X_MHC=1 for "
            "capture_aux and stage-entry delayed-pre calls."
        )
        if pipeline == "copy-engine":
            notes.append(
                "Only while the copy engines carry the PP broadcasts ('broadcasts: "
                "sampled, drafts') and adaptive verification is off: its "
                "confidences relay stays on NCCL."
            )
        notes.append(
            "With --enable-eplb, validate under load: EPLB's NCCL transfers also "
            "hold SMs on a side stream."
        )
    else:
        notes.append("Keep mega mHC off; speedup or numerical tolerance is weak.")
    notes.append(
        f"median mega/TileLang={_fmt(median)}x, max maxdiff={_fmt(max_diff, 4)}, "
        f"wins at every tested T >= {min_tokens or 'n/a'}"
    )
    return enable, min_tokens, notes, evidence


def _moe_local_recommendation(
    log: str, deployment: str
) -> tuple[bool, list[str], list[str]]:
    text = _case_text(log, "moe_local")
    headers, rows = _find_table(_tables(text), "sm12x_cutedsl ms")
    if not headers:
        return False, ["moe_local sm12x_cutedsl table not found."], []
    t_col = _col(headers, "T")
    cutlass_col = _col(headers, "cutlass ms")
    sm12x_col = _col(headers, "sm12x_cutedsl ms")
    rel_col = _col(headers, "relmax sm12x_cutedsl")
    speedups: list[float] = []
    small_rel: list[float] = []
    evidence: list[str] = []
    for row in rows:
        if cutlass_col is None or sm12x_col is None:
            continue
        cutlass = _num(row[cutlass_col])
        sm12x = _num(row[sm12x_col])
        rel = _num(row[rel_col]) if rel_col is not None else None
        t = _num(row[t_col]) if t_col is not None else None
        if cutlass and sm12x:
            speedups.append(cutlass / sm12x)
        if rel is not None and t is not None and t <= 128:
            small_rel.append(rel)
        if t_col is not None:
            rel_text = row[rel_col] if rel_col is not None else "n/a"
            evidence.append(
                f"T={row[t_col]}: CUTLASS={row[cutlass_col]} ms, "
                f"SM12x={row[sm12x_col]} ms, relmax={rel_text}"
            )
    median = _median(speedups)
    max_small_rel = max(small_rel) if small_rel else float("nan")
    applicable = deployment != "ep"
    enable = applicable and median >= 1.05 and max_small_rel <= 0.05
    notes: list[str] = []
    if deployment == "ep":
        notes.append(
            "SM12x unified MoE rejects EP shards; do not enable for the current "
            "EP deployment."
        )
    elif enable:
        notes.append(
            "Enable SM12x unified MoE for non-EP deployments: "
            "VLLM_FLASHINFER_DSV41_SM120_UNIFIED_MOE=sm12x_cutedsl."
        )
    else:
        notes.append("Keep unified MoE off; speedup or numerical checks are weak.")
    notes.append(
        f"median CUTLASS/SM12x={_fmt(median)}x, "
        f"max relmax(T<=128)={_fmt(max_small_rel, 4)}"
    )
    if any(
        (r := _num(row[rel_col])) is not None and r > 0.2
        for row in rows
        if rel_col is not None
    ):
        notes.append(
            "Large-T relmax spike may be the CUTLASS baseline issue; verify "
            "with a reference before blaming the candidate."
        )
    return enable, notes, evidence


def _pcie_recommendation(log: str) -> tuple[bool, list[str], list[str]]:
    text = _case_text(log, "pcie_sp")
    headers, rows = _find_table(_tables(text), "NCCL AG ms", "FI AG ms")
    if not headers:
        return False, ["pcie_sp table not found."], []
    row_col = _col(headers, "rows/rank")
    nccl_ag = _col(headers, "NCCL AG ms")
    fi_ag = _col(headers, "FI AG ms")
    nccl_rs = _col(headers, "NCCL RS ms")
    fi_rs = _col(headers, "FI RS ms")
    ag_speedups: list[float] = []
    rs_speedups: list[float] = []
    evidence: list[str] = []
    for row in rows:
        if None in (row_col, nccl_ag, fi_ag, nccl_rs, fi_rs):
            continue
        ag_n, ag_f = _num(row[nccl_ag]), _num(row[fi_ag])
        rs_n, rs_f = _num(row[nccl_rs]), _num(row[fi_rs])
        if ag_n and ag_f and rs_n and rs_f:
            ag_speedups.append(ag_n / ag_f)
            rs_speedups.append(rs_n / rs_f)
        evidence.append(
            f"rows={row[row_col]}: FI AG={row[fi_ag]} vs NCCL {row[nccl_ag]} ms, "
            f"FI RS={row[fi_rs]} vs NCCL {row[nccl_rs]} ms"
        )
    med_ag = _median(ag_speedups)
    med_rs = _median(rs_speedups)
    enable = med_ag >= 1.05 and med_rs >= 1.05
    notes = [
        "Enable PCIe IPC SP only if both AG and RS beat NCCL."
        if enable
        else "Keep VLLM_FLASHINFER_DSV41_SM120_PCIE_IPC_SP off; NCCL wins overall.",
        f"median NCCL/FI AG={_fmt(med_ag)}x, RS={_fmt(med_rs)}x",
    ]
    return enable, notes, evidence


def _moe_ep_cutedsl_recommendation(
    log: str,
) -> tuple[bool, list[str], list[str]]:
    text = _case_text(log, "moe_ep_cutedsl")
    headers, rows = _find_table(_tables(text), "cutedsl ms")
    if not headers:
        return False, ["moe_ep_cutedsl table not found."], []
    t_col = _col(headers, "T/rank")
    base_col = _col(headers, "CUTLASS+AR ms")
    cut_col = _col(headers, "cutedsl ms")
    rel_col = _col(headers, "relmax")
    speedups: list[float] = []
    evidence: list[str] = []
    for row in rows:
        if None in (t_col, base_col, cut_col):
            continue
        base = _num(row[base_col])
        cut = _num(row[cut_col])
        if base and cut:
            speedups.append(base / cut)
        evidence.append(
            f"T={row[t_col]}: cutedsl={row[cut_col]} ms, "
            f"CUTLASS+AR={row[base_col]} ms, "
            f"relmax={row[rel_col] if rel_col is not None else 'n/a'}"
        )
    median = _median(speedups)
    enable = median >= 1.05
    notes = [
        "Enable SM120 MoE-EP cutedsl (VLLM_FLASHINFER_MOE_EP_SM120=1, "
        "--moe-backend flashinfer_moe_ep_cutedsl) only after this win."
        if enable
        else "Keep flashinfer_cutlass; SM120 MoE-EP cutedsl is slower here.",
        f"median (CUTLASS+AR)/cutedsl={_fmt(median)}x",
    ]
    if any(
        (r := _num(row[rel_col])) is not None and r > 0.2
        for row in rows
        if rel_col is not None
    ):
        notes.append(
            "Large-T relmax spike is consistent with the CUTLASS baseline "
            "issue; check candidate consistency before rejecting it."
        )
    return enable, notes, evidence


def _moe_ep_cake_recommendation(log: str) -> tuple[bool, list[str], list[str]]:
    text = _case_text(log, "moe_ep")
    headers, rows = _find_table(_tables(text), "cake ms")
    if not headers:
        return False, ["moe_ep cake/nosync table not found (skipped or failed)."], []
    t_col = _col(headers, "T/rank")
    base_col = _col(headers, "CUTLASS+AR ms")
    cake_col = _col(headers, "cake ms")
    nosync_col = _col(headers, "nosync ms")
    cake_speedups: list[float] = []
    nosync_speedups: list[float] = []
    evidence: list[str] = []
    for row in rows:
        if None in (t_col, base_col, cake_col, nosync_col):
            continue
        base = _num(row[base_col])
        cake = _num(row[cake_col])
        nosync = _num(row[nosync_col])
        if base and cake:
            cake_speedups.append(base / cake)
        if base and nosync:
            nosync_speedups.append(base / nosync)
        evidence.append(
            f"T={row[t_col]}: cake={row[cake_col]} ms, "
            f"nosync={row[nosync_col]} ms, CUTLASS+AR={row[base_col]} ms"
        )
    med_cake = _median(cake_speedups)
    med_nosync = _median(nosync_speedups)
    enable = max(med_cake, med_nosync) >= 1.05
    notes = [
        (
            "Evaluate SM120 MoE-EP cake/nosync only if it beats CUTLASS+AR."
            if enable
            else "Keep cake/nosync off; it is slower than CUTLASS+AR here."
        ),
        (f"median (CUTLASS+AR)/cake={_fmt(med_cake)}x, /nosync={_fmt(med_nosync)}x"),
        ("Requires NCCL 2.30.7 headers and libnccl.so.2; SM120 MoE-EP rejects EPLB."),
    ]
    return enable, notes, evidence


def analyze(log: str, deployment: str, pipeline: str = "unknown") -> str:
    preflight = _parse_preflight(log)
    sections: list[str] = []
    env_lines: list[str] = []

    enable_mhc, min_tokens, notes, evidence = _mhc_recommendation(log, pipeline)
    sections.append("## mHC\n\n" + "\n".join(f"- {n}" for n in notes))
    if evidence:
        sections.append("```text\n" + "\n".join(evidence) + "\n```")
    if enable_mhc:
        env_lines += [
            "export VLLM_FLASHINFER_DSV41_SM120_MEGA_MHC=1",
            f"export VLLM_FLASHINFER_DSV41_SM120_MEGA_MHC_MIN_TOKENS={min_tokens}",
            "export VLLM_FLASHINFER_DSV41_SM120_MEGA_MHC_MAX_TOKENS=8192",
        ]
    else:
        env_lines.append("export VLLM_FLASHINFER_DSV41_SM120_MEGA_MHC=0")

    enable_local, notes, evidence = _moe_local_recommendation(log, deployment)
    sections.append("## Local MoE\n\n" + "\n".join(f"- {n}" for n in notes))
    if evidence:
        sections.append("```text\n" + "\n".join(evidence) + "\n```")
    if enable_local:
        env_lines.append("export VLLM_FLASHINFER_DSV41_SM120_UNIFIED_MOE=sm12x_cutedsl")

    enable_pcie, notes, evidence = _pcie_recommendation(log)
    sections.append("## PCIe AG/RS\n\n" + "\n".join(f"- {n}" for n in notes))
    if evidence:
        sections.append("```text\n" + "\n".join(evidence) + "\n```")
    if enable_pcie:
        env_lines.append("export VLLM_FLASHINFER_DSV41_SM120_PCIE_IPC_SP=1")
    else:
        env_lines.append("export VLLM_FLASHINFER_DSV41_SM120_PCIE_IPC_SP=0")

    enable_cutedsl, notes, evidence = _moe_ep_cutedsl_recommendation(log)
    sections.append("## MoE-EP cutedsl\n\n" + "\n".join(f"- {n}" for n in notes))
    if evidence:
        sections.append("```text\n" + "\n".join(evidence) + "\n```")
    if enable_cutedsl:
        env_lines += [
            "export VLLM_FLASHINFER_MOE_EP_SM120=1",
            "# --moe-backend flashinfer_moe_ep_cutedsl",
        ]
    else:
        env_lines += [
            "export VLLM_FLASHINFER_MOE_EP_SM120=0",
            "# --moe-backend flashinfer_cutlass",
        ]

    enable_cake, notes, evidence = _moe_ep_cake_recommendation(log)
    sections.append("## MoE-EP cake/nosync\n\n" + "\n".join(f"- {n}" for n in notes))
    if evidence:
        sections.append("```text\n" + "\n".join(evidence) + "\n```")
    if enable_cake:
        env_lines += [
            "export VLLM_FLASHINFER_DSV41_SM120_MOE_EP_KERNEL=cake",
            "export VLLM_FLASHINFER_MOE_EP_SM120=1",
        ]

    caveats = []
    if preflight.get("cutile supported") != "True":
        caveats.append("cuTile is unavailable (needs tileiras >= 13.3); keep it off.")
    if preflight.get("sm120 cake available") != "True":
        caveats.append(
            "SM120 cake/nosync is unavailable without NCCL 2.30.7; the "
            "benchmark runner skips it unless NCCL_HOME points to 2.30.7."
        )
    if preflight.get("sm12x_cutedsl supported") != "True":
        caveats.append("SM12x CuTe-DSL local MoE is unavailable on this host.")

    lines = [
        "# DSv4.1 SM120 tuning report",
        "",
        "## Preflight",
        "",
        "```text",
        *[f"{k}: {v}" for k, v in preflight.items()],
        "```",
        "",
        "## Recommended environment",
        "",
        "```bash",
        *env_lines,
        "```",
        "",
        *sections,
        "",
        "## Caveats",
        "",
        *[f"- {c}" for c in caveats],
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "log",
        nargs="?",
        default="benchmarks/kernels/results/latest.log",
        help="Benchmark log path.",
    )
    parser.add_argument(
        "--deployment",
        choices=("ep", "non-ep", "unknown"),
        default="unknown",
        help="Current MoE deployment topology.",
    )
    parser.add_argument(
        "--pipeline",
        choices=("none", "copy-engine", "nccl", "unknown"),
        default="unknown",
        help="PP transport of the deployment: none (PP=1), or the one the "
        "server log's 'PP transport:' line names (copy-engine only when it "
        "carries the broadcasts).",
    )
    parser.add_argument("--output", help="Write the report to this file.")
    args = parser.parse_args()
    log = Path(args.log).read_text()
    report = analyze(log, args.deployment, args.pipeline)
    if args.output:
        Path(args.output).write_text(report)
    print(report)


if __name__ == "__main__":
    main()
