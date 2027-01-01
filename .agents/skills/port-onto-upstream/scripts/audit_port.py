#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check that a port keeps every change of the previous port branch.

The fork's changes are the diff from the merge base to the previous port
branch. The merged tree must still have each of them:

- every file the fork added or changed exists, and the files it deleted stay
  deleted;
- every line the fork added is present (whitespace-stripped lines counted as a
  multiset; comments and punctuation-only lines skipped);
- no line the fork removed came back;
- every VLLM_* variable the fork added to vllm/envs.py is defined and
  referenced at least as often as before.

Exits 1 when anything is listed: each listed item needs an explanation.

    audit_port.py --merged <port commit>
    audit_port.py --base B --prev P --upstream U --merged <tree>
"""

import argparse
import re
import subprocess
import sys
from collections import Counter

SKIP = {
    "else:", "try:", "pass", "return", "break", "continue", "finally:",
    "return None", "None,", "*,", "Ok(())", "#[test]",
}  # fmt: skip
ENV_VAR = re.compile(r'"(VLLM_[A-Z0-9_]+)"\s*:')


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], capture_output=True, text=True, check=True
    ).stdout


def exists(ref: str, path: str) -> bool:
    check = ["git", "cat-file", "-e", f"{ref}:{path}"]
    return subprocess.run(check, capture_output=True).returncode == 0


def show(ref: str, path: str) -> str | None:
    """The text of `path` at `ref`; None when absent or binary."""
    result = subprocess.run(["git", "show", f"{ref}:{path}"], capture_output=True)
    if result.returncode:
        return None
    try:
        return result.stdout.decode()
    except UnicodeDecodeError:
        return None


def counted_lines(text: str | None) -> Counter[str]:
    lines = (line.strip() for line in (text or "").splitlines())
    return Counter(
        line
        for line in lines
        if line not in SKIP
        and re.search(r"\w{3}", line)
        and not line.startswith(("# ", "//", '"""'))
    )


def expected(line: str, b: Counter, f: Counter, u: Counter) -> int:
    """How often a three-way merge keeps `line`: the base count plus both
    sides' changes, with a change both sides made counted once."""
    fork, ours = f[line] - b[line], u[line] - b[line]
    both = min(fork, ours) if fork > 0 and ours > 0 else 0
    both = max(fork, ours) if fork < 0 and ours < 0 else both
    return max(0, b[line] + fork + ours - both)


def renames(base: str, upstream: str) -> dict[str, str]:
    moved = {}
    for line in git("diff", "-M", "--name-status", base, upstream).splitlines():
        fields = line.split("\t")
        if fields[0].startswith("R"):
            moved[fields[1]] = fields[2]
    return moved


def uses(ref: str, name: str) -> int:
    """References to `name` outside vllm/envs.py."""
    paths = ["vllm", "benchmarks", "examples", ":!vllm/envs.py"]
    result = subprocess.run(
        ["git", "grep", "-c", "-w", name, ref, "--", *paths],
        capture_output=True,
        text=True,
    )
    return sum(int(line.rsplit(":", 1)[1]) for line in result.stdout.splitlines())


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--merged", required=True, help="merged tree or port commit")
    parser.add_argument("--base", help="merge base (default: of the commit's parents)")
    parser.add_argument("--prev", help="previous port (default: second parent)")
    parser.add_argument("--upstream", help="upstream commit (default: first parent)")
    args = parser.parse_args()
    merged = args.merged
    upstream = args.upstream or git("rev-parse", f"{merged}^1").strip()
    prev = args.prev or git("rev-parse", f"{merged}^2").strip()
    base = args.base or git("merge-base", upstream, prev).strip()
    moved = renames(base, upstream)

    missing: list[str] = []
    revived_files: list[str] = []
    lost: dict[str, dict[str, int]] = {}
    revived: dict[str, dict[str, int]] = {}
    changes = git("diff", "-M", "--name-status", base, prev).splitlines()
    for change in changes:
        status, *paths = change.split("\t")
        old, path = paths[0], paths[-1]
        here = moved.get(path, path)
        if status == "D":
            if exists(merged, here):
                revived_files.append(here)
            continue
        if not exists(merged, here):
            missing.append(path)
            continue
        fork_text = show(prev, path)
        if fork_text is None:
            continue
        b = counted_lines(show(base, old))
        f = counted_lines(fork_text)
        u = counted_lines(show(upstream, moved.get(old, old)))
        m = counted_lines(show(merged, here))
        gone = {
            line: want - m[line]
            for line in f
            if f[line] > b[line] and m[line] < (want := expected(line, b, f, u))
        }
        back = {
            line: m[line] - want
            for line in b
            if b[line] > f[line] and m[line] > (want := expected(line, b, f, u))
        }
        if gone:
            lost[here] = gone
        if back:
            revived[here] = back

    print(f"fork changes {base[:10]}..{prev[:10]}: {len(changes)} files")
    print(f"merged {merged[:10]} onto upstream {upstream[:10]}")
    for title, paths in (
        ("fork files missing from the merge", missing),
        ("fork-deleted files back in the merge", revived_files),
    ):
        print(f"\n== {title}: {len(paths)}")
        for path in paths:
            print(f"  {path}")
    for title, table in (
        ("fork-added lines missing", lost),
        ("fork-removed lines back", revived),
    ):
        count = sum(len(lines) for lines in table.values())
        print(f"\n== {title}: {count} lines in {len(table)} files")
        for path, lines in sorted(table.items()):
            print(f"-- {path}")
            for line, n in lines.items():
                print(f"  [{n}] {line[:160]}")

    envs = [show(ref, "vllm/envs.py") or "" for ref in (base, prev, merged)]
    fork_vars = sorted(set(ENV_VAR.findall(envs[1])) - set(ENV_VAR.findall(envs[0])))
    defined = set(ENV_VAR.findall(envs[2]))
    env_issues = []
    for name in fork_vars:
        before, after = uses(prev, name), uses(merged, name)
        if name not in defined or after < before:
            env_issues.append(
                f"  {name}: defined={name in defined}, uses {before} -> {after}"
            )
    print(
        f"\n== fork env vars: {len(fork_vars)},"
        f" undefined or used less: {len(env_issues)}"
    )
    print("\n".join(env_issues))

    listed = missing or revived_files or lost or revived or env_issues
    print("every listed item needs an explanation" if listed else "nothing lost")
    return 1 if listed else 0


if __name__ == "__main__":
    sys.exit(main())
