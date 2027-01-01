---
name: port-onto-upstream
description: "Port the fork's DSv4.1 SM120 port branch (port/dsv41-sm120-p0-onto-<YYYYMMDD>-main) onto the latest vllm-project/vllm main: create the new dated branch from upstream main, merge the previous port branch into it, resolve conflicts without losing fork optimizations, audit, validate, commit and push. Use when asked to sync or port the fork onto a new upstream main, e.g. 拉取最新 main、新建分支、把之前的分支 port 过去、同步上游."
---

# Port the fork onto upstream main

A port carries every change of the previous port branch onto a newer upstream
`main`. The result must keep every fork optimization working and pick up every
upstream fix. Run the scripts from the repository root; `scripts/port.sh`
without arguments lists its commands.

## Conventions

- **Branch:** `port/dsv41-sm120-p0-onto-<YYYYMMDD>-main`; the date is the
  committer date of the upstream commit ported onto
  (`git log -1 --format=%cd --date=format:%Y%m%d <sha>`).
- **History:** the branch starts at upstream `main` and merges the previous
  port branch with `--no-ff`: first parent upstream, second parent the previous
  port. Never rebase, cherry-pick or squash the fork, and never force-push.
- **Message:** `port.sh finish` writes the title and first line; you write the
  key resolutions, one bullet per area, saying what came from each side:

  ```text
  Merge <previous branch> onto upstream main (<upstream sha>, <YYYY-MM-DD>)

  Ports the fork onto <N> new upstream commits (merge base <sha>).

  Key resolutions:
  - DSv4.1: ...
  ```

  Earlier ports: `git log --merges --first-parent --format=%B -3 <port branch>`.
- **Publishing:** push only the new branch, signed off (`-s`) plus any trailers
  your commit conventions add. Earlier ports have no PR; open one only if asked.

## Workflow

1. **Start from the newest port branch.** Check it out, make sure the tree is
   clean and `git pull --ff-only` (the user pushes to it too). Check free disk
   (`df -h`): a checkout plus a Rust build takes tens of GB.
2. **`scripts/port.sh start [upstream-ref]`** fetches upstream `main` (adding
   an `upstream` remote if missing), creates the branch, starts the merge,
   re-renders the conflicts with their base section (diff3) and writes the
   report. It refuses when the branch exists (`PORT_BRANCH=<name>` picks
   another name) or nothing is new; `PORT_FROM=<branch>` names the previous
   port when it is not checked out.
3. **Resolve every conflict** by the rules below. `scripts/port.sh sides <file>
   [old path]` prints both sides' commits and diffs against the merge base;
   read the upstream commits (`git show <sha>`) before deciding. `git rm` files
   that should go and `git add` new ones.
4. **Review the files both sides changed that merged without conflict** (the
   report lists them). Git merged them as text: check the fork's code against
   upstream's renamed parameters, removed helpers, new signatures and new
   struct fields. Fix every reference to modules upstream deleted (report
   section "Removed upstream modules still referenced").
5. **Validate** (below).
6. **`scripts/port.sh audit`** until every line it lists is explained.
7. **Write the key resolutions** to the file `scripts/port.sh status` names,
   then run **`scripts/port.sh finish [git commit options]`**. It commits the
   merge, pushes and checks the remote ref. `--no-push` stops after the
   commit; `scripts/port.sh push` pushes later.
8. **Report to the user:** the branch URL, the commit, each conflict and how it
   was resolved, what was validated and what was not (GPU serving,
   performance), and upstream changes that affect their deployment (report
   section "Upstream commits to check").

`scripts/port.sh status` shows the port in progress; `scripts/port.sh abort`
drops an unpushed port and returns to the previous branch.

## Resolving conflicts

Neither side wins a file wholesale. Work out what each side meant, then write
the version that does both.

| Upstream | Resolution |
| --- | --- |
| Refactored, renamed or changed a signature | Take upstream's structure and re-apply the fork's logic; update fork call sites in other files too. |
| Deleted code (an arch, a backend, a helper) | Drop fork code that only served the deleted path and grep for leftovers; keep fork features that only sat next to it. |
| Generalized a path the fork special-cases | Check that the fork's case keeps its behavior and that upstream's new branch does not capture it; guard with the fork's predicate. |
| Added a helper the fork duplicates | Use it when it keeps the fork's edge cases; otherwise keep the fork's code. |
| Fixed a module the fork replaced | Keep the fork's implementation and port the fix into it. |
| Added lines where the fork added lines (empty base) | Keep both. |
| Tightened a lint or formatter | Apply it to the fork's code too. |
| Started using a new dependency API | Check the pins in `requirements/` and that the fork's kernel packages (FlashInfer, DeepGEMM) provide it. |

- Fork switches stay default-off, and existing launch commands must behave as
  before.
- Never drop a fork change just to end a conflict. When the resolution needs a
  design decision, stop and ask the user.
- Examples from earlier ports: [references/past-ports.md](references/past-ports.md).

## Validation

The sandbox usually has no GPU; report which of these ran.

- **Static:** no conflict markers; `ruff check` and `ruff format --check` on
  the resolved Python files (`port.sh audit` runs both); import every touched
  module with `VLLM_TARGET_DEVICE=cpu`.
- **Python tests:** run the test files the fork touched
  (`git diff --name-only <base> <previous port> -- 'tests/*test_*.py'`) on the
  merge and on the previous port (a `git worktree`). Only failures on the merge
  alone count; failures on both come from the environment.
- **Rust** (when `rust/` changed): use the toolchain in
  `rust/rust-toolchain.toml` and run `cargo fmt --all -- --check`,
  `cargo clippy --workspace --all-targets -- -D warnings` and
  `cargo test --workspace` (the grammar replay test needs `uv`). Update
  `expect!` snapshots with `UPDATE_EXPECT=1` only after reading the diff.

## Audit

`scripts/port.sh audit` compares the fork's changes (merge base to previous
port) with the working tree; `scripts/audit_port.py --merged <commit>` checks a
committed port. It lists:

- fork files missing from the merge, and fork-deleted files that came back;
- fork-added lines no longer present (whitespace-stripped lines counted as a
  multiset; comments skipped);
- fork-removed lines that came back;
- `VLLM_*` variables the fork added that are undefined or referenced fewer
  times.

Classify every listed line as rewritten with the same effect, removed with
upstream code, or lost, and restore the lost ones. The audit compares text,
not behavior, so it complements step 4 and the tests.

## Push protection

Upstream history can trip GitHub push protection (GH013); a 32-character class
name was once flagged as a Mistral API key. Check the flagged line. If it is a
false positive, give the user the unblock URL from the push output and wait;
do not bypass it yourself. Once the user allows it, run `scripts/port.sh push`.
