#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Port the fork's newest port branch onto upstream vLLM main (see ../SKILL.md).
#
#   port.sh start [upstream-ref]       create the branch and start the merge
#   port.sh sides <file> [old-path]    both sides' commits and diffs of a file
#   port.sh report                     rewrite the report
#   port.sh status                     show the port in progress
#   port.sh audit                      check that no fork change was lost
#   port.sh finish [--no-push] [git commit options]
#   port.sh push                       push the committed port
#   port.sh abort                      drop an unpushed port
#
# PORT_FROM names the previous port branch, PORT_BRANCH the new one and
# PORT_PREFIX the branch prefix (default port/dsv41-sm120-p0-onto-).
set -euo pipefail
export LC_ALL=C

PREFIX=${PORT_PREFIX:-port/dsv41-sm120-p0-onto-}
UPSTREAM_URL=${UPSTREAM_URL:-https://github.com/vllm-project/vllm.git}
FOCUS=${PORT_FOCUS:-'sm12|blackwell|deepgemm|flashinfer|deepseek|dsv4|engram|hy4|hy_v4|pipeline|\[pp\]|moe|mhc|spec ?decode|kv ?cache|cuda ?graph|nccl|all-?reduce|all2all'}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$(git rev-parse --show-toplevel)"
STATE=$(git rev-parse --git-path port-state)
CONFLICTS=$(git rev-parse --git-path port-conflicts)
REPORT=$(git rev-parse --git-path port-report.md)
RESOLUTIONS=$(git rev-parse --git-path PORT_RESOLUTIONS)
MARKERS='^(<<<<<<<|\|\|\|\|\|\|\||>>>>>>>) '
prev="" prev_sha="" up="" base="" new="" ref=""

die() {
    echo "port.sh: $*" >&2
    exit 1
}

usage() {
    sed -n 's/^#   //p' "$0"
    exit 1
}

load() {
    [ -f "$STATE" ] || die "no port in progress; run: port.sh start"
    # shellcheck source=/dev/null
    . "$STATE"
}

save() {
    printf 'prev=%q\nprev_sha=%q\nup=%q\nbase=%q\nnew=%q\nref=%q\n' \
        "$prev" "$prev_sha" "$up" "$base" "$new" "$ref" >"$STATE"
}

# Conflicted files that still hold conflict markers.
markers() {
    [ -f "$CONFLICTS" ] || return 0
    local f
    while read -r f; do
        if [ -f "$f" ] && grep -qE "$MARKERS" -- "$f"; then echo "$f"; fi
    done <"$CONFLICTS"
}

hunks() { grep -cE '^<<<<<<< ' -- "$1" 2>/dev/null || true; }

github_url() {
    git remote get-url origin | sed -E 's#^git@github\.com:#https://github.com/#;
        s#^https://[^/]+/github/#https://github.com/#; s#\.git$##'
}

cmd_start() {
    ref=${1:-main}
    [ ! -f "$STATE" ] || die "a port is in progress; finish or abort it first"
    if ! git diff --quiet || ! git diff --cached --quiet; then
        die "commit or stash local changes first"
    fi
    prev=${PORT_FROM:-}
    if [ -z "$prev" ]; then
        prev=$(git branch --show-current)
        if [[ $prev != "$PREFIX"*-main ]]; then
            prev=$(git ls-remote --heads origin "refs/heads/$PREFIX*" |
                sed -n 's#.*refs/heads/##p' | { grep -E -- '-[0-9]{8}-main$' || true; } |
                sort | tail -n 1)
        fi
        [ -n "$prev" ] || die "no ${PREFIX}<date>-main branch found; set PORT_FROM"
    fi
    local prev_ref=refs/remotes/origin/$prev out n f _
    git fetch -q origin "+refs/heads/$prev:$prev_ref"
    if git show-ref -q --verify "refs/heads/$prev"; then
        git merge-base --is-ancestor "$prev_ref" "refs/heads/$prev" ||
            die "local $prev lacks commits on origin; run: git pull --ff-only"
        prev_ref=refs/heads/$prev
    fi
    prev_sha=$(git rev-parse "$prev_ref")
    git remote get-url upstream >/dev/null 2>&1 || git remote add upstream "$UPSTREAM_URL"
    git fetch -q --no-tags upstream "$ref"
    up=$(git rev-parse FETCH_HEAD)
    for _ in 1 2 3 4 5 6 7 8; do
        base=$(git merge-base "$prev_sha" "$up") && break
        [ "$(git rev-parse --is-shallow-repository)" = true ] ||
            die "$prev and upstream $ref share no history"
        git fetch -q --deepen=1000 upstream "$ref"
        git fetch -q --deepen=1000 origin "$prev"
    done
    [ -n "$base" ] || die "no merge base after deepening; fetch more history"
    n=$(git rev-list --count "$prev_sha..$up")
    [ "$n" -gt 0 ] || die "$prev already contains upstream $ref"
    new=${PORT_BRANCH:-$PREFIX$(git log -1 --format=%cd --date=format:%Y%m%d "$up")-main}
    if git show-ref -q --verify "refs/heads/$new" ||
        git ls-remote --exit-code --heads origin "refs/heads/$new" >/dev/null; then
        die "branch $new exists; set PORT_BRANCH to choose another name"
    fi
    rm -f "$RESOLUTIONS" "$REPORT" "$CONFLICTS"
    git switch -q --no-track -c "$new" "$up"
    save
    out=$(git merge --no-ff --no-commit "$prev_ref" 2>&1) || true
    if ! git rev-parse -q --verify MERGE_HEAD >/dev/null; then
        echo "$out" >&2
        die "the merge did not start; run: port.sh abort"
    fi
    git diff --name-only --diff-filter=U | sort -u >"$CONFLICTS"
    while read -r f; do
        case $(git status --porcelain=v1 -- "$f" | cut -c1-2) in
        UU | AA) git checkout -q --conflict=diff3 -- "$f" ;;
        esac
    done <"$CONFLICTS"
    cmd_report
}

cmd_report() {
    load
    local both removed f
    both=$(comm -12 <(git diff --name-only "$base" "$up" | sort) \
        <(git diff --name-only "$base" "$prev_sha" | sort) | { grep -vxF -f "$CONFLICTS" || true; })
    removed=$(git diff --name-only --diff-filter=D "$base" "$up" -- '*.py' |
        sed 's#/__init__\.py$##; s#\.py$##; s#/#.#g')
    {
        echo "# Port $prev onto upstream $ref as $new"
        echo
        echo "- upstream: $(git log -1 --format='%h %cd %s' --date=short "$up")"
        echo "- previous port: $(git log -1 --format='%h %cd %s' --date=short "$prev_sha")"
        echo "- merge base: $(git log -1 --format='%h %cd' --date=short "$base")," \
            "$(git rev-list --count "$base..$up") new upstream commits"
        echo
        echo "## Conflicts"
        echo
        while read -r f; do
            echo "- \`$f\` [$(git status --porcelain=v1 -- "$f" | cut -c1-2)] $(hunks "$f") hunks"
            git log --format='  - upstream %h %s' "$base..$up" -- "$f"
            git log --format='  - fork %h %s' "$base..$prev_sha" -- "$f"
        done <"$CONFLICTS"
        echo
        echo "## Changed on both sides, merged without conflict"
        echo
        echo "Git merged these as text: check renamed parameters, removed helpers and new fields."
        echo
        printf '%s\n' "$both" | sed '/^$/d; s#^#- #'
        echo
        echo "## Removed upstream modules still referenced"
        echo
        if [ -n "$removed" ]; then
            git grep -n -F -f <(printf '%s\n' "$removed") -- '*.py' || echo "none"
        else
            echo "none"
        fi
        echo
        echo "## Upstream commits to check"
        echo
        git log --format='- %h %s' "$base..$up" | { grep -iE "$FOCUS" || echo "none"; }
        echo
        echo "## Requirement pins changed upstream"
        echo
        git diff "$base" "$up" -- requirements/ | { grep -E '^[-+][A-Za-z0-9]' || echo "none"; }
    } >"$REPORT"
    echo "port $prev -> $new: $(wc -l <"$CONFLICTS") conflicted files," \
        "$(printf '%s\n' "$both" | grep -c . || true) more changed on both sides"
    grep '^- `' "$REPORT" || true
    echo "report: $REPORT"
}

cmd_sides() {
    load
    [ $# -ge 1 ] || die "usage: port.sh sides <file> [old-path]"
    echo "### upstream commits"
    git log --format='%h %ad %s' --date=short "$base..$up" -- "$@"
    echo "### fork commits"
    git log --format='%h %ad %an: %s' --date=short "$base..$prev_sha" -- "$@"
    echo "### upstream diff"
    git diff -M "$base" "$up" -- "$@"
    echo "### fork diff"
    git diff -M "$base" "$prev_sha" -- "$@"
}

cmd_status() {
    load
    echo "port $prev ($(git rev-parse --short "$prev_sha")) onto $ref ($(git rev-parse --short "$up")) as $new"
    echo "unmerged paths: $(git diff --name-only --diff-filter=U | wc -l); files with markers: $(markers | wc -l)"
    if git rev-parse -q --verify MERGE_HEAD >/dev/null; then
        echo "merge in progress"
    else
        echo "merge committed: $(git log -1 --format='%h %s')"
    fi
    if [ -s "$RESOLUTIONS" ]; then
        echo "key resolutions: $RESOLUTIONS"
    else
        echo "key resolutions: not written yet ($RESOLUTIONS)"
    fi
    echo "report: $REPORT"
}

cmd_audit() {
    load
    local left idx tree f status=0
    local -a py=()
    left=$(markers)
    [ -z "$left" ] || die "conflict markers remain in: ${left//$'\n'/ }"
    # Audit the working tree through a scratch index, leaving the real one as is.
    idx=$(mktemp)
    cp "$(git rev-parse --git-path index)" "$idx"
    GIT_INDEX_FILE=$idx git add -u
    tree=$(GIT_INDEX_FILE=$idx git write-tree)
    rm -f "$idx"
    while read -r f; do
        if [[ $f == *.py && -f $f ]]; then py+=("$f"); fi
    done <"$CONFLICTS"
    if ((${#py[@]})); then
        if command -v ruff >/dev/null; then
            if ! { ruff check -q "${py[@]}" && ruff format -q --check "${py[@]}"; }; then
                status=1
            fi
        else
            echo "ruff not found: lint the resolved Python files yourself"
        fi
    fi
    python3 "$HERE/audit_port.py" --base "$base" --prev "$prev_sha" --upstream "$up" \
        --merged "$tree" || status=1
    return "$status"
}

cmd_finish() {
    load
    local push=1 left msg
    if [ "${1:-}" = --no-push ]; then
        push=0
        shift
    fi
    git rev-parse -q --verify MERGE_HEAD >/dev/null || die "no merge in progress"
    left=$(markers)
    [ -z "$left" ] || die "conflict markers remain in: ${left//$'\n'/ }"
    [ -s "$RESOLUTIONS" ] || die "write the key resolutions to $RESOLUTIONS first"
    git add -u
    [ -z "$(git diff --name-only --diff-filter=U)" ] ||
        die "unmerged paths remain: git add or git rm them"
    msg=$(mktemp)
    {
        printf 'Merge %s onto upstream main (%s, %s)\n\n' "$prev" \
            "$(git rev-parse --short=10 "$up")" \
            "$(git log -1 --format=%cd --date=format:%Y-%m-%d "$up")"
        printf 'Ports the fork onto %s new upstream commits (merge base %s).\n\n' \
            "$(git rev-list --count "$base..$up")" "$(git rev-parse --short=10 "$base")"
        echo "Key resolutions:"
        cat "$RESOLUTIONS"
    } >"$msg"
    git commit -q -s -F "$msg" "$@"
    rm -f "$msg"
    git log -1 --format='committed %h %s'
    if ((push)); then cmd_push; fi
}

cmd_push() {
    load
    local out remote
    [ "$(git branch --show-current)" = "$new" ] || die "check out $new first"
    if git rev-parse -q --verify MERGE_HEAD >/dev/null; then
        die "commit the merge first: port.sh finish"
    fi
    if ! out=$(git push -u origin "$new" 2>&1); then
        echo "$out" >&2
        if grep -q GH013 <<<"$out"; then
            echo "port.sh: push protection blocked the push. If the flagged line is a" \
                "false positive, ask the user to allow it with the URL above, then" \
                "run: port.sh push" >&2
            exit 2
        fi
        die "push failed"
    fi
    remote=$(git ls-remote --heads origin "refs/heads/$new" | cut -f1)
    [ "$remote" = "$(git rev-parse HEAD)" ] || die "origin has $new at ${remote:-nothing}, not HEAD"
    echo "pushed $new at $(git rev-parse --short HEAD): $(github_url)/tree/$new"
    rm -f "$STATE" "$CONFLICTS"
}

cmd_abort() {
    load
    if git ls-remote --exit-code --heads origin "refs/heads/$new" >/dev/null; then
        die "$new is already on origin; not dropping it"
    fi
    git merge --abort 2>/dev/null || true
    git switch -q "$prev" 2>/dev/null || git switch -q --detach "$prev_sha"
    git branch -q -D "$new"
    rm -f "$STATE" "$CONFLICTS" "$RESOLUTIONS"
    echo "dropped $new"
}

cmd=${1:-}
[ $# -eq 0 ] || shift
case $cmd in
start | sides | report | status | audit | finish | push | abort) "cmd_$cmd" "$@" ;;
*) usage ;;
esac
