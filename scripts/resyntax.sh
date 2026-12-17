#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

pr_base() {
  git fetch -q origin || echo "resyntax: git fetch failed; using the local origin refs" >&2
  local branch
  branch=$(gh pr view --json baseRefName -q .baseRefName 2>/dev/null) || branch=master
  git merge-base HEAD "origin/${branch:-master}" 2>/dev/null || git merge-base HEAD origin/master
}

if [ $# -gt 0 ]; then
  base_ref=$1
else
  base_ref=$(pr_base)
  echo "resyntax: against $base_ref, the merge base with the PR's base branch"
fi

flags=(--make --jobs "${RESYNTAX_JOBS:-$(($(nproc) < 6 ? $(nproc) : 6))}")
if [ -z "${CI:-}" ] && [ "${RESYNTAX_NO_CACHE:-0}" != 1 ]; then
  flags+=(--cache "${XDG_CACHE_HOME:-$HOME/.cache}/resyntax")
fi

rc=0
out=$(resyntax analyze "${flags[@]}" --local-git-repository . "$base_ref" --analyzer-timeout 30000 2>&1) || rc=$?
echo "$out"
if [ "$rc" -ne 0 ]; then
  echo "resyntax exited $rc without completing the analysis" >&2
  exit 1
fi
if grep -qE "resyntax: .*\.rkt:[0-9]+:[0-9]+ \[" <<<"$out"; then
  echo "resyntax found refactoring suggestions; run: resyntax fix --local-git-repository . $base_ref" >&2
  exit 1
fi
echo "resyntax: no suggestions against $base_ref"
