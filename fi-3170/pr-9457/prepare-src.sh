#!/usr/bin/env bash
# Check out the FlashInfer commits for flashinfer#9457 with submodules, one tree each, under <dir>.
# usage (on spark-5): ./prepare-src.sh <dir> <commit>...
set -euo pipefail
DIR=${1:?usage: prepare-src.sh <dir> <commit>...}; shift
mkdir -p "$DIR"; cd "$DIR"
[ -d base/.git ] || git clone -q https://github.com/flashinfer-ai/flashinfer.git base
git -C base fetch -q origin main 'refs/pull/9457/head:refs/remotes/origin/pr-9457'
for c in "$@"; do
  full=$(git -C base rev-parse "$c")
  t="$DIR/c-${full:0:10}"
  [ -d "$t" ] || git -C base worktree add -q --detach "$t" "$full"
  git -C "$t" submodule update -q --init --recursive --depth 1
  echo "$t $(git -C "$t" log --oneline -1)"
done
