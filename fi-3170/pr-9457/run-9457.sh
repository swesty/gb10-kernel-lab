#!/usr/bin/env bash
# flashinfer#9457 on GB10: untuned mm_fp4 auto on the base, the requested branch commit and the PR head.
# Three repeats, builds interleaved within each repeat so drift hits all three alike. Each run installs its
# source tree in a fresh container (run.sh FI_SRC mode) with its own JIT cache (src-<sha>), and times
# auto + every backend at the 96 x 2560 and 2560 x 6144 NVFP4 shapes, M in {8, 4096}.
# Does not stop or start the vLLM lane: run.sh refuses to start if the lane is up or another experiment runs.
#
# usage (on spark-5): ./run-9457.sh <workdir> <tree>...     (trees from prepare-src.sh)
set -uo pipefail
WORK=${1:?usage: run-9457.sh <workdir> <tree>...}; shift
HERE=$(cd "$(dirname "$0")" && pwd)
LOG="$WORK/run-9457.log"
REPS=${REPS:-3}
echo "[$(date -u +%T)] trees: $* reps: $REPS" >> "$LOG"
for rep in $(seq 1 "$REPS"); do
  for t in "$@"; do
    c=$(git -C "$t" rev-parse --short=10 HEAD)
    label="r${rep}-${c}"
    FI_SRC="$t" "$HERE/run.sh" "$WORK" "$label" --recipes nvfp4 --shapes ba,out --ms 8,4096 --iters 50 \
      > "$WORK/$label.out" 2>&1
    rc=$?
    echo "[$(date -u +%T)] $label exit=$rc rows=$(grep -c '"backend"' "$WORK/$label/results.jsonl" 2>/dev/null)" >> "$LOG"
    [ $rc -eq 0 ] || { echo "[$(date -u +%T)] stopping after a failure" >> "$LOG"; exit $rc; }
  done
done
echo "[$(date -u +%T)] DONE" >> "$LOG"
