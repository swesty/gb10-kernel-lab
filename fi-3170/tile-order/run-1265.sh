#!/usr/bin/env bash
# SHA-1265: b12x dense GEMM walking tiles along N (FI3170_RASTER_N=1) against the default along M, on FlashInfer main
# 578472bf4 + raster_patch.py (tree from the patched worktree). Each mode has its own JIT cache (CACHE_TAG).
#   1. placement timing: placement_probe.py, 10 copies x 3 rounds, b12x and cuDNN, NVFP4 and MXFP8, out at M = 4096
#   2. placement bytes: the same under Nsight Compute (privileged container, cache flushed per pass, clocks free)
#   3. sweep: fi_gemm_backends.py, both recipes, the 5 Flash Next shapes, M 1..4096, b12x and cuDNN, modes interleaved
# SKIP_NCU=1 skips step 2 (the sm_120 run on jarvis); REPS (default 2) sweep repeats; IMAGE as for run.sh.
# Does not stop or start the vLLM lane; run.sh refuses if the lane is up or another experiment runs.
# usage (on spark-5): ./run-1265.sh <workdir> <patched tree>
set -uo pipefail
WORK=${1:?usage: run-1265.sh <workdir> <tree>}; TREE=${2:?tree}
HERE=$(cd "$(dirname "$0")" && pwd)
LOG="$WORK/run-1265.log"
NCU="ncu --nvtx --print-nvtx-rename kernel -k regex:cutlass --cache-control all --clock-control none --metrics gpu__time_duration.sum,sm__cycles_elapsed.avg.per_second,lts__d_sectors_fill_sysmem.sum,lts__t_sectors_aperture_sysmem_op_write.sum,lts__t_sector_hit_rate.pct -o /out/place -f"
step() {  # step <label> <mode> [env...] -- <run.sh args>
  local label=$1 mode=$2; shift 2
  local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  env FI3170_RASTER_N="$mode" CACHE_TAG="-rn$mode" FI_SRC="$TREE" "${envs[@]}" "$HERE/run.sh" "$WORK" "$label" "$@" \
    > "$WORK/$label.out" 2>&1
  local rc=$?
  echo "[$(date -u +%T)] $label exit=$rc" >> "$LOG"
  [ $rc -eq 0 ] || { echo "[$(date -u +%T)] stopping after a failure" >> "$LOG"; exit $rc; }
}
echo "[$(date -u +%T)] tree $TREE ($(git -C "$TREE" log --oneline -1))" >> "$LOG"
for recipe in nvfp4 mxfp8; do
  for mode in 0 1; do
    step "place-time-$recipe-rn$mode" $mode HARNESS=placement_probe.py -- --recipe $recipe --copies 10 --rounds 3 --iters 30
  done
done
for recipe in $([ "${SKIP_NCU:-0}" = 1 ] || echo nvfp4 mxfp8); do
  for mode in 0 1; do
    step "place-ncu-$recipe-rn$mode" $mode HARNESS=placement_probe.py EXTRA_DOCKER_ARGS=--cap-add=SYS_ADMIN "RUN_PREFIX=$NCU" -- \
      --recipe $recipe --copies 10 --ncu --launches 3
    docker run --rm --cap-add SYS_ADMIN -v "$WORK:/w" --entrypoint bash "${IMAGE:-$(docker inspect -f '{{.Image}}' vllm_qwen38_next)}" -c \
      "ncu --import /w/place-ncu-$recipe-rn$mode/place.ncu-rep --csv --page raw --print-units base --print-nvtx-rename kernel > /w/place-ncu-$recipe-rn$mode/place-raw.csv 2>/dev/null"
  done
done
for rep in $(seq 1 "${REPS:-2}"); do
  for mode in 0 1; do
    step "sweep-r$rep-rn$mode" $mode -- --recipes nvfp4,mxfp8 --shapes qkvz,ba,out,gu,down --ms 1,8,32,128,1024,4096 \
      --backends b12x,cudnn --iters 30
  done
done
echo "[$(date -u +%T)] DONE" >> "$LOG"
