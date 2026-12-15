#!/usr/bin/env bash
# Bisect which earlier test file makes test_w4a16_e2e.py hit an illegal memory access on GB10 when the b12x MoE
# directory runs in one pytest process (moe-all-077). Each step runs <candidate files> + the target in one
# process with FI3170_STOP_ON_IMA=1 (stops at the first fault). Assumes a single culprit file; if neither half
# reproduces, it stops and reports the interaction.
#
# The fault needs cold compile caches (kernels compiled in the same process): COLD=1 gives every step its own
# fresh cache (deleted afterwards). SKIP_ALL=1 skips the full-prefix check (already shown by moe-all-cold).
#
# usage (on spark-5, lane down): ./bisect-ima.sh <workdir>     log: <workdir>/bisect-ima.log
set -uo pipefail
WORK=${1:?usage: bisect-ima.sh <workdir>}
HERE=$(cd "$(dirname "$0")" && pwd)
SRC="$WORK/flashinfer-v0.7.7"; D=tests/experimental/b12x/moe; TARGET=$D/test_w4a16_e2e.py
LOG="$WORK/bisect-ima.log"
mapfile -t ALL < <(cd "$SRC" && ls $D/test_*.py | sort | awk -v t="$TARGET" '$0 < t')
step=0
repro() {  # repro <label> <files...>: 0 if the target faults after these files
  local label=$1; shift
  local tag=""; [ "${COLD:-0}" = 1 ] && tag="-bisect-$label"
  PLUGIN=1 FI3170_STOP_ON_IMA=1 CACHE_TAG="$tag" "$HERE/run-tests.sh" "$WORK" "bisect-$label" "$@" "$TARGET" > /dev/null 2>&1
  [ -n "$tag" ] && docker run --rm -v "$WORK/cache:/c" --entrypoint rm "${IMAGE:-$(docker inspect -f '{{.Image}}' vllm_qwen38_next)}" -rf "/c/fi-0.7.7$tag" "/c/home$tag"
  local f="$WORK/bisect-$label/first-ima.txt"
  if [ -s "$f" ]; then echo "[$(date -u +%T)] $label: $# files -> IMA at $(head -1 "$f")" >> "$LOG"; return 0; fi
  echo "[$(date -u +%T)] $label: $# files -> no IMA" >> "$LOG"; return 1
}
echo "[$(date -u +%T)] ${#ALL[@]} files before the target (COLD=${COLD:-0})" >> "$LOG"
cand=("${ALL[@]}")
[ "${SKIP_ALL:-0}" = 1 ] || repro all "${cand[@]}" || { echo "full prefix does not reproduce" >> "$LOG"; exit 1; }
while [ ${#cand[@]} -gt 1 ]; do
  step=$((step + 1)); h=$(( ${#cand[@]} / 2 ))
  a=("${cand[@]:0:h}"); b=("${cand[@]:h}")
  if repro "s${step}a" "${a[@]}"; then cand=("${a[@]}")
  elif repro "s${step}b" "${b[@]}"; then cand=("${b[@]}")
  else echo "neither half alone reproduces: an interaction between ${a[*]} and ${b[*]}" >> "$LOG"; exit 2; fi
done
echo "CULPRIT: ${cand[0]}" >> "$LOG"
