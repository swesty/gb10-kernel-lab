#!/usr/bin/env bash
# Sample the GB10's SM clock, power and temperature every 200 ms while b12x, cuDNN and b12x again run the
# 2560 x 6144 NVFP4 GEMM at M = 4096 (base build), each in its own run.sh container, to see whether b12x's
# slowdown across a session (401 to 485 us) follows the clock. Output: <workdir>/clock-sample.csv,
# clock-windows.txt (backend, start, end in epoch seconds), clock-<label>.out, and the run directories.
# usage (on spark-5): ./clock-probe.sh <workdir> <tree>
set -uo pipefail
WORK=${1:?usage: clock-probe.sh <workdir> <tree>}; TREE=${2:?tree}
HERE=$(cd "$(dirname "$0")" && pwd)
nvidia-smi --query-gpu=timestamp,utilization.gpu,clocks.sm,power.draw,temperature.gpu \
  --format=csv,noheader,nounits -lms 200 > "$WORK/clock-sample.csv" 2>/dev/null &
SP=$!
: > "$WORK/clock-windows.txt"
i=0
for b in b12x cudnn b12x; do
  i=$((i + 1)); label="r5-$i-$b"
  s=$(date +%s.%N)
  FI_SRC="$TREE" "$HERE/run.sh" "$WORK" "$label" --recipes nvfp4 --shapes out --ms 4096 --backends "$b" --iters 100 \
    > "$WORK/clock-$label.out" 2>&1
  echo "$label $s $(date +%s.%N) exit=$?" >> "$WORK/clock-windows.txt"
done
kill $SP
