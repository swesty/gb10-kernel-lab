#!/bin/bash
# pipecheck.sh: tensor / MUFU (XU) / FMA / issue-slot utilisation of the b12x selected-position attention kernel
# on GB10, stock vs final (pipeline + split QK + S<3,3,3> swizzle), 16K context, 4,096 rows, kv_warps 2.
# The engine image ships stock b12x; the final variant mounts the live engine's modified _selected_forward.py
# (copied with docker cp into ~/fi-pr/fast/, identical to recipe mods/flashnext-gb10-fast).
cd ~/fi-pr; mkdir -p out/pipes
( while true; do a=$(awk "/MemAvailable/{print int(\$2/1048576)}" /proc/meminfo); [ "$a" -lt 3 ] && docker kill fi-pr-pipes >/dev/null 2>&1 && echo "WATCHDOG KILL avail=${a}G" >> out/pipes/watchdog.txt; sleep 1; done ) & WD=$!; trap "kill $WD" EXIT
M=gpu__time_duration.sum,sm__inst_executed.sum,smsp__issue_active.avg.pct_of_peak_sustained_active,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,sm__inst_executed_pipe_tensor_subpipe_hmma.sum,sm__inst_executed_pipe_xu.sum,sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active,sm__inst_executed_pipe_fma.sum,sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active,sm__inst_executed_pipe_alu.sum,sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active,sm__inst_executed_pipe_lsu.sum,sm__inst_executed_pipe_uniform.sum,sass__inst_executed_per_opcode
run() { # run <name> <PIPE> <SPLITQK> <SWZ>
  MNT=(); [ "$1" = final ] && MNT=(-v $HOME/fi-pr/fast/_selected_forward.py:/usr/local/lib/python3.12/dist-packages/b12x/attention/paged/_selected_forward.py:ro)
  docker run --rm --name fi-pr-pipes --gpus all --ipc=host --cap-add SYS_ADMIN -e CUTE_DSL_ARCH=sm_121a -e B12X_COMPILE_WORKERS=1 \
    -e PYTHONDONTWRITEBYTECODE=1 -e B12X_SELECTED_PIPELINE=$2 -e B12X_SELECTED_SPLITQK=$3 -e B12X_SELECTED_SWZ333=$4 "${MNT[@]}" \
    -v /opt/nvidia/nsight-compute/2025.3.1:/ncu:ro -v $HOME/fi-pr:/w -v $HOME/fi-pr/cache-pipes-$1:/root/.cache -w /w \
    --entrypoint /ncu/ncu 06e0b04bcba1 --profile-from-start off --kernel-name regex:SelectedPositionPagedForward --launch-count 1 \
    --clock-control none --cache-control none --metrics $M --print-metric-instances details --csv \
    python3 attn_harness.py --context 16384 --kv-warps 2 --profile-one 2 --iters 3 --check-rows 4 2>&1 \
    | grep -vE "UserWarning|warnings.warn|use_fast" > out/pipes/pipes_$1.csv
}
[ "${ONLY:-}" != final ] && run stock 0 0 0
run final 1 1 1
echo done > out/pipes/DONE
