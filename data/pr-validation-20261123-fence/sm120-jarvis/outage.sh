#!/bin/bash
# outage.sh: stops production qwen3.8-27b through llamactl, times patched/fenced/fallback at the PR-table sizes
# (2 alternating rounds, 512 MB L2 flush), runs the ncu register/spill check, and ALWAYS restarts production on exit.
cd ~/fi-pr; source ./common.sh; mkdir -p $O
K=$(python3 -c "import yaml;print(yaml.safe_load(open('/home/jarvis/docker/llamactl/config.yaml'))['auth']['management_keys'][0])")
restore() {
  log "restoring prod"
  curl -s -X POST -H "Authorization: Bearer $K" http://127.0.0.1:8080/api/v1/instances/qwen3.8-27b/start >/dev/null
  t0=$(date +%s); until curl -sf http://127.0.0.1:8000/v1/models >/dev/null; do sleep 10; [ $(( $(date +%s)-t0 )) -gt 900 ] && break; done
  log "prod status $(curl -s -o /dev/null -w %{http_code} http://127.0.0.1:8000/v1/models) DONE"
  date -u +%FT%TZ > $O/outage_end; echo done > $O/OUTAGE_DONE
}
trap restore EXIT
log "stopping prod"
curl -s -X POST -H "Authorization: Bearer $K" http://127.0.0.1:8080/api/v1/instances/qwen3.8-27b/stop >/dev/null
for i in $(seq 1 60); do [ "$(docker ps -q --filter ancestor=vllm-openai:v0.30.0-pr55601 | wc -l)" = 0 ] && [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) -lt 2000 ] && break; sleep 3; done
date -u +%FT%TZ > $O/outage_start; log "prod stopped"
nvidia-smi -q -d CLOCK,POWER | grep -E "Graphics|SM |Memory |Power Limit|Power Draw" | head -12 > $O/gpu_state.txt
log "timing"
for r in 1 2; do for T in 16 64 256 1024 4096; do
  if [ $r = 1 ]; then OR="patched fenced fallback"; else OR="fallback fenced patched"; fi
  for V in $OR; do run $V python3 mtp_gemm_harness.py --tokens $T --iters 20 --flush-mb $FLUSH | grep -E "TFLOPS" | sed "s/^/r=$r T=$T $V /" >> $O/mtp.txt; done
done; done
log "ncu"
for V in patched fenced fallback; do for T in 16 4096; do
  echo "== $V tokens=$T" >> $O/regcheck.csv
  run $V /ncu/ncu --kernel-name regex:MTPPrefill --launch-skip 1 --launch-count 1 --clock-control none --cache-control none \
    --metrics $M --csv python3 mtp_gemm_harness.py --tokens $T --iters 3 --flush-mb $FLUSH | grep -E '^"' >> $O/regcheck.csv
done; done
log "all steps finished"
