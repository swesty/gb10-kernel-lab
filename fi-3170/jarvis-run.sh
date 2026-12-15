#!/usr/bin/env bash
# The item-2 MoE tests on jarvis (RTX PRO 6000 Blackwell Workstation, sm_120) for the SM120 / SM121 split.
# Stops jarvis's serving instance through llamactl and always restarts it on exit (same procedure as
# gb10-kernel-lab scripts/sm120/all.sh). Image vllm/vllm-openai:v0.30.0 matches spark-5's lane image
# (Python 3.12.3, torch 2.13.0+cu130, CUDA 13.0.2); run-tests.sh installs FlashInfer 0.7.7 on top.
#
# usage (on jarvis, from a copy of this directory): ./jarvis-run.sh <workdir> [moe|gemm]
#   moe (default): the item-2 test runs; gemm: fi_gemm_backends.py through run.sh (FlashInfer 0.7.7);
#   memcheck: compute-sanitizer on the W4A16 compact-tail test with PyTorch caching off (packed_route_indices overrun)
set -uo pipefail
WORK=${1:?usage: jarvis-run.sh <workdir> [moe|gemm]}; WHAT=${2:-moe}
HERE=$(cd "$(dirname "$0")" && pwd)
INSTANCE=${INSTANCE:-qwen3.8-27b}
K=$(python3 -c "import yaml;print(yaml.safe_load(open('/home/jarvis/docker/llamactl/config.yaml'))['auth']['management_keys'][0])")
api() { curl -s -X POST -H "Authorization: Bearer $K" "http://127.0.0.1:8080/api/v1/instances/$INSTANCE/$1"; }
gpu_mem() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; }
mkdir -p "$WORK"; LOG="$WORK/driver.log"
log() { echo "[$(date -u +%FT%TZ)] $* | gpu_mem=$(gpu_mem)MiB" | tee -a "$LOG"; }

restore() {
  log "restoring $INSTANCE"
  api start >/dev/null
  t0=$(date +%s); until curl -sf -m 5 http://127.0.0.1:8000/v1/models >/dev/null; do sleep 10; [ $(( $(date +%s) - t0 )) -gt 1200 ] && break; done
  log "serving status $(curl -s -o /dev/null -w %{http_code} -m 5 http://127.0.0.1:8000/v1/models)"
}
trap restore EXIT

log "lane: $(curl -s -m 5 http://127.0.0.1:8000/metrics | grep -E '^vllm:num_requests_(running|waiting)\{' | sed 's/{.*}//' | tr '\n' ' ')"
log "stopping $INSTANCE"
api stop >/dev/null
for i in $(seq 1 100); do
  ! curl -sf -m 3 http://127.0.0.1:8000/v1/models >/dev/null && [ "$(gpu_mem)" -lt 4000 ] && break; sleep 3
done
log "stopped"

export IMAGE=${IMAGE:-vllm/vllm-openai:v0.30.0} LANE_HEALTH=127.0.0.1:8000/v1/models
if [ "$WHAT" = memcheck ]; then
  # the v0.30.0 image has no compute-sanitizer: mount the host's (CUDA 13.2, /usr/local/cuda-13.2/compute-sanitizer)
  PLUGIN=1 FI3170_DUMP_PTRS=1 PYTORCH_NO_CUDA_MEMORY_CACHING=1 EXTRA_DOCKER_ARGS="-v /usr/local/cuda-13.2/compute-sanitizer:/sanitizer:ro" \
  PYTEST_PREFIX="/sanitizer/compute-sanitizer --tool memcheck --report-api-errors no --target-processes all --print-limit 2000 --log-file /out/memcheck.log" \
    "$HERE/run-tests.sh" "$WORK" memcheck-ptrs-sm120 \
    "tests/experimental/b12x/moe/test_w4a16_e2e.py::test_w4a16_e8m0_native_compact_tail_uses_ceil_scale_grid[relu2-112]" | tail -2
  log "memcheck done"; exit 0
fi
if [ "$WHAT" = gemm ]; then
  FI_VERSION=0.7.7 "$HERE/run.sh" "$WORK" fi-077-sm120 --iters 30 | tail -2
  log "gemm done"; exit 0
fi
"$HERE/run-tests.sh" "$WORK" moe-077-sm120 tests/experimental/b12x/moe/test_fused_moe.py \
  tests/experimental/b12x/moe/test_sparse_moe_qwen_shapes.py tests/experimental/b12x/moe/test_nvfp4_auto.py \
  tests/experimental/b12x/moe/test_moe_equivalence.py tests/experimental/b12x/moe/test_nvfp4_split_backend.py | tail -3
PER_FILE=1 "$HERE/run-tests.sh" "$WORK" moe-perfile-077-sm120 tests/experimental/b12x/moe | tail -2
"$HERE/run-tests.sh" "$WORK" moe-all-077-sm120 tests/experimental/b12x/moe | tail -3
log "tests done"
