#!/usr/bin/env bash
# Run fi_gemm_backends.py on spark-5 in a throwaway container made from the vLLM lane's image, with a
# chosen FlashInfer installed on top. Does not stop or touch the lane container (vllm_qwen38_next);
# records its request counts, the GPU state and the kernel log's Xid lines before and after.
#
# Memory: the first smoke run (2026-12-14 20:45 UTC) ran next to a live lane with ~20 GiB available;
# the lane's EngineCore exited without a traceback at 20:47 during the JIT compiles (SIGKILL, most
# likely the OOM killer; the kernel log needs sudo, so unconfirmed). So this script now refuses to
# start while the lane's engine is running (ALLOW_LANE=1 overrides), limits JIT parallelism, and a
# watchdog kills the benchmark container if MemAvailable drops below MIN_AVAIL_GIB (default 12).
#
# usage (on spark-5, from a copy of this directory):
#   ./run.sh <workdir> <label> [harness args...]
#   FI_VERSION=0.7.7 (default) | image (use the image's own FlashInfer, 0.7.1: the same-session control)
#   FI_SRC=<host path to a FlashInfer source checkout with submodules>: install that tree instead of PyPI
#     (JIT build, `pip install --no-deps --no-build-isolation`; deps from the 0.7.7 wheel's requirements)
#   IMAGE=<image id> (default: the image vllm_qwen38_next runs)
#   HARNESS=<script in this directory> (default fi_gemm_backends.py); RUN_PREFIX='ncu ...' runs it under a wrapper;
#   CACHE_TAG=-x: separate JIT / compile cache; FI3170_RASTER_N / FI3170_RASTER_N_LOG passed through (SHA-1265)
#   EXTRA_DOCKER_ARGS='--cap-add SYS_ADMIN' (GPU counters need it: RmProfilingAdminOnly=1 on spark-5)
# Output: <workdir>/<label>/{run.log, results.json, results.jsonl, pip-freeze.txt, host-before.txt, host-after.txt}
set -uo pipefail
WORK=${1:?usage: run.sh <workdir> <label> [harness args]}; LABEL=${2:?label}; shift 2
HERE=$(cd "$(dirname "$0")" && pwd)
FI_VERSION=${FI_VERSION:-0.7.7}
IMAGE=${IMAGE:-$(docker inspect -f '{{.Image}}' vllm_qwen38_next)}
LANE_HEALTH=${LANE_HEALTH:-localhost:8112/health}   # jarvis: 127.0.0.1:8000/v1/models
OUT="$WORK/$LABEL"; mkdir -p "$OUT" "$WORK/cache"
MIN_AVAIL_GIB=${MIN_AVAIL_GIB:-12}
CNAME="fi3170-$LABEL"
# Another session's experiment owns the host (2026-12-15: an SHA-942 oom-hunt had stopped the lane and was
# measuring memory state when this ticket's checkout and install perturbed it). Refuse while any is running.
BUSY=$(pgrep -fa 'oom-hunt|save-run\.sh|target/release/sparkforge|sparkforge (generate|verify|serve|onboard|judge)|nsys profile|ncu ' | grep -v -E 'pgrep|run\.sh' || true)
if [ -n "$BUSY" ] && [ "${ALLOW_BUSY:-0}" != 1 ]; then
  echo "another experiment is running on this host; not starting (ALLOW_BUSY=1 overrides):" >&2; echo "$BUSY" >&2; exit 2
fi
if curl -sf -m 5 "$LANE_HEALTH" >/dev/null && [ "${ALLOW_LANE:-0}" != 1 ]; then
  echo "the serving engine ($LANE_HEALTH) is up; stop it first (or ALLOW_LANE=1)" >&2; exit 2
fi
avail() { awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo; }
[ "$(avail)" -ge $((MIN_AVAIL_GIB + 8)) ] || { echo "MemAvailable $(avail) GiB < $((MIN_AVAIL_GIB + 8)) GiB" >&2; exit 2; }

host_state() {
  echo "utc: $(date -u '+%Y-%m-%d %H:%M:%S')"
  echo "lane: $(curl -s -m 5 localhost:8112/metrics | grep -E '^vllm:num_requests_(running|waiting)\{' | sed 's/{.*}//' | tr '\n' ' ')"
  nvidia-smi --query-gpu=name,compute_cap,driver_version,utilization.gpu,clocks.sm,clocks.max.sm,temperature.gpu,power.draw --format=csv
  grep MemAvailable /proc/meminfo
  docker ps --format '{{.Names}} {{.Status}}'
}
START=$(date -u '+%Y-%m-%d %H:%M:%S')
host_state > "$OUT/host-before.txt"

if [ -n "${FI_SRC:-}" ]; then
  # Same pins as the PyPI path; then the source tree, copied so the build can write next to it.
  INSTALL="pip freeze | grep -iE '^(torch|nvidia-[a-z0-9-]*cu13|triton)==' | grep -iv cutlass > /tmp/pin.txt; \
    uv pip install --system -q -c /tmp/pin.txt 'nvidia-cutlass-dsl[cu13]>=4.8.0' 'nvidia-cudnn-frontend>=1.33.0' \
      'apache-tvm-ffi>=0.1.11,<0.2' setuptools packaging; \
    pip uninstall -y -q flashinfer-python flashinfer-cubin flashinfer-jit-cache flashinfer-jit-cache-sm121a; \
    rm -rf \$(python3 -c 'import site; print(site.getsitepackages()[0])')/flashinfer_jit_cache; \
    cp -a /fisrc /tmp/fisrc && pip install -q --no-deps --no-build-isolation /tmp/fisrc && \
    python3 -c 'import flashinfer, os; print(\"flashinfer from source:\", flashinfer.__version__, os.path.dirname(flashinfer.__file__))'"
  FI_VERSION="src-$(git -C "$FI_SRC" rev-parse --short=10 HEAD)"
  SRC_MOUNT="-v $FI_SRC:/fisrc:ro"
elif [ "$FI_VERSION" = image ]; then
  INSTALL='true'
else
  # Pin torch (and its CUDA wheels) to what the image has so the resolver cannot replace it.
  # The CUTLASS DSL wheels are left free: 0.7.7 needs >= 4.8.0 and the image has 4.7.0.
  INSTALL="pip freeze | grep -iE '^(torch|nvidia-[a-z0-9-]*cu13|triton)==' | grep -iv cutlass > /tmp/pin.txt; \
    uv pip install --system -q -c /tmp/pin.txt 'flashinfer-python==$FI_VERSION' 'nvidia-cutlass-dsl[cu13]>=4.8.0' \
      'nvidia-cudnn-frontend>=1.33.0' 'apache-tvm-ffi>=0.1.11,<0.2'; \
    pip uninstall -y -q flashinfer-cubin flashinfer-jit-cache flashinfer-jit-cache-sm121a; \
    rm -rf \$(python3 -c 'import site; print(site.getsitepackages()[0])')/flashinfer_jit_cache"
  # ^ the image's 0.7.1 AOT packages would otherwise sit next to 0.7.7 and could supply prebuilt modules;
  #   the uninstall leaves an empty flashinfer_jit_cache/providers namespace that 0.7.7's import trips on
fi

echo "image: $IMAGE  flashinfer: $FI_VERSION  args: $*" | tee "$OUT/run.log"

# Watchdog: kill the benchmark container if host memory runs low.
( while sleep 2; do
    docker inspect "$CNAME" >/dev/null 2>&1 || { [ -f "$OUT/.started" ] && break; continue; }
    touch "$OUT/.started"
    a=$(avail)
    if [ "$a" -lt "$MIN_AVAIL_GIB" ]; then
      echo "WATCHDOG: MemAvailable ${a} GiB < ${MIN_AVAIL_GIB} GiB, killing $CNAME" | tee -a "$OUT/run.log"
      docker kill "$CNAME" >/dev/null 2>&1; break
    fi
  done ) &
WD=$!

docker run --rm --gpus all --ipc=host --name "$CNAME" --entrypoint bash ${SRC_MOUNT:-} ${EXTRA_DOCKER_ARGS:-} \
  -e MAX_JOBS=${MAX_JOBS:-4} -e FLASHINFER_NVCC_THREADS=1 -e FLASHINFER_JIT_PREBUILD_MAX_JOBS=${MAX_JOBS:-4} \
  -v "$HERE:/work:ro" -v "$OUT:/out" -v "$WORK/cache:/cache" \
  -e FLASHINFER_WORKSPACE_BASE=/cache/fi-$FI_VERSION${CACHE_TAG:-} -e UV_CACHE_DIR=/cache/uv -e HOME=/cache/home${CACHE_TAG:-} -e FI3170_RASTER_N -e FI3170_RASTER_N_LOG \
  "$IMAGE" -c "set -e; $INSTALL; uv pip install --system -q cupti-python 2>/dev/null || pip install -q cupti-python || true; \
    pip freeze > /out/pip-freeze.txt; cd /out; ${RUN_PREFIX:-} python3 /work/${HARNESS:-fi_gemm_backends.py} --json /out/results.json $*" \
  2>&1 | tee -a "$OUT/run.log"
rc=${PIPESTATUS[0]}
kill "$WD" 2>/dev/null; rm -f "$OUT/.started"

host_state > "$OUT/host-after.txt"
{ echo "exit: $rc"; journalctl -k --since "$START" --no-pager 2>/dev/null | grep -i xid || echo "(no Xid lines since $START)"; } >> "$OUT/host-after.txt"
echo "exit $rc -> $OUT"
exit "$rc"
