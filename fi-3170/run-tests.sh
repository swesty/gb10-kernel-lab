#!/usr/bin/env bash
# Run FlashInfer's own pytest files from a tagged source checkout on spark-5, in the same throwaway
# container setup as run.sh (lane image + the chosen FlashInfer wheel, 0.7.1 AOT packages removed,
# lane must be down, memory watchdog). For #3170 item 2 (b12x MoE on SM121).
#
# usage (on spark-5): ./run-tests.sh <workdir> <label> <tests...>
#   FI_VERSION=0.7.7 (default; also the source tag checked out), PYTEST_ARGS="-q -x" etc.
#   PER_FILE=1: one pytest process per test file (junit-<file>.xml each), so a CUDA fault that poisons
#   the context (illegal memory access) cannot turn every later test into a setup error.
#   PLUGIN=1: load fi3170_plugin.py (FI3170_TRACE_W4A16=1, FI3170_STOP_ON_IMA=1 are passed through).
#   CUTE_DSL_KEEP=cubin: keep compiled cubins in <out>/dump and write `cuobjdump -res-usage` to <out>/res-usage.txt.
#   PRE_CMD='...': shell run in the container after the install and before pytest (e.g. a sed patch).
#   PYTEST_PREFIX='compute-sanitizer ...': run pytest under a wrapper (single-process mode).
#   EXTRA_DOCKER_ARGS='-v a:b:ro ...': extra docker run arguments (e.g. mount a host compute-sanitizer).
#   CACHE_TAG=-x: use fresh JIT/compile caches (/cache/fi-<ver>-x, /cache/home-x) so kernels are rebuilt.
# Output: <workdir>/<label>/{pytest.log, junit.xml, pip-freeze.txt, host-before.txt, host-after.txt}
set -uo pipefail
WORK=${1:?usage: run-tests.sh <workdir> <label> <tests...>}; LABEL=${2:?label}; shift 2
FI_VERSION=${FI_VERSION:-0.7.7}
IMAGE=${IMAGE:-$(docker inspect -f '{{.Image}}' vllm_qwen38_next)}
LANE_HEALTH=${LANE_HEALTH:-localhost:8112/health}   # jarvis: 127.0.0.1:8000/v1/models
OUT="$WORK/$LABEL"; SRC="$WORK/flashinfer-v$FI_VERSION"; mkdir -p "$OUT" "$WORK/cache"
MIN_AVAIL_GIB=${MIN_AVAIL_GIB:-12}; CNAME="fi3170-$LABEL"
curl -sf -m 5 "$LANE_HEALTH" >/dev/null && { echo "the serving engine ($LANE_HEALTH) is up; stop it first" >&2; exit 2; }
avail() { awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo; }
[ -d "$SRC" ] || git clone -q --depth 1 -b "v$FI_VERSION" https://github.com/flashinfer-ai/flashinfer.git "$SRC"
host_state() { echo "utc: $(date -u '+%F %T')"; nvidia-smi --query-gpu=name,compute_cap,driver_version,utilization.gpu,clocks.sm,temperature.gpu --format=csv; grep MemAvailable /proc/meminfo; }
START=$(date -u '+%F %T'); host_state > "$OUT/host-before.txt"
echo "flashinfer v$FI_VERSION @ $(git -C "$SRC" rev-parse --short HEAD); tests: $*" | tee "$OUT/pytest.log"

( while sleep 2; do
    docker inspect "$CNAME" >/dev/null 2>&1 || { [ -f "$OUT/.started" ] && break; continue; }
    touch "$OUT/.started"
    a=$(avail); [ "$a" -lt "$MIN_AVAIL_GIB" ] && { echo "WATCHDOG: MemAvailable ${a} GiB, killing $CNAME" | tee -a "$OUT/pytest.log"; docker kill "$CNAME" >/dev/null; break; }
  done ) &
WD=$!

docker run --rm --gpus all --ipc=host --name "$CNAME" --entrypoint bash \
  -e MAX_JOBS=${MAX_JOBS:-4} -e FLASHINFER_NVCC_THREADS=1 -e FLASHINFER_JIT_PREBUILD_MAX_JOBS=${MAX_JOBS:-4} \
  ${EXTRA_DOCKER_ARGS:-} -v "$SRC:/src:ro" -v "$OUT:/out" -v "$WORK/cache:/cache" -v "$(cd "$(dirname "$0")" && pwd):/work:ro" \
  -e FLASHINFER_WORKSPACE_BASE=/cache/fi-$FI_VERSION${CACHE_TAG:-} -e UV_CACHE_DIR=/cache/uv -e HOME=/cache/home${CACHE_TAG:-} \
  -e PYTHONPATH=/work -e FI3170_TRACE_W4A16 -e FI3170_STOP_ON_IMA -e FI3170_SMEM_PAD -e FI3170_DUMP_PTRS -e PYTORCH_NO_CUDA_MEMORY_CACHING -e CUTE_DSL_KEEP ${CUTE_DSL_KEEP:+-e CUTE_DSL_DUMP_DIR=/out/dump} \
  "$IMAGE" -c "set -e
    pip freeze | grep -iE '^(torch|nvidia-[a-z0-9-]*cu13|triton)==' | grep -iv cutlass > /tmp/pin.txt
    uv pip install --system -q -c /tmp/pin.txt 'flashinfer-python==$FI_VERSION' 'nvidia-cutlass-dsl[cu13]>=4.8.0' \
      'nvidia-cudnn-frontend>=1.33.0' 'apache-tvm-ffi>=0.1.11,<0.2' pytest
    pip uninstall -y -q flashinfer-cubin flashinfer-jit-cache flashinfer-jit-cache-sm121a
    rm -rf \$(python3 -c 'import site; print(site.getsitepackages()[0])')/flashinfer_jit_cache
    pip freeze > /out/pip-freeze.txt
    [ -z \"\$CUTE_DSL_KEEP\" ] || mkdir -p /out/dump
    ${PRE_CMD:-true}
    cp -r /src /tmp/src && cd /tmp/src && rm -rf flashinfer   # import the installed wheel, not the source tree
    if [ '${PER_FILE:-0}' = 1 ]; then
      for f in \$(find $* -name 'test_*.py' | sort); do
        b=\$(basename \$f .py); echo \"== \$f\"
        python3 -m pytest ${PYTEST_ARGS:--q -rfEs} -p no:cacheprovider ${PLUGIN:+-p fi3170_plugin} --junitxml=/out/junit-\$b.xml \$f | tail -3 || true
      done
    else
      ${PYTEST_PREFIX:-} python3 -m pytest ${PYTEST_ARGS:--q -rfEs} -p no:cacheprovider ${PLUGIN:+-p fi3170_plugin} --junitxml=/out/junit.xml $* || echo pytest-exit \$?
    fi
    if [ -d /out/dump ]; then find /out/dump -name '*.cubin' | sort | while read c; do echo \"== \$c\"; cuobjdump -res-usage \$c; done > /out/res-usage.txt 2>&1; fi" \
  2>&1 | grep -v -E 'nanobind|leaked (instance|type|function)|^ - ' | tee -a "$OUT/pytest.log"
rc=${PIPESTATUS[0]}
kill "$WD" 2>/dev/null; rm -f "$OUT/.started"
host_state > "$OUT/host-after.txt"
{ echo "exit: $rc"; journalctl -k --since "$START" --no-pager 2>/dev/null | grep -i xid || echo "(no Xid lines since $START)"; } >> "$OUT/host-after.txt"
echo "exit $rc -> $OUT"; exit "$rc"
