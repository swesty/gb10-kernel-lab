#!/usr/bin/env bash
# Serve Qwen4-35B-A3B NVFP4 with the RadixArk DFlash2 drafter at k=4: the exact flags that ran in production
# on an RTX PRO 6000 Blackwell (96 GB, sm_120). Build the image first (overlay/README.md).
#
#   MODELS=/path/to/models ./serve.sh            # expects $MODELS/Qwen4-35B-A3B-NVFP4 and $MODELS/Qwen4-35B-A3B-Dflash2
#
# Everything below the docker line is passed to `vllm serve` (the image's entrypoint). Tunables:
#   GPU_UTIL   0.65 on the 96 GB card (leaves room for a second model). On a 128 GB DGX Spark, whose GPU
#              memory is shared with the OS, see PORTING-DGX-SPARK.md before raising it.
#   MAX_LEN    262144 here; the model's native context is 1,048,576.
#   EXTRA      any extra vllm serve flags, e.g. "--api-key $KEY" or "--enable-prompt-tokens-details".
set -euo pipefail
: "${MODELS:?set MODELS to the directory holding both checkpoints}"
IMAGE=${IMAGE:-vllm-openai:qwen4-dflash-taps}
PORT=${PORT:-8000}
GPU_UTIL=${GPU_UTIL:-0.65}
MAX_LEN=${MAX_LEN:-262144}
exec docker run --rm --name qwen4-dflash2 --gpus all --ipc host --shm-size 8g \
  -p "127.0.0.1:${PORT}:${PORT}" -v "$MODELS":/models:ro -v "${CACHE:-$HOME/.cache/vllm-qwen4}":/root/.cache \
  ${DOCKER_EXTRA:-} "$IMAGE" \
  --port "$PORT" \
  --model /models/Qwen4-35B-A3B-NVFP4 \
  --trust-remote-code --quantization modelopt_mixed --dtype bfloat16 \
  --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 \
  --enable-prefix-caching \
  --max-model-len "$MAX_LEN" --max-num-seqs 16 --max-num-batched-tokens 8192 \
  --gpu-memory-utilization "$GPU_UTIL" \
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 \
  --speculative-config '{"method":"dflash","model":"/models/Qwen4-35B-A3B-Dflash2","num_speculative_tokens":4,"kv_cache_dtype":"auto"}' \
  ${EXTRA:-}
