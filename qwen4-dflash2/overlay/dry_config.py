"""Resolve the full vLLM engine config for Qwen4 + DFlash2 without loading weights.

Runs vLLM's config validation (spec-decode allow-list, draft resolution, aux layer
ids, cache block sizes) in seconds, with no engine, no weights and no KV cache.

    docker run --rm -i --gpus all -v "$MODELS":/models \
      --entrypoint python3 vllm-openai:qwen4-dflash-taps -I - < dry_config.py

MODEL / DRAFT override the in-container paths (pass them with -e). Prints DRY_CONFIG_OK on success.
"""
import os

from vllm.engine.arg_utils import EngineArgs
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
    get_eagle3_aux_layers_from_config,
)

args = EngineArgs(
    model=os.environ.get("MODEL", "/models/Qwen4-35B-A3B-NVFP4"),
    trust_remote_code=True,
    quantization="modelopt_mixed",
    dtype="bfloat16",
    kv_cache_dtype="fp8",
    max_model_len=262144,
    max_num_seqs=16,
    max_num_batched_tokens=8192,
    gpu_memory_utilization=0.65,
    enable_prefix_caching=True,
    speculative_config={
        "method": "dflash",
        "model": os.environ.get("DRAFT", "/models/Qwen4-35B-A3B-Dflash2"),
        "num_speculative_tokens": 4,  # k=7 passes here but fails at engine init (QSA ring capacity)
        # RadixArk: the draft fails CUDA-graph capture on a quantized KV cache.
        "kv_cache_dtype": "auto",
    },
)
cfg = args.create_engine_config()
sc = cfg.speculative_config
aux = get_eagle3_aux_layers_from_config(sc)
print("target arch     ", cfg.model_config.architectures)
print("spec            ", sc.method, "k =", sc.num_speculative_tokens)
print("draft arch      ", sc.draft_model_config.architectures)
print("uses aux states ", sc.uses_aux_hidden_states)
print("aux layer ids   ", aux)
print("block / mamba   ", cfg.cache_config.block_size, cfg.cache_config.mamba_block_size)
assert sc.uses_aux_hidden_states
assert aux == (20, 24, 28, 32, 36), aux
print("DRY_CONFIG_OK")
