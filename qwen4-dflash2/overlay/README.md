# qwen4-dflash-taps: run the RadixArk DFlash2 drafter on Qwen4-35B-A3B in vLLM

**Status:** in service since 2026-12-04 on an RTX PRO 6000 Blackwell (sm_120), at k=4, built on the day-0
`vllm/vllm-openai:qwen4` image (amd64 digest `sha256:5db74326...`). Acceptance length on GSM8K is 3.82, so the
taps are feeding the drafter what it was trained on. Not yet tried on a DGX Spark; see
[`../PORTING-DGX-SPARK.md`](../PORTING-DGX-SPARK.md).

## Why

The day-0 image (`0.1.dev26393+gf247de72b`) serves Qwen4-35B-A3B with its native MTP head but cannot drive a
DFlash2 drafter, and the only DFlash2 drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`) was published for SGLang. Two
things block it in vLLM:

1. **No aux hidden-state taps.** The outer class `Qwen4ExpForConditionalGeneration` inherits `SupportsEagle3`
   from Qwen3.5, but the inherited setter asserts an `EagleModelMixin` decoder. `Qwen4ExpModel` is a plain
   `nn.Module` whose forward collects nothing. The mixin's built-in capture (`hidden_states + residual`) would
   be wrong anyway for a model with four hyper-connection (HC) residual streams.
2. **An allow-list.** `model_executor/models/config.py`
   (`Qwen4ExpForConditionalGenerationConfig.verify_and_update_config`) raises `NotImplementedError` for any
   speculative method other than `mtp`, `ngram` and `ngram_gpu`.

## What the patch does (`qwen4-dflash-taps.patch`, two files)

- `models/qwen4_exp/nvidia/model.py`
  - `Qwen4ExpDecoderLayer.forward(..., aux_out=None)`: when given a list, appends `block_input.clone()`.
    `block_input` is the HC read-out of the multi-stream state that feeds the layer's attention (after the HC
    sequence-parallel all-gather, so the rows cover all tokens).
  - `Qwen4ExpModel`: `aux_hidden_state_layers` (default `()`) and a validating `set_aux_hidden_state_layers`
    that sorts, de-duplicates, rejects ids outside `[0, num_layers)` and refuses pipeline parallelism above 1.
    The forward passes `aux_out` to flagged layers and returns `(sample_hidden_states, aux_list)` when taps are
    set, which is the shape vLLM's GPU model runner unpacks.
  - `Qwen4ExpForCausalLM` (now also `SupportsEagle3`) and `Qwen4ExpForConditionalGeneration` override
    `set_aux_hidden_state_layers` and `get_eagle3_default_aux_hidden_state_layers` and route them to the
    model's taps.
- `model_executor/models/config.py`: adds `"dflash"` to the allow-list.

With no DFlash or EAGLE3 drafter configured, `aux_hidden_state_layers` stays `()` and behaviour is unchanged.
The MTP head calls the decoder layer without `aux_out`. The code comments carry the marker
`homelab qwen4-dflash-taps`, which the Dockerfile counts to prove the patch landed.

## Why this tap matches what the drafter was trained on

SGLang PR #55182 (`b69214f`) is the build RadixArk trained against (`radixark/sglang-day0-qwen4`). In it:

- `spec_aux_hidden_state.py:29` maps the DFlash `target_layer_ids` `[19, 23, 27, 31, 35]` to capture layers
  `[i + 1]`, which is `[20, 24, 28, 32, 36]`. vLLM's `eagle3_utils.get_eagle3_aux_layers_from_config` applies
  the same +1, and `dry_config.py` asserts the result.
- `qwen4_exp.py:1973-1984` (`_prepare_attn_stage`) captures right after `attn_boundary.prepare`, which is the
  HC read-out entering the marked layer's attention.
- The drafter's `fc.weight` is `[2048, 10240]`, which is 5 taps times a hidden size of 2048, so each tap is a
  single stream. vLLM's DFlash speculator concatenates the taps on the last dimension.

vLLM's fused `attn_hc.combine_and_mix` and SGLang's `prepare` compute the same read-out with different kernels,
so the taps are probably not bit-identical to SGLang's. The acceptance length is the check that this does not
matter: a wrong layer or tensor gives AL near 1, and the measured AL is 3.82 at k=4.

## Why widening the allow-list is safe (from reading the code)

- The PLE n-gram context (`models/qwen4_exp/nvidia/model_state.py`) is rebuilt every step from
  `num_computed_tokens`, so rejected draft tokens never enter it, whatever the proposer.
- QSA, Qwen4's sparse attention, sizes its decode path from `1 + num_speculative_tokens`. Nothing in the QSA
  code is MTP-only; its architecture check applies only to an NVFP4 KV cache and to `Qwen4ExpMTP`. k=7 does
  fail, but on a ring-capacity divisibility check (`QSA ring capacity 12 must divide the attention block size
  2240`), not on the method.
- The DFlash prefix-cache corruption seen on earlier hybrid models (vllm#55600, GDN state seeded with the
  drafter's block size) is fixed in this build: `v1/worker/gpu/model_states/mamba_hybrid.py` uses
  `mamba_block_size`.

## Files

| file | what |
|---|---|
| `qwen4-dflash-taps.patch` | the two-file patch (`patch -p1 -F0` from the directory that contains `vllm/`) |
| `Dockerfile` | base image as a build arg (pinned by digest), dry-run then apply with `-F0`, parse, count markers, run `check_taps.py` |
| `check_taps.py` | 16 build-time CPU checks: interface resolution, the tap is the attention input and a copy, unflagged layers capture nothing, setter validation |
| `Dockerfile.b12x` | optional layer on top: installs the standalone `b12x` 1.5.1 package so `--moe-backend b12x` works |
| `dry_config.py` | resolves the full engine config for target plus drafter with no weights: allow-list, draft architecture, aux layer ids |

## Build and check

```bash
docker build -t vllm-openai:qwen4-dflash-taps .
docker run --rm -i --gpus all -v "$MODELS":/models \
  --entrypoint python3 vllm-openai:qwen4-dflash-taps -I - < dry_config.py    # prints DRY_CONFIG_OK
```

`kv_cache_dtype: auto` in the speculative config keeps the draft model's KV cache in BF16. RadixArk reports
that the draft fails CUDA-graph capture on a quantized KV cache.

## Rollback

The patch only changes the image. Serve with the unpatched `vllm/vllm-openai:qwen4` image and
`--speculative-config '{"method":"mtp","num_speculative_tokens":3}'` instead. No weights or configs change.
