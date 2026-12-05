# qwen4-dflash2: Qwen4-35B-A3B with the DFlash2 drafter in vLLM

This folder is a small vLLM patch, a serving recipe and a set of test scripts for running
**Qwen4-35B-A3B NVFP4** with RadixArk's **DFlash2** speculative-decoding drafter in vLLM. It is a separate
project from the rest of this repository: the work was done on an **NVIDIA RTX PRO 6000 Blackwell
(96 GB, sm_120)**, not on a DGX Spark. [`PORTING-DGX-SPARK.md`](PORTING-DGX-SPARK.md) covers what it should
take to run the same thing on a Spark (GB10, sm_121). None of it has been run on a Spark yet.

## Why a patch was needed

Speculative decoding has a small "draft" model guess the next few tokens, and the large "target" model check
all of them in one forward pass. Accepted guesses are free tokens. DFlash2 drafters are trained to read hidden
states from several of the target's layers (the "aux hidden-state taps"), not just the final one.

When Qwen4 came out, the only vLLM build that could load it was the day-0 `vllm/vllm-openai:qwen4` image. It
serves Qwen4 with its built-in MTP head (multi-token prediction, a drafter that ships inside the checkpoint),
but it could not drive the RadixArk DFlash2 drafter, which RadixArk published for SGLang only. Two things
blocked it:

1. Qwen4's decoder in vLLM collected no aux hidden states. The generic EAGLE3 capture would also have been
   wrong for this model, because Qwen4 keeps four residual streams (hyper-connections) and the drafter was
   trained on the read-out that enters each layer's attention, not on `hidden + residual`.
2. vLLM's Qwen4 config check only allowed the `mtp`, `ngram` and `ngram_gpu` speculative methods.

The patch in [`overlay/`](overlay/) adds the taps at layers 20, 24, 28, 32 and 36, matching what SGLang PR
#55182 captures (the build RadixArk trained against), and adds `dflash` to the allow-list. It touches two
files and changes nothing when no DFlash or EAGLE3 drafter is configured. [`overlay/README.md`](overlay/README.md)
explains why those layers and that tensor are the right ones.

## Results, in short

All on one RTX PRO 6000 Blackwell, `gpu-memory-utilization 0.65`, 262,144-token context, fp8 KV cache, prefix
caching on. Full tables and conditions are in [`RESULTS.md`](RESULTS.md).

| | MTP-3 (stock image) | DFlash2 k=4 (this patch) |
|---|---|---|
| Decode, one request, thinking off | 280.2 tok/s | **351.0 tok/s** |
| Acceptance length on GSM8K | 2.81 | **3.82** |
| GSM8K, 48 questions | 46/48 | 46/48 |
| 16 requests, 2K prompt / 1K output | **1776.8 tok/s** | 1531.1 tok/s |

Acceptance length (AL) is 1 + accepted draft tokens per verify step, so 3.82 means each target forward pass
produced 3.82 tokens on average. DFlash2 wins at low concurrency and loses at 16 concurrent long decodes,
where the extra verify work stops being free. I picked it because the box it runs on almost never sees more
than one request at a time.

After it went into service, a 23-minute stress run against the live server passed: the full GSM8K test set
scored 1257/1319, a 20-minute mixed soak checked 11,464 answers with 0 HTTP errors and 0 preemptions,
200K and 250K-token needle prompts came back 8/8 cold and warm, and an over-limit request got a clean
HTTP 400.

## What is here

| Path | Contents |
|---|---|
| [`overlay/`](overlay/) | `Dockerfile` that applies `qwen4-dflash-taps.patch` to a vLLM image, an optional `Dockerfile.b12x` that adds the b12x MoE kernels, `check_taps.py` (16 CPU checks run at build time), `dry_config.py` (resolves the full engine config with no weights), and a README with the reasoning behind the patch |
| [`serve.sh`](serve.sh) | The exact production flags as a `docker run` |
| [`tests/qwen4_bench.py`](tests/qwen4_bench.py) | Decode speed at 1 and 4 concurrent requests, GSM8K (48 questions) with acceptance length, JSON mode, a tool call, prompt logprobs |
| [`tests/gate_check.py`](tests/gate_check.py) | Prefix-cache correctness: cold vs warm and multi-turn partial hits against a cold/cold determinism floor |
| [`tests/needle.py`](tests/needle.py) | Plants 8 codes in a long prompt and asks for them cold (unique `cache_salt`) and warm |
| [`tests/stress.py`](tests/stress.py) | Full GSM8K at 16 concurrent requests, a mixed soak where every answer is checked, 200K/250K needles, an over-limit request, dropped streams |
| [`tests/stress_metrics.py`](tests/stress_metrics.py) | Per-request TTFT and decode speed for each stress phase, from vLLM's histograms in Prometheus |
| [`tests/fetch_gsm8k.sh`](tests/fetch_gsm8k.sh) | Downloads the GSM8K test set (MIT) and checks its hash; the scripts above need it |
| [`RESULTS.md`](RESULTS.md) | Every number, with conditions |
| [`PORTING-DGX-SPARK.md`](PORTING-DGX-SPARK.md) | How to try this on a DGX Spark, which kernels will run there, how to use the rest of this repository (and the sparkforge kernel-planning skill) to speed them up, what porting to the sparkforge engine would take, and what is still unknown |

## Quick start (x86 + Blackwell RTX)

```bash
# 1. Weights (about 25 GB). These are the revisions that were tested.
hf download RadixArk/Qwen4-35B-A3B-NVFP4  --revision 7d83fac3c8f038eebf69d6373e332853fb5001a7 --local-dir "$MODELS/Qwen4-35B-A3B-NVFP4"
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --revision cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7 --local-dir "$MODELS/Qwen4-35B-A3B-Dflash2"

# 2. Image: the Dockerfile fails the build if the patch does not apply exactly or a check fails.
docker build -t vllm-openai:qwen4-dflash-taps overlay/
docker run --rm -i --gpus all -v "$MODELS":/models --entrypoint python3 \
  vllm-openai:qwen4-dflash-taps -I - < overlay/dry_config.py          # prints DRY_CONFIG_OK

# 3. Serve (ready in about 90 s), then check it.
MODELS=$MODELS ./serve.sh
tests/fetch_gsm8k.sh
python3 tests/qwen4_bench.py dflash2 8000 out/bench   # out/bench/summary.json: gsm8k.correct, gsm8k.acceptance_length
python3 tests/needle.py 8000 45000 120000
```

The engine log should show `FlashInferExperts` for the MoE layers. Do not set `--moe-backend flashinfer_b12x`
on this checkpoint: on sm_120 it answered 0/48 GSM8K questions (the prompt echoed back, then newlines) while
reporting faster decode than anything else. More on that in [`RESULTS.md`](RESULTS.md).

`gate_check.py` needs two more things: start the server with `DOCKER_EXTRA="-e VLLM_SERVER_DEV_MODE=1"` (for
`POST /reset_prefix_cache`) and `EXTRA="--enable-prompt-tokens-details"` (so the response reports cached tokens).
Every test script reads an optional `VLLM_API_KEY`.

## Known limits

- **k=7 does not start** on this model: `QSA ring capacity 12 must divide the attention block size 2240`. k=4
  gives a capacity of 8 and works. RadixArk's own numbers (AL about 5.5 on GSM8K) are at k=7 in SGLang.
- **With thinking off, 7 of 2,278 tool calls (0.3%)** came back as invented prose instead of a call. With
  thinking on, 1551/1551 were calls.
- The drafter is text-only. Image requests work but draft from the text alone.
- The day-0 image's vLLM commit (`f247de72ba79`) is not on public GitHub. The patch also applies with strict
  matching to vLLM `main` as of 2026-12-05.

## How this was done

I did this work with an LLM coding agent (Claude Code) doing most of the patching, harness code and
measurement runs, with me reviewing the results and making the calls on what went into service.

## Credits

- [RadixArk](https://huggingface.co/RadixArk) for the NVFP4 checkpoint and the DFlash2 drafter.
- SGLang PR #55182, whose tap placement this patch reproduces.
- The [vLLM](https://github.com/vllm-project/vllm) project. The patch modifies two vLLM files (Apache-2.0).
- [eugr/spark-vllm-docker](https://github.com/eugr/spark-vllm-docker), referenced in the porting guide.
