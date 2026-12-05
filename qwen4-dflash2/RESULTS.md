# Results

Everything here was measured on one **NVIDIA RTX PRO 6000 Blackwell (96 GB, sm_120)** with the day-0
`vllm/vllm-openai:qwen4` image (vLLM commit `f247de72ba79`, reported version `0.1.dev26393+gf247de72b`,
torch 2.14.0+cu132, flashinfer 0.7.6). Checkpoints: `RadixArk/Qwen4-35B-A3B-NVFP4` at `7d83fac3` and
`RadixArk/Qwen4-35B-A3B-Dflash2` at `cb9d9b21`. Nothing here was measured on a DGX Spark.

## Engine facts for the served recipe

With the flags in [`serve.sh`](serve.sh) (`gpu-memory-utilization 0.65`, `max-model-len 262144`):

- Model load: 24.18 GiB in 17.6 s. Ready to serve about 91 s after start.
- MoE backend: left on auto, which picked `FlashInferExperts [w=nvfp4, a=nvfp4]` for all 40 MoE layers.
- KV cache: 2,717,223 tokens, 10.37 times a full 262,144-token request. The attention block size was 2,176.
- GPU memory in use: about 64 GiB (65,660 MiB).
- The model's native context is 1,048,576 tokens. It was served at 262,144; nothing past that was tested.

## Backend and drafter comparison (one sample per arm)

Each arm was started fresh on an otherwise idle GPU with the same shape as production (util 0.65, 16 max
sequences, 8,192 batched tokens, 262,144 context, fp8 KV, prefix caching). The arms differ only in the
speculative method and the MoE backend:

- `M3`: the checkpoint's own MTP head drafting 3 tokens, on the stock image.
- `D4` / `D7`: the DFlash2 drafter at k=4 / k=7, on the patched image.
- `auto`: vLLM picks the MoE backend. `fb12x`: `--moe-backend flashinfer_b12x`. `b12x`: the standalone
  `b12x` 1.5.1 package. `marlin`: W4A16 Marlin. `fb12x-lin`: `--linear-backend flashinfer_b12x` as well.

The columns are: GSM8K accuracy on 48 questions (thinking on, T=1.0, top_p 0.95, top_k 20); decode speed and
time to first token for one request at a time (greedy, thinking off, 400 tokens); aggregate decode with 4
concurrent requests; aggregate tokens per second and acceptance length during the GSM8K run (8 concurrent);
time to first token on a 16K-token prompt; aggregate throughput at 16 concurrent requests with 8K-in/512-out
and 2K-in/1K-out; and peak GPU memory.

| arm | GSM8K | c1 tok/s | c1 TTFT | c4 agg | GSM8K agg tok/s | GSM8K AL | 16K TTFT | c16 8K/512 | c16 2K/1K | peak MiB | JSON / tool |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **D4-auto** | 46/48 | **351.0** | 44 ms | **858.5** | **1891.8** | **3.82** | 464 ms | **1103.0** | 1531.1 | 66006 | ok / ok |
| M3-auto | 46/48 | 280.2 | 49 ms | 779.7 | 1377.0 | 2.81 | 473 ms | 1091.7 | 1776.8 | 66038 | ok / ok |
| M3-b12x | 46/48 | 287.2 | 128 ms | 801.5 | 1217.5 | 2.82 | 492 ms | 1007.2 | **1881.4** | 65414 | ok / ok |
| M3-marlin | 46/48 | 286.2 | 114 ms | 797.5 | 1269.6 | 2.84 | 561 ms | 904.7 | 1655.3 | 65539 | ok / ok |
| M3-fb12x | **0/48** | (408.8) | | | (1754.7) | (2.94) | | | | 65402 | fail / fail |
| M3-fb12x-lin | **0/48** | (401.3) | | | (1787.9) | (2.98) | | | | 65401 | fail / fail |
| D7-fb12x | did not start | | | | | | | | | | |

What the table shows:

- **`flashinfer_b12x` MoE gives wrong output for this checkpoint on sm_120.** Both arms that used it answered
  every GSM8K question by echoing the prompt and then emitting newlines until the 2,048-token cap. Prompt
  top-1 agreement with M3-auto was 1,324 of 2,448 positions. Their tok/s and AL (in parentheses) measure that
  degenerate text, which is why they look fast. The standalone `b12x` 1.5.1 package (M3-b12x) is correct, so
  the fault is in flashinfer 0.7.6's `FlashInferB12xExperts` path, not in b12x as such. I did not dig further.
- **D7 failed at engine init** with `QSA ring capacity 12 must divide the attention block size 2240`. k=4
  gives a capacity of 8, which is why the D4 arms exist.
- **D4-auto beats MTP-3 at low concurrency** (351.0 vs 280.2 tok/s at c=1, AL 3.82 vs 2.81) with the same
  accuracy, and **loses at 16 concurrent long decodes** (1531.1 vs 1776.8 tok/s). My reading, not measured:
  verifying 5 tokens per request per step costs little while the GPU is waiting on memory, and costs real
  compute once 16 streams keep it busy.
- **The prefix-cache gate was inconclusive on every arm** because two cold runs of the same greedy prompt
  never matched exactly (spec decoding is not bit-deterministic), so there was no floor to judge warm hits
  against. On D4-auto a warm hit first diverged from cold at the same token as a second cold run did, which
  is what a correct restore looks like. The needle checks below cover the long-prompt case.

## Long-prompt prefix-cache check, after going live

`tests/needle.py 8000 16000 45000 120000`, each size cold (unique `cache_salt`) and then warm:

| prompt tokens | cold | warm | warm prefix-cache hit | AL |
|---|---|---|---|---|
| 8,143 | 8/8 | 8/8 | 6,528 | 3.4 to 4.2 |
| 16,144 | 8/8 | 8/8 | 15,232 | |
| 45,151 | 8/8 | 8/8 | 43,520 | |
| 120,148 | 8/8 | 8/8 | 119,680 | |

At 120K the warm answer was worded differently (`SECRET CODE 1: ...` vs `1: ...`) with all 8 codes correct.

## Stress test on the live server (2026-12-05, 14:14 to 14:37 UTC)

`tests/stress.py` ran against the serving instance while its normal (light) traffic continued. Every task
checks the content of the answer, not just an HTTP 200.

| phase | load | result |
|---|---|---|
| A: GSM8K, full test set | 1,319 questions, 16 concurrent, thinking on, T=1.0 | 1257/1319 (95.3%), 3 truncated |
| B: mixed soak, 20 min | 16 workers, 11,464 checked tasks | copy 2313/2313, JSON schema 2246/2248, tool call thinking off 2271/2278, tool call thinking on 1551/1551, GSM8K 1527/1593, 20K to 60K needles 751/753 cold and 725/728 warm |
| C: long context | 200K and 250K-token needles with 8 workers alongside | 8/8 cold and warm at both sizes; a 270,073-token request got a clean HTTP 400 |
| D: dropped streams | 3 rounds of 32 streams cut mid-answer | healthy afterwards, copy check 16/16 |

Engine: 0 HTTP errors, 0 requests finished with `error`, 0 preemptions, KV cache use at most 29%, at most 16
running (the cap) and 9 waiting. Host: no GPU Xid errors, no container restart, at most 66.2 GiB, 76 °C and
606 W. Acceptance length stayed between 3.68 and 3.87 under load.

### Token performance

From vLLM's own histograms via `tests/stress_metrics.py`. Decode tok/s per request is token-weighted
(generated tokens divided by decode time). vLLM's lowest time-per-token bucket is 10 ms, so "all > 100" means
every request was faster than 100 tok/s and the histogram cannot say more than that.

| window | requests | generated tok/s (engine) | prompt tok/s (engine) | decode tok/s per request | TTFT p50 / p95 |
|---|---|---|---|---|---|
| normal traffic, 14 h before the run (about 1 request at a time) | 52 | | | **301.6** (all > 100) | 88 / 234 ms |
| A: GSM8K, 16 concurrent, short prompts | 1,319 | **2,842** | 1,139 | 192.0 (all > 100) | 68 / 166 ms |
| B: soak, 16 concurrent with 20K to 60K prefills | 11,785 | 651 | 49,588 (46.7% prefix hits) | 55.9 (p50 63, slowest 5% 18) | 180 ms / 1.67 s |
| C: 200K/250K needles plus 8 workers | 91 | 152 | 50,290 | 34.9 | 0.56 / 6.34 s |

Long-prompt prefill, timed by the client under that load: 200,149 tokens in 6.9 s cold (29K tok/s) and 1.6 s
warm; 250,144 tokens in 10.3 s cold (24K tok/s) and 3.2 s warm. The soak's low per-request decode is the
cost of interleaving long prefills (8,192-token chunks) with 16 decoding streams. With short prompts at the
same concurrency each stream still decoded at 192 tok/s.

### Findings about the model, not the engine

- **With thinking off, 7 of 2,278 tool calls (0.3%)** came back as invented prose ("The current weather in
  Osaka is 28°C") instead of a call. With thinking on, 1551/1551 were calls.
- **One 20K needle prompt** (codes `P2624 N6783 C8666 F9760`) was sometimes answered as `P2: 624 ...`. It
  failed the same way cold and warm, so it is not a prefix-cache fault, and it never happened on the other
  needles.
- The 2 JSON misses took the person's age from the digits in their email address, which is partly the
  test's fault.
- A test-design trap: the model refuses to copy dash-grouped random strings (`xxxxx-xxxxx-...`), treating them
  as licence keys. The copy check uses plain words for that reason.
