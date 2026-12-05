# Porting qwen4-dflash2 to a DGX Spark

Nothing in this folder has been run on a DGX Spark. This guide is what I expect it to take, based on the
RTX PRO 6000 results, what I checked about the images on 2026-12-05, and earlier Spark work in this repository.
Each step says which parts are checked and which are my inference.

## What changes between the two machines

| | RTX PRO 6000 Blackwell (tested) | DGX Spark (target) |
|---|---|---|
| GPU architecture | sm_120 | sm_121 (GB10) |
| CPU architecture | x86_64 | aarch64 |
| Memory | 96 GB GDDR7, GPU only | 128 GB LPDDR5X, shared by CPU and GPU |
| Memory bandwidth | about 1.8 TB/s (spec) | 273 GB/s (spec), about 238 GB/s achievable as measured in [`../REPORT.md`](../REPORT.md) |

The serving flags are hardware-neutral. The image is not, and neither is the MoE backend choice.

## Memory: it fits, with room for the full context

The NVFP4 weights loaded as 24.18 GiB on the RTX PRO 6000. At `gpu-memory-utilization 0.65` of 96 GB the
KV cache held 2,717,223 tokens. Working backwards from that, which is my estimate and not a measurement, the
fp8 KV cache costs roughly 13 KB per token, so a single 1,048,576-token request needs about 13 GiB of KV.
A Spark can therefore serve the model's full native context (`MAX_LEN=1048576`), which the 96 GB card only
avoided because it shares the GPU with another model.

On a Spark `gpu-memory-utilization` is a fraction of the shared 128 GB, and the OS, page cache and anything
else running come out of the same pool. eugr's Qwen4 recipe for the Spark uses 0.8. I would start at 0.6 and
raise it once the server is stable.

## Which kernels will run

Qwen4-35B-A3B is the same architecture as Qwen3.8-Flash-Next, the model the rest of this repository profiled
and sped up on a Spark. vLLM serves both with the same `qwen4_exp` model code; the Qwen4 checkpoint just
registers under a different class name (`Qwen4MoeForConditionalGeneration`). The configs differ only in size:

| | Qwen4-35B-A3B | Qwen3.8-Flash-Next ([`../REPORT.md`](../REPORT.md) §3) |
|---|---|---|
| Layers | 40: 30 Gated DeltaNet (GDN, linear attention) + 10 QSA full attention | 48: 36 GDN + 12 QSA |
| Hidden size | 2,048 | 2,560 |
| Query / KV heads, head dim | 16 / 2, 256 | 24 / 2, 256 |
| QSA indexer | budget 2,048, compress ratio 4, 4 heads | identical |
| HyperConnection | 4 streams, low-rank 256 | 4 streams, low-rank 320 |
| MoE | 256 experts, top-8, width 512, shared expert 512 | 512 experts, top-10, width 640, shared expert 640 |
| PLE n-gram embedding | yes (n-gram size 3) | yes (n-gram size 3, NVFP4 table) |

Which kernels run these layers depends on the image, and "b12x" means two different things, so it is worth
being precise.

- **Mainline vLLM kernels** (Path A, and eugr's `vllm-node` in Path B). On the RTX PRO 6000, auto picked
  FlashInfer's CUTLASS NVFP4 MoE (`FlashInferExperts`), and QSA decodes through FlashInfer. Anything compiled
  ahead of time is subject to the `TORCH_CUDA_ARCH_LIST` question under Path A. Triton kernels compile at
  runtime for the GPU they find, so they are not.
- **The standalone b12x package** ([b12x](https://github.com/lukealonso/b12x), CuTe DSL kernels written for
  SM12x). Installed into the day-0 image (`overlay/Dockerfile.b12x`), it adds `--moe-backend b12x`. On the
  RTX PRO 6000 with MTP-3 it was correct (46/48) and roughly level with the default at one request (287.2 vs
  280.2 tok/s) but slower to first token (128 vs 49 ms). The MTP head's experts are BF16 and have no b12x
  kernel, so that arm needed a draft-side MoE override. The DFlash2 drafter is a small dense model, so I
  expect no override is needed with it (not tested).
- **FlashInfer's in-tree port, `--moe-backend flashinfer_b12x`.** This is the one that produced garbage on the
  RTX PRO 6000 (0/48). It is a different code path from the standalone package.
- **The b12x lane** (the `eugr/spark-vllm-b12x` image from
  [spark-vllm-docker](https://github.com/eugr/spark-vllm-docker), a vLLM fork). It
  routes MoE, dense GEMMs, QSA attention and scoring, GDN and the HyperConnection combine-norm through b12x.
  This is the stack the rest of this repository profiled and improved on GB10.

b12x kernels are JIT-compiled for the GPU they run on (`sm_121a` on a Spark) and autotuned on first start, so
they avoid Path A's arch-list question entirely. That, plus the fact that they were already profiled on
GB10 for this architecture, makes me expect (not measured) that **the b12x lane is the fastest way to run
this model on a Spark, and `--moe-backend b12x` on Path A the easiest way to get part of that.** Three
things stand between the b12x lane and DFlash2, none of them checked yet:

1. The fork must register the Qwen4 checkpoint, which eugr's `mods/qwen4` does for `vllm-node`. Whether it
   applies to the b12x image is unknown.
2. The fork's vLLM (`0.1.dev21553` in this repository's work) is older than the day-0 build
   (`0.1.dev26393`), and its `qwen4_exp` code has b12x-specific changes. `qwen4-dflash-taps.patch` may need a
   small rebase there.
3. This repository's own [`../recipe/`](../recipe/) mod is checksum-gated to the Flash-Next image and will
   refuse to install on anything else. Its changes would have to be re-applied, not copied.

## Step 1: pick a base image

There are three ways to get a Qwen4-capable vLLM on aarch64. Try them in this order.

### Path A: the official arm64 day-0 image (try first)

Checked: the `vllm/vllm-openai:qwen4` tag is multi-arch. Its arm64 image
(`sha256:d835af2c76ac370346ada7d8e8e61152fbf0a401b03f7732be3039fb49951d67`) and the amd64 image that was tested
(`sha256:5db74326...`) were built 53 seconds apart from the **same vLLM commit** (`f247de72ba79`), with the
same CUDA 13.2.1, so the patch should apply to it byte for byte. The Dockerfile takes the base as a build arg:

```bash
docker build \
  --build-arg BASE=vllm/vllm-openai@sha256:d835af2c76ac370346ada7d8e8e61152fbf0a401b03f7732be3039fb49951d67 \
  -t vllm-openai:qwen4-dflash-taps overlay/
```

To try b12x's MoE kernels on top, also build `overlay/Dockerfile.b12x` and serve with
`EXTRA="--moe-backend b12x"` (see "Which kernels will run" above).

The open question is the GPU code. Both images were built with `TORCH_CUDA_ARCH_LIST="7.5 8.0 8.6 8.9 9.0
10.0 11.0 12.0"`, which has no 12.1. Ordinary sm_120 machine code runs on sm_121, because CUDA binaries run on
later minor revisions of the same major architecture. Architecture-specific targets (`sm_120a`), which FP4
tensor-core kernels need, do not carry forward that way. Whether vLLM's and FlashInfer's NVFP4 kernels in this
image were built as `sm_120a` only, or also as family code that runs on sm_121, is something I have not
checked. If they are `sm_120a` only, expect the failure at the first NVFP4 GEMM or MoE call, during the
CUDA-graph warm-up, as a "no kernel image is available" error or a crash. Earlier Spark work hit exactly this
kind of trap: a published DFlash2 recipe pinned a cu129 nightly whose FP4 kernels die on GB10 even though the
arch list looked fine.

Also check that the Spark's driver supports CUDA 13.2 (`nvidia-smi` prints the highest CUDA version the driver
supports).

### Path B: eugr's spark-vllm-docker image plus the patch

Checked: [eugr/spark-vllm-docker](https://github.com/eugr/spark-vllm-docker) already serves Qwen4 on a single
Spark. Its `recipes/qwen4-35b-nvfp4.yaml` runs the `vllm-node` image with a `mods/qwen4` runtime mod and the MTP
head (`num_speculative_tokens: 3`), with the `local-inference-lab/Qwen4-35B-A3B-NVFP4` checkpoint. That image is
built for GB10, so it avoids Path A's kernel question.

Also checked: on 2026-12-05 `qwen4-dflash-taps.patch` applied cleanly, with strict matching (`patch -p1 -F0`),
to the two files it touches on vLLM `main` (`vllm/models/qwen4_exp/nvidia/model.py` and
`vllm/model_executor/models/config.py`). Not checked: the exact vLLM revision inside `vllm-node`, and whether
the patch still applies after eugr's `mods/qwen4`, which also edits `model_executor/models/config.py`. Apply
eugr's mod first and ours second. If ours then fails, the conflict will almost certainly be the one-line
allow-list hunk, which is easy to redo by hand: add `"dflash"` next to `"ngram_gpu"`.

To package the patch, either build an image `FROM` the `vllm-node` image with the Dockerfile in `overlay/`
(it finds vLLM's install directory itself), or turn it into a spark-vllm-docker mod the way
[`../recipe/`](../recipe/) packages this repository's other changes.

The drafter was trained against the base model `Qwen/Qwen4-35B-A3B`, so it should work on top of either NVFP4
quantization. Whether acceptance length is the same on the `local-inference-lab` checkpoint as on RadixArk's
is unknown. Using the RadixArk checkpoint with eugr's image keeps the comparison clean.

### Path C: build vLLM from source

The day-0 commit `f247de72ba79` is not on public GitHub, so a source build means vLLM `main`, which the patch
applies to (above). Build it for CUDA 13 with `TORCH_CUDA_ARCH_LIST="12.1a"`, or reuse eugr's build scripts,
which already handle GB10. Do not build on a cu129 toolchain, for the FP4 reason under Path A.

## Step 2: check the image before loading weights

Both of these take seconds and need no GPU memory:

1. The build itself runs `check_taps.py` (16 checks). A failed build means the patch did not land.
2. `dry_config.py` resolves the engine config for target plus drafter and must print `DRY_CONFIG_OK` with
   aux layer ids `(20, 24, 28, 32, 36)`:

```bash
docker run --rm -i --gpus all -v "$MODELS":/models --entrypoint python3 \
  vllm-openai:qwen4-dflash-taps -I - < overlay/dry_config.py
```

## Step 3: serve

```bash
MODELS=$MODELS GPU_UTIL=0.6 ./serve.sh                       # MAX_LEN=1048576 for the full context
```

Two things to look for in the log:

- **Which MoE backend auto picked.** On sm_120 it was `FlashInferExperts`. It may differ on sm_121. Write it
  down, because the next step decides whether it is correct.
- **The attention block size.** It was 2,176 on the RTX PRO 6000, and k=7 failed because QSA's ring capacity
  must divide it. If the Spark reports a different block size, k=7 might start there, but try k=4 first.

## Step 4: check correctness before trusting any speed number

The `flashinfer_b12x` result in [`RESULTS.md`](RESULTS.md) is the reason for this order: a broken MoE backend
answered 0/48 GSM8K questions while reporting the fastest decode in the table. A tok/s number means nothing
until the answers are right.

```bash
tests/fetch_gsm8k.sh
python3 tests/qwen4_bench.py spark 8000 out/bench
python3 tests/needle.py 8000 45000 120000
```

| what you see in `out/bench/summary.json` | what it means |
|---|---|
| `gsm8k.correct` around 44 to 47 of 48, `acceptance_length` around 3.5 to 4 | working; the RTX PRO 6000 got 46/48 and 3.82 |
| `gsm8k.correct` near 0, answers echo the prompt | broken MoE kernels; try another `--moe-backend`: `b12x` (with `overlay/Dockerfile.b12x`) or `marlin`, both correct on sm_120 |
| accuracy fine but `acceptance_length` near 1 | the drafter is not getting the right taps; check the patch landed and the aux ids |
| accuracy fine, AL between 1.5 and 3 | partial mismatch, likely numerical differences in the HC read-out on this build |

`needle.py` must show 8/8 cold and 8/8 warm at every size. A warm miss, or a degenerate warm answer, means
the prefix-cache restore is broken on this build. Turn off `--enable-prefix-caching` until that is fixed.

Then run the stress test: `python3 tests/stress.py out/stress`. It takes about 25 minutes at the default
settings. Use `--soak-s 300 --gsm8k-n 320` for a shorter pass. If you serve more than 262,144 tokens of context,
change the over-limit request size in phase C, which expects a refusal at 270K.

## What speed to expect

These are estimates from bandwidth, not measurements. Decode on this model is limited by memory bandwidth:
each step reads the roughly 3B active parameters plus the KV cache. The Spark has about 6.5 times less
bandwidth than the RTX PRO 6000, so 351 tok/s for one request scales to something like **40 to 60 tok/s**.
It may come in lower, because verifying 4 drafted tokens touches more experts than a single token does.
Speculative decoding should help more, in relative terms, on the Spark than on the RTX card, because the
Spark spends a larger share of each step waiting on memory.

Prefill depends on compute rather than bandwidth, and GB10 has much less of it. A 250K-token cold prefill that
took 10.3 s on the RTX PRO 6000 might take 30 to 60 s on a Spark.

If MTP-3 (eugr's stock recipe) is faster than DFlash2 on the Spark at one request, that would mean the verify
cost outweighs the extra accepted tokens there. Path B gives you both on the same image, so it is a direct
comparison.

## Improving the Spark kernels with this repository's tools

Once the model runs correctly, the rest of this repository is a worked method for making it faster on GB10.
The method is [`../REPORT.md`](../REPORT.md) §4 (the triage flow, with the tool used at each step), and the
tools are in [`../scripts/`](../scripts/) and [`../harness/`](../harness/).

The agent-facing part lives in my other repository, [sparkforge](https://github.com/swesty/sparkforge) (see
"The sparkforge route" below):

- **The `gb10-kernel-planning` skill** ([`.agents/skills/gb10-kernel-planning/SKILL.md`](https://github.com/swesty/sparkforge/blob/main/.agents/skills/gb10-kernel-planning/SKILL.md)).
  Before a kernel is designed or sized, it makes the agent list every claim the plan rests on, label each one
  measured, published, read in code or unverified, and name an experiment for each unverified one.
- **The knowledge pack it reads** ([`knowledge/`](https://github.com/swesty/sparkforge/tree/main/knowledge)).
  `gb10.md` holds the measured hardware limits, and `playbooks/` has one page per kernel class (GEMV at one
  token, GEMV at 2 to 5 rows for speculative verify, grouped MoE GEMV, GDN recurrence, QSA attention,
  HyperConnection, sampler) with what was tried on GB10 and what it measured.

Both are written for Qwen3.8-Flash-Next, which shares every kernel class with Qwen4.

I ran the original investigation with an LLM agent driving this loop. The quickest way to start one is to
give it §4 and §14 of the report, the sparkforge skill and the playbook for the kernel in question, the
harness for that kernel, and this guide. The short version:

1. **Measure the ceilings before anything else.** `mma_peak.cu` gives the tensor-core peak and `bw.py` the
   achievable bandwidth. GB10's are already in the report: BF16 124, FP8 249 and NVFP4 498 TFLOPS with
   `mma.sync`, and 236 to 238 GB/s of the 273 GB/s spec. Every later decision is sized against these numbers,
   not against a spec sheet.
2. **Find where the time goes on the real engine.** Capture one prefill with Nsight Systems
   (`prefill-window.sh`, `capture_current.sh`), export it to SQLite, and break it down by kernel category with
   `cats.py`, `attrib.py`, `elem.py` and `dense_list.py`. Run `gaps.py` on the same trace: kernel-time tables
   cannot show the GPU sitting idle, and on Flash-Next that idle time (synchronous PLE disk reads) was worth
   10% of time to first token (§13.17).
3. **Ask whether each large kernel is already at a hardware limit.** Nsight Systems GPU metric sampling with
   a custom L2 metric set (§7) works on the live engine without replay. On Flash-Next the big decode kernels
   sat at 73 to 79% of bandwidth, so decode had little headroom, and I expect the same here.
4. **Explain the kernels that are not at a limit.** Nsight Compute crashed the live engine (§8.1), so profile a
   side engine with a few layers instead. `ncu_stalls.py`, `sass_hot.py`, `sass_map.py` and `pm_timeline.py`
   summarise the reports.
5. **Reproduce the kernel in a standalone harness at live shapes**, with an FP32 reference: the attention
   harness in `harness/attention/`, and `moe_harness.py`, `dense_gemm_harness.py`, `mtp_gemm_harness.py` and
   the `hc_*_bench.py` scripts. They are written for Flash-Next's shapes, so the first change is the shape
   table: hidden 2,048, 256 experts top-8 at width 512, HyperConnection low-rank 256, 16 query heads.
6. **Fix one cause at a time and prove equivalence on the real engine.** `lp_check.py` and `lp_compare.py`
   compare teacher-forced log-probabilities against the engine's own run-to-run noise floor, and
   `tests/qwen4_bench.py` in this folder adds GSM8K accuracy and acceptance length. Put each change behind an
   environment switch, the way [`../recipe/`](../recipe/) packages its 13 files.

Where I would look first, given what carried over from Flash-Next (§13.21 sorts its fixes into bugs and
tuning choices by re-running them on an RTX PRO 6000):

- **The attention fixes (§9)** are a bank-conflict bug and a pipelining change in b12x's QSA
  selected-position attention. The head dim is the same (256) and the QSA budget is identical, but the GQA
  group is 8 query heads per KV head instead of 12, so re-run the attention harness at the new shape before
  assuming the 1.9× carries over.
- **The HyperConnection fusions (§13.4) and the GDN identity fast path (§13.6)** target the same layer types,
  at low-rank 256 instead of 320. Re-measure them.
- **The PLE prefetch (§13.17)** depends on whether this checkpoint's n-gram table is read from disk during
  prefill, as Flash-Next's 28.9 GB table is. `gaps.py` on one trace answers that.
- **The MTP feedback GEMM fix (§13.15) does not apply** when DFlash2 replaces the MTP head.
- **Dense-GEMM tile choices (§13.16)** are tuning, and the shapes change with the hidden size, so they need a
  fresh sweep (`dense_gemm_run_sweeps.sh`).

Some of the report's lessons (§14) save a day each on a Spark: exhaustive b12x autotuning ran the host out of
memory because the GPU and every process share the same 128 GB; Nsight Compute kernel replay cannot profile
the full model for the same reason; and with chunked prefill every per-layer cost repeats once per chunk, so
multiply before sizing a change.

## The sparkforge route

Everything above runs Qwen4 inside vLLM. [sparkforge](https://github.com/swesty/sparkforge) is a different
approach: a Rust engine for one GB10 that reads a model's `config.json`, plans every kernel for those exact
shapes, and generates CUDA with the dimensions fixed at compile time. It was built for Qwen3.8-Flash-Next,
handles single-request decode only (no prefill GEMMs for this model family yet), and uses MTP for speculative
decoding, so the DFlash2 work in this folder does not apply to it. Its kernel history is in
[`docs/kernels.md`](https://github.com/swesty/sparkforge/blob/main/docs/kernels.md).

On 2026-12-05 I ran its CPU-only planning commands (`sparkforge gaps`, `plan` and `emit`, sparkforge `main`
at `b9261fc`) on the real Qwen4-35B-A3B configs. No GPU was involved, so everything below is the planner's
view, not a measurement.

**As shipped, it refuses the config, for two reasons.** Qwen4 configs name the family `qwen4_moe`, and
sparkforge accepts only `qwen4_exp` (Flash-Next's name for the same architecture), so it never reaches the
parser that knows the layers. Both Qwen4 checkpoints also store the PLE n-gram table as FP8, a format
sparkforge's loader does not support (Flash-Next's table is NVFP4). The table is gathered a few rows per
token, so it costs almost no bandwidth, but it needs an FP8 gather.

**With those two bypassed** (family relabelled, PLE marked NVFP4, as a what-if, not a working config), it
plans:

| | Flash-Next | Qwen4, `local-inference-lab` checkpoint | Qwen4, `RadixArk` checkpoint |
|---|---|---|---|
| What is quantized | MXFP8 dense layers, NVFP4 experts | MXFP8 GDN and QSA projections, NVFP4 experts | NVFP4 experts only; the other 248 modules are BF16 |
| Decode kernels generated / planned only | 28 / 1 | 26 / 10 | fewer generated: the MXFP8 GEMVs do not apply |
| Weights read per decoded token | 7.39 GB | 4.13 GB | 5.37 GB |
| Planner's ceiling at 235 GB/s, no speculative decoding | 31.8 tok/s | 56.9 tok/s | 43.7 tok/s |

For the `local-inference-lab` checkpoint, 23 of Flash-Next's kernels are generated unchanged at Qwen4's
shapes: the NVFP4 expert GEMVs, the MoE router, the GDN and QSA output projections, the HyperConnection
kernels, the QSA indexer, attention and RoPE kernels, the PLE projections, `lm_head` and the samplers.

The 10 that are only planned come from one cause. sparkforge's biggest fusions (the GDN input projection
with its conv1d epilogue, the fused QSA input projection, and the MoE kernels that run routed and shared
experts in one launch) need every member of the fusion in the same format. In both Qwen4 checkpoints a few
of those members are BF16 where Flash-Next has MXFP8 (GDN `in_proj_a`/`in_proj_b`, the QSA index projection
and the shared experts), so the planner splits the fusions and asks for standalone kernels that do not exist
yet. `gdn_recurrence` also drops to planned-only; I did not check why.

So a sparkforge port is three pieces of work, none of them a new kind of kernel:

1. Accept `qwen4_moe` as another name for the `qwen4_exp` architecture.
2. Add an FP8 variant of the PLE n-gram gather.
3. Either generate mixed-format versions of the three fusions, or re-quantize the few BF16 members to MXFP8
   so the existing fusions apply.

Start from the `local-inference-lab/Qwen4-35B-A3B-NVFP4` checkpoint (the one eugr's recipe uses). It needs
the least of item 3 and reads 23% fewer bytes per token than RadixArk's. The DFlash2 drafter was trained
against the base model, not either quantization, so whether its acceptance length holds on this checkpoint
under vLLM is a separate, untested question.

To reproduce the planner's view, run `sparkforge gaps <config.json>` on the checkpoint's config; once the two
blockers are fixed, `sparkforge emit <config.json> --out <dir>` writes the kernels and a `manifest.json` whose
`status` field says which are `generated` and which are only `planned`.

## Known limits that carry over

- k=7 does not start on this model in vLLM (QSA ring capacity). RadixArk's AL of about 5.5 is at k=7 in SGLang.
- With thinking off, about 0.3% of tool calls come back as prose. Leave thinking on for tool-heavy work.
- The drafter is text-only, so image requests draft from the text alone.
