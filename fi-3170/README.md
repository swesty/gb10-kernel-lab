# fi-3170: FlashInfer 0.7.7 on a DGX Spark (sm_121), with an RTX PRO 6000 (sm_120) control

Data and scripts behind my comments on
[flashinfer-ai/flashinfer#3170](https://github.com/flashinfer-ai/flashinfer/issues/3170) (the DGX Spark support
audit) and the issues filed from it. Measured on 2026-12-14 and 15.

| Host | GPU | Software |
|---|---|---|
| DGX Spark | GB10, sm_121, 48 SMs, 24 MB L2, driver 580.178.04 | FlashInfer 0.7.7 (PyPI, JIT only), nvidia-cutlass-dsl 4.9.0, cuDNN 9.20 + cudnn-frontend 1.35.1, torch 2.13.0+cu130, CUDA 13.0.2, Python 3.12.3 |
| workstation | RTX PRO 6000 Blackwell Workstation Edition, sm_120, 188 SMs, 128 MB L2, driver 595.104.02 | the same, from `vllm/vllm-openai:v0.30.0` with the same installs on top |

> **Correction (2026-12-16):** the two W4A16 MoE failures below (#10904, #10905) have one cause, found by rynwang on
> #10905 and fixed on main by #10554: in v0.7.7 the kernel staged a 4 KiB `lut_e4m3` table into shared memory for every
> weight layout. For `modelopt` weights that copy reads past the 2 KiB `w13_scale` (the out-of-bounds read;
> `packed_route_indices` was only the next buffer) and adds 4 KiB the shared-memory model doesn't count (the launch
> failure). The descriptions in the rows below are kept as measured but their explanations were wrong.
>
> **Correction (2026-12-15):** the sm_120 sweep `results/fi-077-sm120` is about 3.6x too high in absolute terms
> (a `torch.profiler` artifact on that machine; ratios unchanged). See [`sm120-recheck/`](sm120-recheck/). `fi_gemm_backends.py`
> here is the fixed version (no profiler before timing); the GB10 results were not affected.

Every run used a throwaway container; FlashInfer's prebuilt `flashinfer-jit-cache` / `flashinfer-cubin` from the
base image were removed so nothing came from an older AOT build. GPU clocks were not locked.

## What is here

| File | What |
|---|---|
| `fi_gemm_backends.py` | `mm_fp4` (NVFP4) and `mm_mxfp8` with every backend plus `auto`, at the dense projection shapes of Qwen3.8-Flash-Next, M in {1, 8, 32, 128, 1024, 4096}. FlashInfer's quantizers; `flashinfer.testing.bench_gpu_time` with CUPTI, cold and hot L2, median of 30. Records the list `auto`'s heuristic returned and the kernels each call launched, and checks every backend against the cutlass output |
| `summarize.py`, `policy.py` | per-case tables, and "time of the backend a policy picks / fastest backend" for candidate `auto` policies |
| `run.sh`, `run-tests.sh` | the container runners (GEMM sweep; FlashInfer's own pytest files from the v0.7.7 tag) |
| `jarvis-run.sh` | the same on the sm_120 workstation (stops and restores its serving instance) |
| `fi3170_plugin.py` | pytest plugin: traces the b12x W4A16 fused-MoE grid planner, pads its shared-memory model (fix check), stops at the first illegal memory access |
| `occupancy_probe.py` | loads a dumped cubin and asks the driver (`cuOccupancyMaxActiveBlocksPerMultiprocessor`) how many CTAs fit per SM |
| `bisect-ima.sh` | bisects which earlier test file the order-dependent illegal memory access needs |
| `junit_triage.py`, `compare_junit.py` | group pytest failures by message; compare two GPUs test by test |
| `results/` | raw output of every run (JSON, JSONL, junit XML, logs, pip freezes, host state) |
| [`pr-9457/`](pr-9457/) | #9457 tested on GB10, and the cause of b12x's large-M spread (placement) |
| [`tile-order/`](tile-order/) | b12x dense GEMM tile order on FlashInfer main, GB10 and sm_120 |
| [`sm120-recheck/`](sm120-recheck/) | the corrected sm_120 sweep |

## Results

| Run | Directory | Summary |
|---|---|---|
| GEMM, sm_121 | `results/fi-077` | `results/summary-cold.md`, `results/policy-cold-fi-077.txt` |
| GEMM, sm_120 | `results/fi-077-sm120` | `results/summary-cold-sm120.md`, `results/policy-cold-fi-077-sm120.txt` |
| GEMM, sm_121, FlashInfer 0.7.1 (same session) | `results/ctl-071` | cold times not comparable with 0.7.7 (0.7.1's L2 flush wrote a buffer, fixed by #9374); hot times agree |
| b12x MoE tests, sm_121 / sm_120 | `results/moe-*` | `compare_junit.py results/moe-perfile-077 results/moe-perfile-077-sm120` |
| W4A16 cooperative launch (`test_nvfp4_csf`, 17 tokens) | `results/coop-trace`, `coop-ir`, `coop-carveout100`, `coop-pad2048` | planner: 3 CTAs/SM, grid 144; compiled kernel: 33,088 B dynamic shared memory (model 31,040 B), driver: 2 CTAs/SM; a 100% carveout doesn't help; adding 2,048 B to the model makes all 48 cases pass |
| order-dependent illegal memory access | `results/moe-all-cold`, `e2e-cold`, `bisect-*` (`bisect-ima.log`), `memcheck-*` | needs cold caches and no single earlier file; compute-sanitizer with PyTorch caching off: 16-byte reads up to 64 B past `packed_route_indices` in `W4A16FusedMoeKernel` on sm_121 (`memcheck-ptrs`), 0 errors on sm_120 (`memcheck-ptrs-sm120`) |

## Commands

    # GEMM sweep (on the Spark; the scripts refuse to run while a serving engine is up)
    FI_VERSION=0.7.7 ./run.sh /tmp/fi3170 fi-077 --iters 30
    python3 summarize.py results/fi-077/results.json > results/summary-cold.md
    python3 policy.py results/fi-077/results.json

    # b12x MoE tests, one process per file
    PER_FILE=1 ./run-tests.sh /tmp/fi3170 moe-perfile-077 tests/experimental/b12x/moe

    # the cooperative-launch failure with the planner trace and the kernels kept
    PLUGIN=1 FI3170_TRACE_W4A16=1 CUTE_DSL_KEEP=ir,cubin CACHE_TAG=-dump ./run-tests.sh /tmp/fi3170 coop-trace \
      "tests/experimental/b12x/moe/test_nvfp4_csf.py::test_native_expert_output_and_shared_scratch_poisoned_replay"
    python3 occupancy_probe.py <dumped W4A16FusedMoe cubin> 128 33024,33088

I used an AI coding agent to write these scripts and run the experiments on my hardware; I checked the results.
Apache-2.0, like the rest of this repository.
