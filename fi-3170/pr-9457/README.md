# flashinfer#9457 on a DGX Spark: untuned `mm_fp4` auto before and after

Requested by YaoleWu in [flashinfer#3170](https://github.com/flashinfer-ai/flashinfer/issues/3170#issuecomment-7741685720)
after he reopened [#9457](https://github.com/flashinfer-ai/flashinfer/pull/9457) (b12x first in `auto` for NVFP4 on
SM121). Measured 2026-12-15 on a DGX Spark (GB10, sm_121, driver 580.178.04), torch 2.13.0+cu130, CUDA 13.0.2,
nvidia-cutlass-dsl 4.9.0, cuDNN 9.20 + cudnn-frontend 1.35.1.

Builds, each from source with submodules (JIT) in a fresh container: base `395df1e2b`, `2bfec9d93df` (the commit
asked for) and `5a7d5b16d9c` (the PR head when tested). `run-9457.sh` interleaves them over three repeats; each run
is `fi_gemm_backends.py --recipes nvfp4 --shapes ba,out --ms 8,4096 --iters 50` (from `../`): every backend plus
untuned `auto`, cold L2 (`bench_gpu_time`, CUPTI), the list `auto`'s heuristic returned, the kernels launched, and
the difference against the cutlass output.

| File | What |
|---|---|
| `prepare-src.sh`, `run.sh`, `run-9457.sh` | check out the commits, install a source tree in a container, run the sweep |
| `summarize_9457.py` | `results/summary.md`: per build and shape, what `auto` ran, cold median and range, diff vs cutlass |
| `clock-probe.sh`, `clock_windows.py` | SM clock and power sampled every 200 ms during b12x / cuDNN / b12x runs |
| `results/r1..r3-<sha>/` | the interleaved runs; `r4-*` (base, b12x and cuDNN after an idle pause), `r5-*` + `clock-*` (clock sampling) |

Result: with the change, `auto` returns `[b12x, cudnn, cutlass]` and launches b12x at both shapes (base: cuDNN);
output bit-identical to cutlass. (8, 96, 2560): 12.3 to 5.9 us. (4096, 2560, 6144): cuDNN 365 to 371 us in every
run, b12x 398 to 485 us over 13 explicit calls (median 422), on all three builds alike; cause still being
investigated.
