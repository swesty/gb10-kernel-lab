# sm_120 recheck: FlashInfer 0.7.7 sweep without the profiler artifact

The RTX PRO 6000 (sm_120) sweep in `../results/fi-077-sm120` is wrong in absolute terms. The harness recorded kernel
names with `torch.profiler` before timing each case, and on that machine (x86, driver 595.104.02) any `torch.profiler`
session earlier in the process inflated every later cold-L2 `bench_gpu_time` (CUPTI) time about 4x. Hot-L2 times and
the DGX Spark were not affected. Only the first case of each run, timed before any profiler session, was sane
(`recheck-077`, which still had the profiler, shows the same pattern).

| File | What |
|---|---|
| `diag_timing.py`, `diag-sm120/` | the same kernels timed five ways in a fresh process (no profiler): physical numbers |
| `fi_gemm_backends.py` | the fixed harness: no profiler before or between timings; kernel names only with `--kernel-names`, in a final pass (also copied over `../fi_gemm_backends.py`) |
| `recheck2-077/` | FlashInfer 0.7.7 from PyPI, every backend, same shapes and M as the original sweep, fixed harness |
| `policy-recheck2-077.txt` | the `auto` policy comparison from it |
| `recheck-077/` | the same sweep with the profiler still in place, showing the artifact |

Every sm_120 ratio and conclusion posted on flashinfer#10906 and #3170 holds within 0.01; the absolute sm_120
microseconds in #10906's table were about 3.6x too high (corrected on the issue).
