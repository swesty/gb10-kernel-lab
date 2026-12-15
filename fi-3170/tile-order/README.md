# b12x dense GEMM tile order on FlashInfer main: DGX Spark (sm_121) and RTX PRO 6000 (sm_120)

`Sm120B12xBlockScaledDenseGemmKernel._compute_grid` (`flashinfer/gemm/kernels/dense_blockscaled_gemm_sm120_b12x.py`,
used by `mm_fp4` and `mm_mxfp8` with `backend="b12x"`) always walks its persistent tiles along M, so A is re-read
once per column of N tiles. Measured on FlashInfer main `578472bf4` built from source with `raster_patch.py`, an
experiment switch (`FI3170_RASTER_N=1` walks along N; split-K untouched). Supersedes `../../upstream/b12x-03-dense-gemm-raster.md`.

| File | What |
|---|---|
| `raster_patch.py`, `prepare-src.sh` | the switch and the source checkouts |
| `run.sh`, `run-1265.sh`, `jarvis-run.sh` | container runner; placement timing, placement Nsight Compute and sweep; the sm_120 driver |
| `placement_probe.py`, `ncu_placement.py` | one process, 10 copies of the operands at different addresses: per-copy time, or per-copy Nsight Compute (DRAM bytes from `lts__d_sectors_fill_sysmem` x 32 B, SM clock) |
| `sweep_1265.py` | per case b12x along M against along N, cuDNN, and the rule "along N iff M > N" |
| `diag_timing.py` | cold-L2 timing cross-check (see `../sm120-recheck`) |
| `results/` | GB10: `smoke-*`, `place-time-*`, `place-ncu-*` (with `.ncu-rep`), `sweep-r1/r2-rn0/1`, `sweep-summary.md`, `diag-gb10` |
| `results-sm120/` | sm_120: `recheck2-sweep-rn0/1`, `sweep-summary-recheck2.md` (fixed harness) |

GB10, (4096, 2560, 6144): NVFP4 394 to 451 us per copy (along M) against 350 to 367 (along N), DRAM read 29 to 49 MB
against 23 to 24 MB; MXFP8 1,309 to 1,482 against 849 to 873 us, 240 to 284 MB against 68 to 124 MB. Along N
everywhere loses up to 5.4x on N = 16384; the rule "along N iff M > N" gives, per case against today, 0.87 to 1.05
(NVFP4) and 0.66 to 1.00 (MXFP8) on GB10 and 0.95 to 1.03 on sm_120.
