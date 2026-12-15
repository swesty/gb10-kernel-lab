FlashInfer 0.7.7, NVIDIA RTX PRO 6000 Blackwell Workstation Edition (cc 12.0, 188 SMs), torch 2.13.0+cu130, cutlass-dsl 4.9.0, cuDNN 92000; metric: cold_us (median, µs)

| recipe | shape | M | b12x | cutlass | cudnn | cute-dsl | auto runs | auto / best |
|---|---|---|---|---|---|---|---|---|
| mxfp8 | ba | 1 | – | – | – | – | None | – |
| mxfp8 | ba | 8 | – | – | – | – | None | – |
| mxfp8 | ba | 32 | – | – | – | – | None | – |
| mxfp8 | ba | 128 | – | – | – | – | None | – |
| mxfp8 | ba | 1024 | – | – | – | – | None | – |
| mxfp8 | ba | 4096 | – | – | – | – | None | – |
| mxfp8 | down | 1 | **11.0** | 28.1 | 25.4 | – | b12x | 1.02× |
| mxfp8 | down | 8 | **11.4** | 28.1 | 25.2 | – | b12x | 1.00× |
| mxfp8 | down | 32 | **11.7** | 24.5 | 25.2 | – | b12x | 1.01× |
| mxfp8 | down | 128 | **13.0** | 15.1 | 26.2 | – | b12x | 1.00× |
| mxfp8 | down | 1024 | **29.5** | 41.2 | 30.0 | – | b12x | 1.01× |
| mxfp8 | down | 4096 | 102.3 | 129.6 | **88.1** | – | b12x | 1.16× |
| mxfp8 | gu | 1 | **18.8** | 48.3 | 66.4 | – | b12x | 1.00× |
| mxfp8 | gu | 8 | **24.5** | 46.0 | 66.4 | – | b12x | 1.00× |
| mxfp8 | gu | 32 | **24.5** | 40.5 | 66.4 | – | b12x | 0.99× |
| mxfp8 | gu | 128 | **23.6** | 27.0 | 67.8 | – | b12x | 1.00× |
| mxfp8 | gu | 1024 | **46.3** | 76.8 | 69.2 | – | b12x | 1.00× |
| mxfp8 | gu | 4096 | 234.0 | 293.9 | **186.3** | – | b12x | 1.26× |
| mxfp8 | out | 1 | **51.3** | 169.6 | 144.3 | – | b12x | 1.00× |
| mxfp8 | out | 8 | **54.3** | 172.7 | 144.0 | – | b12x | 1.00× |
| mxfp8 | out | 32 | **55.8** | 61.5 | 144.5 | – | b12x | 1.01× |
| mxfp8 | out | 128 | **58.0** | 64.9 | 148.2 | – | b12x | 1.00× |
| mxfp8 | out | 1024 | 277.7 | 365.3 | **227.1** | – | b12x | 1.23× |
| mxfp8 | out | 4096 | 918.0 | 1238.0 | **844.5** | – | b12x | 1.09× |
| mxfp8 | qkvz | 1 | **105.4** | 529.4 | 157.7 | – | b12x | 1.00× |
| mxfp8 | qkvz | 8 | **105.6** | 492.7 | 150.3 | – | b12x | 1.00× |
| mxfp8 | qkvz | 32 | **106.3** | 416.0 | 134.4 | – | b12x | 1.00× |
| mxfp8 | qkvz | 128 | **110.6** | 119.1 | 119.0 | – | b12x | 1.00× |
| mxfp8 | qkvz | 1024 | 630.3 | 855.4 | **582.0** | – | b12x | 1.09× |
| mxfp8 | qkvz | 4096 | 2341.2 | 3180.4 | **1967.8** | – | b12x | 1.19× |
| nvfp4 | ba | 1 | **18.3** | 38.6 | 39.9 | – | b12x | 1.00× |
| nvfp4 | ba | 8 | **18.6** | 38.6 | 39.6 | – | b12x | 0.99× |
| nvfp4 | ba | 32 | **19.0** | 38.5 | 39.9 | – | b12x | 1.01× |
| nvfp4 | ba | 128 | **21.1** | 38.7 | 40.0 | – | b12x | 1.00× |
| nvfp4 | ba | 1024 | **36.2** | 38.9 | 39.8 | – | b12x | 1.00× |
| nvfp4 | ba | 4096 | **38.3** | 40.1 | 41.7 | – | b12x | 1.00× |
| nvfp4 | down | 1 | 10.9 | 19.9 | 21.2 | **7.5** | b12x | 1.47× |
| nvfp4 | down | 8 | 11.4 | 20.1 | 21.1 | **7.9** | b12x | 1.45× |
| nvfp4 | down | 32 | 11.4 | 19.8 | 21.4 | **10.0** | b12x | 1.15× |
| nvfp4 | down | 128 | **11.5** | 20.2 | 22.2 | 18.8 | b12x | 1.01× |
| nvfp4 | down | 1024 | **19.3** | 23.4 | 24.7 | 21.0 | b12x | 0.99× |
| nvfp4 | down | 4096 | **53.8** | 63.9 | 63.3 | 57.8 | b12x | 1.00× |
| nvfp4 | gu | 1 | 21.2 | 38.5 | 40.0 | **13.3** | b12x | 1.59× |
| nvfp4 | gu | 8 | 20.1 | 38.8 | 39.9 | **13.3** | b12x | 1.51× |
| nvfp4 | gu | 32 | 19.8 | 38.6 | 40.0 | **18.6** | b12x | 1.08× |
| nvfp4 | gu | 128 | **20.6** | 39.5 | 40.8 | 37.6 | b12x | 0.98× |
| nvfp4 | gu | 1024 | **38.8** | 40.2 | 41.9 | 40.2 | b12x | 1.00× |
| nvfp4 | gu | 4096 | **76.4** | 84.5 | 83.9 | 110.2 | b12x | 1.00× |
| nvfp4 | out | 1 | 43.6 | 77.9 | 65.9 | **28.7** | b12x | 1.52× |
| nvfp4 | out | 8 | 44.1 | 78.0 | 69.1 | **29.0** | b12x | 1.52× |
| nvfp4 | out | 32 | 43.5 | 77.6 | 65.6 | **38.6** | b12x | 1.13× |
| nvfp4 | out | 128 | **44.2** | 78.7 | 66.9 | 78.1 | b12x | 1.00× |
| nvfp4 | out | 1024 | **82.7** | 90.9 | 92.6 | 188.4 | b12x | 1.00× |
| nvfp4 | out | 4096 | **424.5** | 449.3 | 442.5 | 520.8 | b12x | 1.00× |
| nvfp4 | qkvz | 1 | 66.1 | 87.6 | 88.9 | **58.5** | b12x | 1.12× |
| nvfp4 | qkvz | 8 | 64.3 | 80.3 | 80.8 | **58.0** | b12x | 1.10× |
| nvfp4 | qkvz | 32 | 63.7 | 73.2 | 72.7 | **59.3** | b12x | 1.07× |
| nvfp4 | qkvz | 128 | 67.0 | **66.9** | 68.1 | 69.2 | b12x | 1.00× |
| nvfp4 | qkvz | 1024 | 312.1 | 310.4 | 321.0 | **310.0** | b12x | 1.01× |
| nvfp4 | qkvz | 4096 | **1024.1** | 1048.2 | 1050.9 | 1041.5 | b12x | 1.00× |

auto more than 15% slower than the fastest backend:
- nvfp4 gu M=1: auto ran b12x, 1.59× the fastest (cute-dsl)
- nvfp4 out M=1: auto ran b12x, 1.52× the fastest (cute-dsl)
- nvfp4 out M=8: auto ran b12x, 1.52× the fastest (cute-dsl)
- nvfp4 gu M=8: auto ran b12x, 1.51× the fastest (cute-dsl)
- nvfp4 down M=1: auto ran b12x, 1.47× the fastest (cute-dsl)
- nvfp4 down M=8: auto ran b12x, 1.45× the fastest (cute-dsl)
- mxfp8 gu M=4096: auto ran b12x, 1.26× the fastest (cudnn)
- mxfp8 out M=1024: auto ran b12x, 1.23× the fastest (cudnn)
- mxfp8 qkvz M=4096: auto ran b12x, 1.19× the fastest (cudnn)
- mxfp8 down M=4096: auto ran b12x, 1.16× the fastest (cudnn)
- nvfp4 down M=32: auto ran b12x, 1.15× the fastest (cute-dsl)

errors / disagreements:
- mxfp8 auto: ValueError: MXFP8 requires n >= 128 and k >= 128 for CUTLASS MXFP8. got m=1, n=96, k=2560. (1: ba@1)
- mxfp8 auto: ValueError: MXFP8 requires n >= 128 and k >= 128 for CUTLASS MXFP8. got m=1024, n=96, k=25 (1: ba@1024)
- mxfp8 auto: ValueError: MXFP8 requires n >= 128 and k >= 128 for CUTLASS MXFP8. got m=128, n=96, k=256 (1: ba@128)
- mxfp8 auto: ValueError: MXFP8 requires n >= 128 and k >= 128 for CUTLASS MXFP8. got m=32, n=96, k=2560 (1: ba@32)
- mxfp8 auto: ValueError: MXFP8 requires n >= 128 and k >= 128 for CUTLASS MXFP8. got m=4096, n=96, k=25 (1: ba@4096)
- mxfp8 auto: ValueError: MXFP8 requires n >= 128 and k >= 128 for CUTLASS MXFP8. got m=8, n=96, k=2560. (1: ba@8)
- mxfp8 b12x: ValueError: MXFP8 requires n >= 128 and k >= 128 for CUTLASS MXFP8. got m=1, n=96, k=2560. (1: ba@1)
- mxfp8 b12x: ValueError: MXFP8 requires n >= 128 and k >= 128 for CUTLASS MXFP8. got m=1024, n=96, k=25 (1: ba@1024)
- mxfp8 b12x: ValueError: MXFP8 requires n >= 128 and k >= 128 for CUTLASS MXFP8. got m=128, n=96, k=256 (1: ba@128)
- mxfp8 b12x: ValueError: MXFP8 requires n >= 128 and k >= 128 for CUTLASS MXFP8. got m=32, n=96, k=2560 (1: ba@32)
- mxfp8 b12x: ValueError: MXFP8 requires n >= 128 and k >= 128 for CUTLASS MXFP8. got m=4096, n=96, k=25 (1: ba@4096)
- mxfp8 b12x: ValueError: MXFP8 requires n >= 128 and k >= 128 for CUTLASS MXFP8. got m=8, n=96, k=2560. (1: ba@8)
- mxfp8 cudnn: ValueError: MXFP8 requires n >= 128 and k >= 128 for CUTLASS MXFP8. got m=1, n=96, k=2560. (1: ba@1)
- mxfp8 cudnn: ValueError: MXFP8 requires n >= 128 and k >= 128 for CUTLASS MXFP8. got m=1024, n=96, k=25 (1: ba@1024)
- mxfp8 cudnn: ValueError: MXFP8 requires n >= 128 and k >= 128 for CUTLASS MXFP8. got m=128, n=96, k=256 (1: ba@128)
- mxfp8 cudnn: ValueError: MXFP8 requires n >= 128 and k >= 128 for CUTLASS MXFP8. got m=32, n=96, k=2560 (1: ba@32)
- mxfp8 cudnn: ValueError: MXFP8 requires n >= 128 and k >= 128 for CUTLASS MXFP8. got m=4096, n=96, k=25 (1: ba@4096)
- mxfp8 cudnn: ValueError: MXFP8 requires n >= 128 and k >= 128 for CUTLASS MXFP8. got m=8, n=96, k=2560. (1: ba@8)
- mxfp8 cute-dsl: BackendSupportedError: mm_mxfp8 does not support backend 'cute-dsl' with capability 120 (30: qkvz@1, qkvz@8, qkvz@32, qkvz@128, qkvz@1024, qkvz@4096…)
- mxfp8 cutlass: ValueError: MXFP8 requires n >= 128 and k >= 128 for CUTLASS MXFP8. got m=1, n=96, k=2560. (1: ba@1)
- mxfp8 cutlass: ValueError: MXFP8 requires n >= 128 and k >= 128 for CUTLASS MXFP8. got m=1024, n=96, k=25 (1: ba@1024)
- mxfp8 cutlass: ValueError: MXFP8 requires n >= 128 and k >= 128 for CUTLASS MXFP8. got m=128, n=96, k=256 (1: ba@128)
- mxfp8 cutlass: ValueError: MXFP8 requires n >= 128 and k >= 128 for CUTLASS MXFP8. got m=32, n=96, k=2560 (1: ba@32)
- mxfp8 cutlass: ValueError: MXFP8 requires n >= 128 and k >= 128 for CUTLASS MXFP8. got m=4096, n=96, k=25 (1: ba@4096)
- mxfp8 cutlass: ValueError: MXFP8 requires n >= 128 and k >= 128 for CUTLASS MXFP8. got m=8, n=96, k=2560. (1: ba@8)
- nvfp4 cute-dsl: ValueError: SM12x cute-dsl requires M > 0, N % 64 = 0, K % 64 = 0 (6: ba@1, ba@8, ba@32, ba@128, ba@1024, ba@4096)
