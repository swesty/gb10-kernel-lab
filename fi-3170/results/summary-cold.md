FlashInfer 0.7.7, NVIDIA GB10 (cc 12.1, 48 SMs), torch 2.13.0+cu130, cutlass-dsl 4.9.0, cuDNN 92000; metric: cold_us (median, µs)

| recipe | shape | M | b12x | cutlass | cudnn | cute-dsl | auto runs | auto / best | auto ctl | b12x ctl |
|---|---|---|---|---|---|---|---|---|---|---|
| mxfp8 | ba | 1 | – | – | – | – | None | – | – | – |
| mxfp8 | ba | 8 | – | – | – | – | None | – | – | – |
| mxfp8 | ba | 32 | – | – | – | – | None | – | – | – |
| mxfp8 | ba | 128 | – | – | – | – | None | – | – | – |
| mxfp8 | ba | 1024 | – | – | – | – | None | – | – | – |
| mxfp8 | ba | 4096 | – | – | – | – | None | – | – | – |
| mxfp8 | down | 1 | **8.8** | 25.9 | 12.3 | – | b12x | 1.01× | 19.1 | 18.9 |
| mxfp8 | down | 8 | **9.0** | 25.5 | 12.2 | – | b12x | 1.00× | 20.2 | 20.1 |
| mxfp8 | down | 32 | **9.1** | 22.4 | 11.8 | – | b12x | 1.00× | 20.6 | 20.5 |
| mxfp8 | down | 128 | **10.0** | 10.5 | 11.8 | – | b12x | 0.99× | 26.7 | 26.7 |
| mxfp8 | down | 1024 | **25.7** | 38.3 | 28.0 | – | b12x | 1.00× | 59.6 | 59.3 |
| mxfp8 | down | 4096 | 115.7 | 153.1 | **105.5** | – | b12x | 1.10× | 154.6 | 154.8 |
| mxfp8 | gu | 1 | **16.0** | 50.2 | 26.9 | – | b12x | 1.00× | 33.1 | 32.9 |
| mxfp8 | gu | 8 | **17.5** | 47.6 | 24.2 | – | b12x | 1.00× | 32.4 | 32.5 |
| mxfp8 | gu | 32 | **17.1** | 39.1 | 24.2 | – | b12x | 1.00× | 34.3 | 34.3 |
| mxfp8 | gu | 128 | **18.0** | 18.6 | 28.2 | – | b12x | 1.00× | 42.3 | 42.1 |
| mxfp8 | gu | 1024 | 57.8 | 76.0 | **55.1** | – | b12x | 1.04× | 87.5 | 87.2 |
| mxfp8 | gu | 4096 | 201.9 | 308.3 | **165.5** | – | b12x | 1.22× | 258.2 | 258.4 |
| mxfp8 | out | 1 | **72.4** | 202.8 | 83.3 | – | b12x | 1.01× | 133.5 | 133.2 |
| mxfp8 | out | 8 | **72.4** | 218.4 | 83.6 | – | b12x | 1.00× | 136.2 | 135.9 |
| mxfp8 | out | 32 | **73.9** | 76.6 | 84.2 | – | b12x | 0.99× | 137.0 | 136.9 |
| mxfp8 | out | 128 | **77.6** | 78.2 | 86.8 | – | b12x | 1.00× | 141.8 | 141.6 |
| mxfp8 | out | 1024 | 221.9 | 333.6 | **187.0** | – | b12x | 1.19× | 267.9 | 267.1 |
| mxfp8 | out | 4096 | 1390.8 | 3493.5 | **732.1** | – | b12x | 1.89× | 1460.2 | 1469.4 |
| mxfp8 | qkvz | 1 | **188.3** | 617.5 | 199.9 | – | b12x | 1.00× | 253.9 | 254.1 |
| mxfp8 | qkvz | 8 | **190.2** | 575.4 | 193.6 | – | b12x | 1.00× | 257.9 | 258.4 |
| mxfp8 | qkvz | 32 | **190.6** | 363.3 | 193.9 | – | b12x | 1.00× | 259.6 | 260.0 |
| mxfp8 | qkvz | 128 | 202.7 | **201.5** | 209.0 | – | b12x | 1.00× | 265.6 | 265.3 |
| mxfp8 | qkvz | 1024 | 546.5 | 861.0 | **499.5** | – | b12x | 1.09× | 581.6 | 583.0 |
| mxfp8 | qkvz | 4096 | **2175.1** | 3518.3 | 2224.5 | – | b12x | 1.00× | 2232.5 | 2232.5 |
| nvfp4 | ba | 1 | **5.9** | 12.0 | 12.2 | – | cudnn | 2.07× | 12.2 | 6.0 |
| nvfp4 | ba | 8 | **5.8** | 11.9 | 12.2 | – | cudnn | 2.10× | 12.1 | 6.3 |
| nvfp4 | ba | 32 | **5.9** | 11.9 | 12.4 | – | cudnn | 2.09× | 12.2 | 6.7 |
| nvfp4 | ba | 128 | **6.1** | 12.0 | 12.5 | – | cudnn | 2.04× | 12.6 | 8.2 |
| nvfp4 | ba | 1024 | **13.8** | 14.1 | 13.9 | – | cudnn | 1.00× | 20.7 | 24.7 |
| nvfp4 | ba | 4096 | **29.7** | 30.4 | 30.2 | – | cudnn | 1.02× | 60.0 | 69.1 |
| nvfp4 | down | 1 | 5.8 | 8.2 | 9.0 | **5.2** | cudnn | 1.71× | 14.4 | 13.4 |
| nvfp4 | down | 8 | 6.1 | 8.7 | 9.1 | **5.1** | cudnn | 1.77× | 14.9 | 13.3 |
| nvfp4 | down | 32 | 6.4 | 8.7 | 9.4 | **6.2** | cudnn | 1.53× | 15.3 | 14.3 |
| nvfp4 | down | 128 | **6.2** | 8.5 | 8.7 | 7.8 | cudnn | 1.40× | 17.1 | 17.4 |
| nvfp4 | down | 1024 | **16.4** | 19.3 | 20.4 | 17.4 | cudnn | 1.22× | 44.4 | 44.3 |
| nvfp4 | down | 4096 | 85.9 | 90.0 | **82.9** | 91.9 | cudnn | 1.00× | 130.6 | 135.5 |
| nvfp4 | gu | 1 | 11.0 | 14.7 | 15.0 | **9.2** | cudnn | 1.65× | 22.5 | 24.0 |
| nvfp4 | gu | 8 | 11.8 | 14.8 | 15.3 | **9.3** | cudnn | 1.64× | 21.8 | 23.6 |
| nvfp4 | gu | 32 | **11.3** | 15.1 | 16.0 | 11.9 | cudnn | 1.44× | 22.1 | 24.4 |
| nvfp4 | gu | 128 | **11.2** | 14.8 | 15.8 | 14.3 | cudnn | 1.44× | 23.8 | 28.3 |
| nvfp4 | gu | 1024 | **26.0** | 27.4 | 29.7 | 36.9 | cudnn | 1.18× | 54.1 | 54.4 |
| nvfp4 | gu | 4096 | 93.8 | 87.3 | **85.9** | 119.5 | cudnn | 1.01× | 126.8 | 141.2 |
| nvfp4 | out | 1 | 42.5 | 43.7 | 50.7 | **39.6** | cudnn | 1.28× | 93.2 | 90.2 |
| nvfp4 | out | 8 | 42.8 | 44.0 | 51.0 | **39.6** | cudnn | 1.29× | 92.7 | 89.6 |
| nvfp4 | out | 32 | 42.7 | 44.2 | 51.0 | **41.3** | cudnn | 1.25× | 95.4 | 91.2 |
| nvfp4 | out | 128 | **44.5** | 45.6 | 51.7 | 47.3 | cudnn | 1.16× | 97.5 | 96.0 |
| nvfp4 | out | 1024 | 110.5 | 111.9 | **104.8** | 108.5 | cudnn | 1.00× | 147.1 | 154.3 |
| nvfp4 | out | 4096 | 411.4 | 381.4 | **367.5** | 423.5 | cudnn | 1.01× | 421.6 | 469.7 |
| nvfp4 | qkvz | 1 | 109.8 | 108.1 | 107.6 | **101.7** | cudnn | 1.06× | 168.9 | 176.2 |
| nvfp4 | qkvz | 8 | 109.4 | 106.0 | 115.0 | **102.5** | cudnn | 1.12× | 175.4 | 175.7 |
| nvfp4 | qkvz | 32 | 108.3 | 105.5 | 107.1 | **104.4** | cudnn | 1.02× | 170.3 | 175.9 |
| nvfp4 | qkvz | 128 | 111.2 | **106.6** | 107.3 | 112.0 | cudnn | 1.01× | 172.5 | 180.0 |
| nvfp4 | qkvz | 1024 | 311.6 | 334.7 | 344.9 | **291.1** | cudnn | 1.18× | 396.0 | 355.5 |
| nvfp4 | qkvz | 4096 | **1089.2** | 1166.1 | 1358.4 | 1154.0 | cudnn | 1.25× | 1395.7 | 1148.9 |

auto more than 15% slower than the fastest backend:
- nvfp4 ba M=8: auto ran cudnn, 2.10× the fastest (b12x)
- nvfp4 ba M=32: auto ran cudnn, 2.09× the fastest (b12x)
- nvfp4 ba M=1: auto ran cudnn, 2.07× the fastest (b12x)
- nvfp4 ba M=128: auto ran cudnn, 2.04× the fastest (b12x)
- mxfp8 out M=4096: auto ran b12x, 1.89× the fastest (cudnn)
- nvfp4 down M=8: auto ran cudnn, 1.77× the fastest (cute-dsl)
- nvfp4 down M=1: auto ran cudnn, 1.71× the fastest (cute-dsl)
- nvfp4 gu M=1: auto ran cudnn, 1.65× the fastest (cute-dsl)
- nvfp4 gu M=8: auto ran cudnn, 1.64× the fastest (cute-dsl)
- nvfp4 down M=32: auto ran cudnn, 1.53× the fastest (cute-dsl)
- nvfp4 gu M=32: auto ran cudnn, 1.44× the fastest (b12x)
- nvfp4 gu M=128: auto ran cudnn, 1.44× the fastest (b12x)
- nvfp4 down M=128: auto ran cudnn, 1.40× the fastest (b12x)
- nvfp4 out M=8: auto ran cudnn, 1.29× the fastest (cute-dsl)
- nvfp4 out M=1: auto ran cudnn, 1.28× the fastest (cute-dsl)
- nvfp4 out M=32: auto ran cudnn, 1.25× the fastest (cute-dsl)
- nvfp4 qkvz M=4096: auto ran cudnn, 1.25× the fastest (b12x)
- mxfp8 gu M=4096: auto ran b12x, 1.22× the fastest (cudnn)
- nvfp4 down M=1024: auto ran cudnn, 1.22× the fastest (b12x)
- mxfp8 out M=1024: auto ran b12x, 1.19× the fastest (cudnn)
- nvfp4 qkvz M=1024: auto ran cudnn, 1.18× the fastest (cute-dsl)
- nvfp4 gu M=1024: auto ran cudnn, 1.18× the fastest (b12x)
- nvfp4 out M=128: auto ran cudnn, 1.16× the fastest (b12x)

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
- mxfp8 cute-dsl: BackendSupportedError: mm_mxfp8 does not support backend 'cute-dsl' with capability 121 (30: qkvz@1, qkvz@8, qkvz@32, qkvz@128, qkvz@1024, qkvz@4096…)
- mxfp8 cutlass: ValueError: MXFP8 requires n >= 128 and k >= 128 for CUTLASS MXFP8. got m=1, n=96, k=2560. (1: ba@1)
- mxfp8 cutlass: ValueError: MXFP8 requires n >= 128 and k >= 128 for CUTLASS MXFP8. got m=1024, n=96, k=25 (1: ba@1024)
- mxfp8 cutlass: ValueError: MXFP8 requires n >= 128 and k >= 128 for CUTLASS MXFP8. got m=128, n=96, k=256 (1: ba@128)
- mxfp8 cutlass: ValueError: MXFP8 requires n >= 128 and k >= 128 for CUTLASS MXFP8. got m=32, n=96, k=2560 (1: ba@32)
- mxfp8 cutlass: ValueError: MXFP8 requires n >= 128 and k >= 128 for CUTLASS MXFP8. got m=4096, n=96, k=25 (1: ba@4096)
- mxfp8 cutlass: ValueError: MXFP8 requires n >= 128 and k >= 128 for CUTLASS MXFP8. got m=8, n=96, k=2560. (1: ba@8)
- nvfp4 cute-dsl: ValueError: SM12x cute-dsl requires M > 0, N % 64 = 0, K % 64 = 0 (6: ba@1, ba@8, ba@32, ba@128, ba@1024, ba@4096)
