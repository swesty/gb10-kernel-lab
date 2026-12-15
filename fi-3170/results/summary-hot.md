FlashInfer 0.7.7, NVIDIA GB10 (cc 12.1, 48 SMs), torch 2.13.0+cu130, cutlass-dsl 4.9.0, cuDNN 92000; metric: hot_us (median, µs)

| recipe | shape | M | b12x | cutlass | cudnn | cute-dsl | auto runs | auto / best | auto ctl | b12x ctl |
|---|---|---|---|---|---|---|---|---|---|---|
| mxfp8 | ba | 1 | – | – | – | – | None | – | – | – |
| mxfp8 | ba | 8 | – | – | – | – | None | – | – | – |
| mxfp8 | ba | 32 | – | – | – | – | None | – | – | – |
| mxfp8 | ba | 128 | – | – | – | – | None | – | – | – |
| mxfp8 | ba | 1024 | – | – | – | – | None | – | – | – |
| mxfp8 | ba | 4096 | – | – | – | – | None | – | – | – |
| mxfp8 | down | 1 | **3.6** | 25.6 | 10.0 | – | b12x | 1.00× | 3.5 | 3.7 |
| mxfp8 | down | 8 | **3.4** | 25.2 | 10.1 | – | b12x | 1.00× | 3.5 | 3.3 |
| mxfp8 | down | 32 | **3.5** | 22.1 | 9.4 | – | b12x | 1.00× | 3.5 | 3.6 |
| mxfp8 | down | 128 | **6.5** | 7.7 | 8.0 | – | b12x | 1.00× | 6.2 | 6.2 |
| mxfp8 | down | 1024 | **24.0** | 37.7 | 26.6 | – | b12x | 1.00× | 23.9 | 24.2 |
| mxfp8 | down | 4096 | 129.7 | 144.6 | **119.6** | – | b12x | 1.08× | 125.7 | 126.0 |
| mxfp8 | gu | 1 | **5.9** | 49.5 | 24.8 | – | b12x | 1.01× | 5.9 | 5.9 |
| mxfp8 | gu | 8 | **13.6** | 47.3 | 20.7 | – | b12x | 1.00× | 13.4 | 13.4 |
| mxfp8 | gu | 32 | **9.4** | 38.8 | 20.6 | – | b12x | 1.00× | 9.3 | 9.3 |
| mxfp8 | gu | 128 | **8.7** | 11.2 | 21.2 | – | b12x | 1.00× | 8.8 | 8.8 |
| mxfp8 | gu | 1024 | 51.5 | 71.0 | **48.7** | – | b12x | 1.05× | 53.0 | 52.6 |
| mxfp8 | gu | 4096 | 179.2 | 272.4 | **157.4** | – | b12x | 1.15× | 180.2 | 180.1 |
| mxfp8 | out | 1 | **21.3** | 201.9 | 56.3 | – | b12x | 0.98× | 21.0 | 21.0 |
| mxfp8 | out | 8 | **15.6** | 217.9 | 70.2 | – | b12x | 1.00× | 17.3 | 17.4 |
| mxfp8 | out | 32 | **16.3** | 53.2 | 33.0 | – | b12x | 1.00× | 16.5 | 16.4 |
| mxfp8 | out | 128 | 44.7 | 48.9 | **36.0** | – | b12x | 1.24× | 44.2 | 44.3 |
| mxfp8 | out | 1024 | 211.9 | 323.5 | **177.1** | – | b12x | 1.20× | 214.2 | 213.5 |
| mxfp8 | out | 4096 | 1356.9 | 3763.7 | **734.6** | – | b12x | 1.84× | 1355.3 | 1355.4 |
| mxfp8 | qkvz | 1 | **184.2** | 617.4 | 195.3 | – | b12x | 1.00× | 184.8 | 184.8 |
| mxfp8 | qkvz | 8 | **187.9** | 575.0 | 193.9 | – | b12x | 1.00× | 188.6 | 188.9 |
| mxfp8 | qkvz | 32 | **196.9** | 366.2 | 199.0 | – | b12x | 1.00× | 191.1 | 191.3 |
| mxfp8 | qkvz | 128 | **212.2** | 212.3 | 226.4 | – | b12x | 1.00× | 211.9 | 212.8 |
| mxfp8 | qkvz | 1024 | 545.2 | 853.7 | **499.4** | – | b12x | 1.09× | 552.4 | 553.1 |
| mxfp8 | qkvz | 4096 | **2165.2** | 3482.1 | 2223.0 | – | b12x | 1.01× | 2153.6 | 2222.8 |
| nvfp4 | ba | 1 | **4.0** | 11.5 | 11.6 | – | cudnn | 2.92× | 11.6 | 4.0 |
| nvfp4 | ba | 8 | **4.0** | 11.3 | 11.6 | – | cudnn | 2.88× | 11.5 | 4.0 |
| nvfp4 | ba | 32 | **4.1** | 11.5 | 11.7 | – | cudnn | 2.88× | 11.6 | 4.0 |
| nvfp4 | ba | 128 | **4.1** | 11.3 | 11.4 | – | cudnn | 2.81× | 11.6 | 4.1 |
| nvfp4 | ba | 1024 | **10.8** | 11.8 | 11.7 | – | cudnn | 1.09× | 11.7 | 10.7 |
| nvfp4 | ba | 4096 | **12.2** | 15.5 | 15.3 | – | cudnn | 1.26× | 15.2 | 12.1 |
| nvfp4 | down | 1 | 3.7 | 7.1 | 7.4 | **1.8** | cudnn | 4.09× | 7.5 | 3.6 |
| nvfp4 | down | 8 | 3.6 | 7.2 | 7.5 | **1.9** | cudnn | 3.90× | 7.4 | 3.6 |
| nvfp4 | down | 32 | 3.2 | 6.9 | 6.9 | **2.6** | cudnn | 2.65× | 7.1 | 3.2 |
| nvfp4 | down | 128 | **3.5** | 6.0 | 6.1 | 5.2 | cudnn | 1.74× | 6.1 | 3.5 |
| nvfp4 | down | 1024 | **15.1** | 18.4 | 18.1 | 16.1 | cudnn | 1.21× | 18.2 | 14.9 |
| nvfp4 | down | 4096 | 114.7 | 116.5 | **111.2** | 120.3 | cudnn | 1.00× | 109.9 | 113.9 |
| nvfp4 | gu | 1 | 6.2 | 12.3 | 12.1 | **3.2** | cudnn | 3.86× | 12.1 | 6.2 |
| nvfp4 | gu | 8 | 7.9 | 12.1 | 12.1 | **3.5** | cudnn | 3.43× | 12.4 | 7.9 |
| nvfp4 | gu | 32 | 5.9 | 11.9 | 12.0 | **4.7** | cudnn | 2.55× | 12.0 | 5.9 |
| nvfp4 | gu | 128 | **6.2** | 12.0 | 12.0 | 11.5 | cudnn | 1.93× | 12.0 | 6.1 |
| nvfp4 | gu | 1024 | **21.5** | 24.7 | 23.5 | 31.7 | cudnn | 1.09× | 24.7 | 22.0 |
| nvfp4 | gu | 4096 | **79.2** | 90.1 | 82.6 | 120.6 | cudnn | 1.04× | 82.6 | 85.1 |
| nvfp4 | out | 1 | 19.1 | 34.9 | 34.4 | **7.3** | cudnn | 4.73× | 34.9 | 19.0 |
| nvfp4 | out | 8 | 18.9 | 35.4 | 41.0 | **7.6** | cudnn | 5.42× | 43.0 | 18.9 |
| nvfp4 | out | 32 | 14.1 | 32.1 | 36.9 | **11.5** | cudnn | 3.21× | 37.0 | 13.9 |
| nvfp4 | out | 128 | **16.4** | 23.8 | 24.6 | 24.0 | cudnn | 1.51× | 24.9 | 15.8 |
| nvfp4 | out | 1024 | 100.1 | 103.1 | **97.2** | 100.4 | cudnn | 1.00× | 98.9 | 96.6 |
| nvfp4 | out | 4096 | 380.4 | 371.6 | **361.2** | 432.6 | cudnn | 1.00× | 361.2 | 362.6 |
| nvfp4 | qkvz | 1 | 54.1 | 86.6 | 87.1 | **46.4** | cudnn | 1.88× | 88.8 | 53.9 |
| nvfp4 | qkvz | 8 | 50.6 | 73.3 | 78.1 | **45.7** | cudnn | 1.72× | 78.7 | 49.0 |
| nvfp4 | qkvz | 32 | 51.7 | 64.8 | 64.0 | **48.9** | cudnn | 1.30× | 67.5 | 70.0 |
| nvfp4 | qkvz | 128 | 101.4 | 96.4 | **96.2** | 102.8 | cudnn | 1.00× | 89.3 | 94.2 |
| nvfp4 | qkvz | 1024 | 329.4 | 357.4 | 355.9 | **307.7** | cudnn | 1.14× | 352.8 | 327.7 |
| nvfp4 | qkvz | 4096 | **1080.2** | 1165.1 | 1358.2 | 1173.8 | cudnn | 1.26× | 1357.4 | 1109.1 |

auto more than 15% slower than the fastest backend:
- nvfp4 out M=8: auto ran cudnn, 5.42× the fastest (cute-dsl)
- nvfp4 out M=1: auto ran cudnn, 4.73× the fastest (cute-dsl)
- nvfp4 down M=1: auto ran cudnn, 4.09× the fastest (cute-dsl)
- nvfp4 down M=8: auto ran cudnn, 3.90× the fastest (cute-dsl)
- nvfp4 gu M=1: auto ran cudnn, 3.86× the fastest (cute-dsl)
- nvfp4 gu M=8: auto ran cudnn, 3.43× the fastest (cute-dsl)
- nvfp4 out M=32: auto ran cudnn, 3.21× the fastest (cute-dsl)
- nvfp4 ba M=1: auto ran cudnn, 2.92× the fastest (b12x)
- nvfp4 ba M=32: auto ran cudnn, 2.88× the fastest (b12x)
- nvfp4 ba M=8: auto ran cudnn, 2.88× the fastest (b12x)
- nvfp4 ba M=128: auto ran cudnn, 2.81× the fastest (b12x)
- nvfp4 down M=32: auto ran cudnn, 2.65× the fastest (cute-dsl)
- nvfp4 gu M=32: auto ran cudnn, 2.55× the fastest (cute-dsl)
- nvfp4 gu M=128: auto ran cudnn, 1.93× the fastest (b12x)
- nvfp4 qkvz M=1: auto ran cudnn, 1.88× the fastest (cute-dsl)
- mxfp8 out M=4096: auto ran b12x, 1.84× the fastest (cudnn)
- nvfp4 down M=128: auto ran cudnn, 1.74× the fastest (b12x)
- nvfp4 qkvz M=8: auto ran cudnn, 1.72× the fastest (cute-dsl)
- nvfp4 out M=128: auto ran cudnn, 1.51× the fastest (b12x)
- nvfp4 qkvz M=32: auto ran cudnn, 1.30× the fastest (cute-dsl)
- nvfp4 ba M=4096: auto ran cudnn, 1.26× the fastest (b12x)
- nvfp4 qkvz M=4096: auto ran cudnn, 1.26× the fastest (b12x)
- mxfp8 out M=128: auto ran b12x, 1.24× the fastest (cudnn)
- nvfp4 down M=1024: auto ran cudnn, 1.21× the fastest (b12x)
- mxfp8 out M=1024: auto ran b12x, 1.20× the fastest (cudnn)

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
