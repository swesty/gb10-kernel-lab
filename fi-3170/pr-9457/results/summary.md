| build | (M, N, K) | auto list | auto ran (kernels match) | auto cold median µs [min..max of 3] | diff vs cutlass | b12x | cudnn | cutlass |
|---|---|---|---|---|---|---|---|---|
| base 395df1e2 | (8, 96, 2560) | cudnn,cutlass | cudnn | 12.3 [12.2..12.4] | 0.0e+00 | 5.9 | 12.3 | 11.9 |
| branch 2bfec9d9 | (8, 96, 2560) | b12x,cudnn,cutlass | b12x | 5.9 [5.9..6.1] | 0.0e+00 | 5.9 | 12.3 | 12.0 |
| PR head 5a7d5b16 | (8, 96, 2560) | b12x,cudnn,cutlass | b12x | 5.9 [5.9..5.9] | 0.0e+00 | 5.9 | 12.3 | 11.9 |
| base 395df1e2 | (4096, 96, 2560) | cudnn,cutlass | cudnn | 29.9 [29.9..30.0] | 0.0e+00 | 30.3 | 29.8 | 29.9 |
| branch 2bfec9d9 | (4096, 96, 2560) | b12x,cudnn,cutlass | b12x | 30.9 [30.3..31.5] | 0.0e+00 | 30.9 | 30.1 | 30.0 |
| PR head 5a7d5b16 | (4096, 96, 2560) | b12x,cudnn,cutlass | b12x | 30.5 [30.1..30.8] | 0.0e+00 | 30.6 | 30.0 | 30.0 |
| base 395df1e2 | (8, 2560, 6144) | cudnn,cutlass | cudnn | 50.2 [49.8..51.2] | 0.0e+00 | 42.0 | 49.9 | 44.4 |
| branch 2bfec9d9 | (8, 2560, 6144) | b12x,cudnn,cutlass | b12x | 41.9 [41.9..42.7] | 0.0e+00 | 42.0 | 50.0 | 44.5 |
| PR head 5a7d5b16 | (8, 2560, 6144) | b12x,cudnn,cutlass | b12x | 42.0 [41.1..42.2] | 0.0e+00 | 41.9 | 50.4 | 44.4 |
| base 395df1e2 | (4096, 2560, 6144) | cudnn,cutlass | cudnn | 367.8 [366.5..368.3] | 0.0e+00 | 422.0 | 369.2 | 385.4 |
| branch 2bfec9d9 | (4096, 2560, 6144) | b12x,cudnn,cutlass | b12x | 440.0 [404.6..480.6] | 0.0e+00 | 436.0 | 369.9 | 379.8 |
| PR head 5a7d5b16 | (4096, 2560, 6144) | b12x,cudnn,cutlass | b12x | 468.3 [404.6..483.3] | 0.0e+00 | 470.2 | 368.9 | 385.1 |

flashinfer versions: {'branch 2bfec9d9': '0.7.8', 'base 395df1e2': '0.7.8', 'PR head 5a7d5b16': '0.7.8'}; torch 2.13.0+cu130, cutlass-dsl 4.9.0, cuDNN 92000 (frontend 1.35.1), driver 580.178.04, GPU NVIDIA GB10 cc 12.1
