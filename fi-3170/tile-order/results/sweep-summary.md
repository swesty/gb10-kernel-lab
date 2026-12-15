| recipe | shape | M | b12x along M | b12x along N | N / M | cuDNN | best |
|---|---|---|---|---|---|---|---|
| mxfp8 | down | 1 | 8.8 | 8.6 | 0.98 | 12.3 | b12x-N |
| mxfp8 | down | 8 | 8.9 | 8.9 | 1.01 | 12.0 | b12x-M |
| mxfp8 | down | 32 | 9.1 | 8.9 | 0.97 | 12.1 | b12x-N |
| mxfp8 | down | 128 | 9.7 | 11.3 | 1.17 | 12.4 | b12x-M |
| mxfp8 | down | 1024 | 25.8 | 28.7 | 1.11 | 28.1 | b12x-M |
| mxfp8 | down | 4096 | 113.3 | 108.4 | 0.96 | 104.5 | cudnn |
| mxfp8 | gu | 1 | 16.2 | 16.6 | 1.03 | 27.7 | b12x-M |
| mxfp8 | gu | 8 | 17.1 | 17.3 | 1.01 | 24.1 | b12x-M |
| mxfp8 | gu | 32 | 17.1 | 17.2 | 1.01 | 24.3 | b12x-M |
| mxfp8 | gu | 128 | 17.9 | 18.2 | 1.02 | 28.7 | b12x-M |
| mxfp8 | gu | 1024 | 56.4 | 58.3 | 1.03 | 56.4 | cudnn |
| mxfp8 | gu | 4096 | 200.3 | 183.5 | 0.92 | 164.6 | cudnn |
| mxfp8 | out | 1 | 69.8 | 73.3 | 1.05 | 82.2 | b12x-M |
| mxfp8 | out | 8 | 70.8 | 73.4 | 1.04 | 82.3 | b12x-M |
| mxfp8 | out | 32 | 70.5 | 75.6 | 1.07 | 82.8 | b12x-M |
| mxfp8 | out | 128 | 78.5 | 92.9 | 1.18 | 87.3 | b12x-M |
| mxfp8 | out | 1024 | 220.1 | 251.9 | 1.14 | 189.7 | cudnn |
| mxfp8 | out | 4096 | 1292.3 | 851.4 | 0.66 | 711.6 | cudnn |
| mxfp8 | qkvz | 1 | 182.0 | 187.8 | 1.03 | 196.7 | b12x-M |
| mxfp8 | qkvz | 8 | 183.3 | 189.8 | 1.04 | 192.1 | b12x-M |
| mxfp8 | qkvz | 32 | 184.2 | 191.7 | 1.04 | 191.7 | b12x-M |
| mxfp8 | qkvz | 128 | 200.0 | 758.5 | 3.79 | 209.1 | b12x-M |
| mxfp8 | qkvz | 1024 | 544.1 | 2943.6 | 5.41 | 497.6 | cudnn |
| mxfp8 | qkvz | 4096 | 2165.5 | 8607.6 | 3.97 | 2220.3 | b12x-M |
| nvfp4 | ba | 1 | 5.7 | 5.7 | 1.00 | 12.1 | b12x-M |
| nvfp4 | ba | 8 | 5.9 | 5.9 | 1.00 | 12.2 | b12x-M |
| nvfp4 | ba | 32 | 5.8 | 5.8 | 0.99 | 12.3 | b12x-N |
| nvfp4 | ba | 128 | 6.3 | 6.1 | 0.96 | 12.6 | b12x-N |
| nvfp4 | ba | 1024 | 13.5 | 14.1 | 1.05 | 14.2 | b12x-M |
| nvfp4 | ba | 4096 | 30.3 | 30.2 | 1.00 | 30.0 | cudnn |
| nvfp4 | down | 1 | 5.5 | 5.5 | 0.99 | 8.9 | b12x-N |
| nvfp4 | down | 8 | 5.7 | 5.5 | 0.96 | 9.6 | b12x-N |
| nvfp4 | down | 32 | 6.2 | 5.8 | 0.93 | 8.9 | b12x-N |
| nvfp4 | down | 128 | 6.2 | 6.2 | 1.01 | 8.7 | b12x-M |
| nvfp4 | down | 1024 | 16.4 | 17.3 | 1.05 | 20.2 | b12x-M |
| nvfp4 | down | 4096 | 85.9 | 77.4 | 0.90 | 82.7 | b12x-N |
| nvfp4 | gu | 1 | 11.6 | 11.3 | 0.97 | 15.5 | b12x-N |
| nvfp4 | gu | 8 | 11.6 | 10.9 | 0.94 | 15.5 | b12x-N |
| nvfp4 | gu | 32 | 11.5 | 10.8 | 0.94 | 15.5 | b12x-N |
| nvfp4 | gu | 128 | 12.2 | 11.3 | 0.93 | 17.5 | b12x-N |
| nvfp4 | gu | 1024 | 26.2 | 27.0 | 1.03 | 29.8 | b12x-M |
| nvfp4 | gu | 4096 | 93.6 | 81.5 | 0.87 | 86.4 | b12x-N |
| nvfp4 | out | 1 | 42.4 | 42.6 | 1.00 | 50.3 | b12x-M |
| nvfp4 | out | 8 | 42.1 | 42.2 | 1.00 | 50.2 | b12x-M |
| nvfp4 | out | 32 | 42.5 | 42.8 | 1.01 | 50.4 | b12x-M |
| nvfp4 | out | 128 | 42.7 | 45.4 | 1.06 | 51.8 | b12x-M |
| nvfp4 | out | 1024 | 107.5 | 119.1 | 1.11 | 107.3 | cudnn |
| nvfp4 | out | 4096 | 402.6 | 354.8 | 0.88 | 367.5 | b12x-N |
| nvfp4 | qkvz | 1 | 107.5 | 108.5 | 1.01 | 106.5 | cudnn |
| nvfp4 | qkvz | 8 | 107.0 | 108.4 | 1.01 | 112.9 | b12x-M |
| nvfp4 | qkvz | 32 | 108.4 | 108.9 | 1.00 | 106.1 | cudnn |
| nvfp4 | qkvz | 128 | 108.4 | 112.2 | 1.04 | 106.0 | cudnn |
| nvfp4 | qkvz | 1024 | 308.5 | 668.6 | 2.17 | 341.9 | b12x-M |
| nvfp4 | qkvz | 4096 | 1138.0 | 2098.5 | 1.84 | 1356.6 | b12x-M |

N-major more than 3% slower than M-major: [('mxfp8', 'down', 128, 1.1722202100688157), ('mxfp8', 'down', 1024, 1.1103538409409943), ('mxfp8', 'gu', 1024, 1.0339384372533544), ('mxfp8', 'out', 1, 1.0499015289862859), ('mxfp8', 'out', 8, 1.0363848272939182), ('mxfp8', 'out', 32, 1.07177313310106), ('mxfp8', 'out', 128, 1.1840865585215998), ('mxfp8', 'out', 1024, 1.144923502339748), ('mxfp8', 'qkvz', 1, 1.0321334747625748), ('mxfp8', 'qkvz', 8, 1.0351658480846273), ('mxfp8', 'qkvz', 32, 1.0405252845426962), ('mxfp8', 'qkvz', 128, 3.792987053252189), ('mxfp8', 'qkvz', 1024, 5.410453021552849), ('mxfp8', 'qkvz', 4096, 3.974932722224467), ('nvfp4', 'ba', 1024, 1.0463829471182413), ('nvfp4', 'down', 1024, 1.0511591092439534), ('nvfp4', 'gu', 1024, 1.0318031659951497), ('nvfp4', 'out', 128, 1.0620690866099334), ('nvfp4', 'out', 1024, 1.107947700622811), ('nvfp4', 'qkvz', 128, 1.0352670054649096), ('nvfp4', 'qkvz', 1024, 2.1672205488255023), ('nvfp4', 'qkvz', 4096, 1.8439411027376225)]

picked / fastest (fastest = min of b12x-M, b12x-N, cuDNN), geomean (worst):
  nvfp4 b12x-M  b12x always                1.028 (1.15)  n=30
  nvfp4 b12x-M  b12x M<=1024 else cuDNN    1.026 (1.19)  n=30
  nvfp4 b12x-M  cuDNN always               1.298 (2.14)  n=30
  nvfp4 b12x-N  b12x always                1.063 (2.17)  n=30
  nvfp4 b12x-N  b12x M<=1024 else cuDNN    1.053 (2.17)  n=30
  nvfp4 b12x-N  cuDNN always               1.298 (2.14)  n=30
  mxfp8 b12x-M  b12x always                1.049 (1.82)  n=24
  mxfp8 b12x-M  b12x M<=1024 else cuDNN    1.013 (1.16)  n=24
  mxfp8 b12x-M  cuDNN always               1.172 (1.71)  n=24
  mxfp8 b12x-N  b12x always                1.278 (5.92)  n=24
  mxfp8 b12x-N  b12x M<=1024 else cuDNN    1.192 (5.92)  n=24
  mxfp8 b12x-N  cuDNN always               1.172 (1.71)  n=24
rule 'N-major iff M > N':
  nvfp4: rule / M-major per case: best 0.87, worst 1.05, geomean 0.988
  nvfp4 b12x-rule b12x always                1.015 (1.07)  n=30
  nvfp4 b12x-rule b12x M<=1024 else cuDNN    1.026 (1.19)  n=30
  mxfp8: rule / M-major per case: best 0.66, worst 1.00, geomean 0.977
  mxfp8 b12x-rule b12x always                1.026 (1.20)  n=24
  mxfp8 b12x-rule b12x M<=1024 else cuDNN    1.013 (1.16)  n=24
