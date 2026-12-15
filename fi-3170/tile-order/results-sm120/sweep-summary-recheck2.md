| recipe | shape | M | b12x along M | b12x along N | N / M | cuDNN | best |
|---|---|---|---|---|---|---|---|
| mxfp8 | down | 1 | 3.2 | 3.1 | 0.97 | 6.9 | b12x-N |
| mxfp8 | down | 8 | 3.2 | 3.1 | 0.99 | 6.9 | b12x-N |
| mxfp8 | down | 32 | 3.3 | 3.3 | 1.00 | 6.9 | b12x-M |
| mxfp8 | down | 128 | 3.4 | 3.4 | 1.00 | 7.1 | b12x-M |
| mxfp8 | down | 1024 | 8.0 | 8.0 | 1.00 | 8.1 | b12x-M |
| mxfp8 | down | 4096 | 27.6 | 27.7 | 1.01 | 23.9 | cudnn |
| mxfp8 | gu | 1 | 5.1 | 5.3 | 1.03 | 18.0 | b12x-M |
| mxfp8 | gu | 8 | 6.9 | 7.0 | 1.01 | 18.1 | b12x-M |
| mxfp8 | gu | 32 | 6.7 | 6.7 | 1.00 | 18.1 | b12x-M |
| mxfp8 | gu | 128 | 6.4 | 6.3 | 0.98 | 18.4 | b12x-N |
| mxfp8 | gu | 1024 | 12.6 | 12.6 | 1.00 | 18.8 | b12x-N |
| mxfp8 | gu | 4096 | 64.7 | 66.6 | 1.03 | 51.4 | cudnn |
| mxfp8 | out | 1 | 13.6 | 13.7 | 1.01 | 39.1 | b12x-M |
| mxfp8 | out | 8 | 14.8 | 14.8 | 1.00 | 39.1 | b12x-M |
| mxfp8 | out | 32 | 15.3 | 15.4 | 1.00 | 39.2 | b12x-M |
| mxfp8 | out | 128 | 15.7 | 15.8 | 1.00 | 40.4 | b12x-M |
| mxfp8 | out | 1024 | 76.4 | 76.7 | 1.00 | 61.6 | cudnn |
| mxfp8 | out | 4096 | 250.9 | 250.9 | 1.00 | 229.9 | cudnn |
| mxfp8 | qkvz | 1 | 28.5 | 28.6 | 1.00 | 42.8 | b12x-M |
| mxfp8 | qkvz | 8 | 28.7 | 28.7 | 1.00 | 40.9 | b12x-M |
| mxfp8 | qkvz | 32 | 29.0 | 29.0 | 1.00 | 35.1 | b12x-M |
| mxfp8 | qkvz | 128 | 30.4 | 45.6 | 1.50 | 31.7 | b12x-M |
| mxfp8 | qkvz | 1024 | 171.3 | 179.3 | 1.05 | 157.7 | cudnn |
| mxfp8 | qkvz | 4096 | 635.6 | 643.7 | 1.01 | 535.0 | cudnn |
| nvfp4 | ba | 1 | 5.1 | 5.0 | 1.00 | 10.8 | b12x-N |
| nvfp4 | ba | 8 | 5.1 | 5.1 | 1.01 | 10.8 | b12x-M |
| nvfp4 | ba | 32 | 5.2 | 5.2 | 1.00 | 10.8 | b12x-M |
| nvfp4 | ba | 128 | 5.7 | 5.7 | 1.00 | 10.8 | b12x-M |
| nvfp4 | ba | 1024 | 9.9 | 9.8 | 1.00 | 10.9 | b12x-N |
| nvfp4 | ba | 4096 | 10.4 | 10.4 | 1.00 | 11.2 | b12x-N |
| nvfp4 | down | 1 | 3.0 | 3.0 | 0.99 | 5.8 | b12x-N |
| nvfp4 | down | 8 | 3.1 | 3.0 | 0.99 | 5.8 | b12x-N |
| nvfp4 | down | 32 | 3.0 | 3.1 | 1.02 | 5.8 | b12x-M |
| nvfp4 | down | 128 | 3.1 | 3.1 | 0.99 | 6.0 | b12x-N |
| nvfp4 | down | 1024 | 5.3 | 5.2 | 0.98 | 6.7 | b12x-N |
| nvfp4 | down | 4096 | 14.7 | 14.0 | 0.95 | 17.2 | b12x-N |
| nvfp4 | gu | 1 | 5.9 | 5.9 | 1.00 | 10.8 | b12x-M |
| nvfp4 | gu | 8 | 5.3 | 5.4 | 1.01 | 10.9 | b12x-M |
| nvfp4 | gu | 32 | 5.4 | 5.4 | 0.99 | 10.9 | b12x-N |
| nvfp4 | gu | 128 | 5.6 | 5.5 | 0.98 | 11.1 | b12x-N |
| nvfp4 | gu | 1024 | 10.6 | 10.5 | 0.99 | 11.4 | b12x-N |
| nvfp4 | gu | 4096 | 20.7 | 20.4 | 0.98 | 22.9 | b12x-N |
| nvfp4 | out | 1 | 12.1 | 12.1 | 1.00 | 18.3 | b12x-N |
| nvfp4 | out | 8 | 11.9 | 11.8 | 0.99 | 18.1 | b12x-N |
| nvfp4 | out | 32 | 11.9 | 11.9 | 1.00 | 18.0 | b12x-M |
| nvfp4 | out | 128 | 12.0 | 12.0 | 1.00 | 18.2 | b12x-M |
| nvfp4 | out | 1024 | 22.6 | 22.4 | 0.99 | 25.4 | b12x-N |
| nvfp4 | out | 4096 | 115.2 | 118.3 | 1.03 | 121.2 | b12x-M |
| nvfp4 | qkvz | 1 | 18.0 | 17.8 | 0.99 | 24.3 | b12x-N |
| nvfp4 | qkvz | 8 | 17.6 | 17.7 | 1.00 | 23.4 | b12x-M |
| nvfp4 | qkvz | 32 | 17.2 | 17.3 | 1.00 | 20.0 | b12x-M |
| nvfp4 | qkvz | 128 | 18.2 | 18.2 | 1.00 | 18.4 | b12x-M |
| nvfp4 | qkvz | 1024 | 85.2 | 87.8 | 1.03 | 86.8 | b12x-M |
| nvfp4 | qkvz | 4096 | 278.3 | 283.5 | 1.02 | 285.6 | b12x-M |

N-major more than 3% slower than M-major: [('mxfp8', 'gu', 1, 1.0346928746928747), ('mxfp8', 'qkvz', 128, 1.5000000000000002), ('mxfp8', 'qkvz', 1024, 1.0470889461114905), ('nvfp4', 'qkvz', 1024, 1.030809972871722)]

picked / fastest (fastest = min of b12x-M, b12x-N, cuDNN), geomean (worst):
  nvfp4 b12x-M  b12x always                1.006 (1.05)  n=30
  nvfp4 b12x-M  b12x M<=1024 else cuDNN    1.020 (1.23)  n=30
  nvfp4 b12x-M  cuDNN always               1.478 (2.14)  n=30
  nvfp4 b12x-N  b12x always                1.004 (1.03)  n=30
  nvfp4 b12x-N  b12x M<=1024 else cuDNN    1.019 (1.23)  n=30
  nvfp4 b12x-N  cuDNN always               1.478 (2.14)  n=30
  mxfp8 b12x-M  b12x always                1.042 (1.26)  n=24
  mxfp8 b12x-M  b12x M<=1024 else cuDNN    1.015 (1.24)  n=24
  mxfp8 b12x-M  cuDNN always               1.696 (3.55)  n=24
  mxfp8 b12x-N  b12x always                1.065 (1.50)  n=24
  mxfp8 b12x-N  b12x M<=1024 else cuDNN    1.035 (1.50)  n=24
  mxfp8 b12x-N  cuDNN always               1.696 (3.55)  n=24

rule 'N-major iff M > N':
  nvfp4: rule / M-major per case: best 0.95, worst 1.03, geomean 0.999
  nvfp4 b12x-rule b12x always                1.005 (1.03)  n=30
  nvfp4 b12x-rule b12x M<=1024 else cuDNN    1.020 (1.23)  n=30
  mxfp8: rule / M-major per case: best 1.00, worst 1.03, geomean 1.001
  mxfp8 b12x-rule b12x always                1.043 (1.30)  n=24
  mxfp8 b12x-rule b12x M<=1024 else cuDNN    1.015 (1.24)  n=24
