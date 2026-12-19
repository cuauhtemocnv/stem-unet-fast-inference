# GPU profile: NVIDIA H100 80GB HBM3, TensorRT 10.7.0, torch 2.5.1 (blur 00_01, member 0)

Per-layer times from TensorRT's IProfiler, which synchronises after every layer, so the layer sum exceeds the end-to-end time; shares are of the layer sum. Peaks used: H100 SXM5 dense, FP16 989 / INT8 1979 / TF32 495 TFLOP/s, HBM 3.35 TB/s, L2 50 MB.

## 1. Where the time goes (TensorRT engines)

| engine | batch | layers | end-to-end ms | CUDA Graph ms | layer sum ms | conv | quantize/reformat | upsample | maxpool |
|---|---|---|---|---|---|---|---|---|---|
| TF32 | 1 | 21 | 0.373 | 0.361 | 0.421 | 0.300 (71 %) | 0.058 (14 %) | 0.046 (11 %) | 0.017 (4 %) |
| FP16 | 1 | 19 | 0.215 | 0.201 | 0.263 | 0.196 (75 %) | 0.037 (14 %) | 0.017 (6 %) | 0.013 (5 %) |
| INT8 | 1 | 24 | 0.211 | 0.189 | 0.275 | 0.158 (57 %) | 0.087 (32 %) | 0.017 (6 %) | 0.013 (5 %) |
| TF32 | 32 | 21 | 7.173 | 7.160 | 7.208 | 4.646 (64 %) | 1.057 (15 %) | 1.175 (16 %) | 0.329 (5 %) |
| FP16 | 32 | 19 | 3.284 | 3.188 | 3.259 | 2.323 (71 %) | 0.575 (18 %) | 0.242 (7 %) | 0.119 (4 %) |
| INT8 | 32 | 24 | 2.765 | 2.740 | 2.823 | 1.447 (51 %) | 1.041 (37 %) | 0.239 (8 %) | 0.096 (3 %) |

## 2. TF32 engine, batch 32: every layer

| # | layer | in→out | ms | % | GFLOP | MB moved | TFLOP/s (% of peak) | GB/s (% of HBM) | FLOP/byte (ridge) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | reformat →/dconv_down1 (FP32/NCHW→FP32/NHWC) | FP32→FP32 | 0.085 | 1.2 | 0.0 | 197 | – | 2321 (69 %) | – |
| 1 | dconv_down1.conv1 | FP32→FP32 | 0.468 | 6.5 | 28.3 | 429 | 60 (12 %) | 917 (27 %) | 66 (148) |
| 2 | dconv_down1.conv2 | FP32→FP32 | 0.441 | 6.1 | 95.3 | 662 | 216 (44 %) | 1502 (45 %) | 144 (148) |
| 3 | maxpool_1 | FP32→FP32 | 0.217 | 3.0 | 0.0 | 413 | – | 1907 (57 %) | – |
| 4 | dconv_down2.conv1 | FP32→FP32 | 0.145 | 2.0 | 47.2 | 246 | 326 (66 %) | 1698 (51 %) | 192 (148) |
| 5 | dconv_down2.conv2 | FP32→FP32 | 0.260 | 3.6 | 94.4 | 328 | 364 (73 %) | 1263 (38 %) | 288 (148) |
| 6 | maxpool_2 | FP32→FP32 | 0.113 | 1.6 | 0.0 | 205 | – | 1816 (54 %) | – |
| 7 | dconv_down3.conv1 | FP32→FP32 | 0.123 | 1.7 | 47.2 | 123 | 384 (78 %) | 1004 (30 %) | 382 (148) |
| 8 | dconv_down3.conv2 | FP32→FP32 | 0.241 | 3.3 | 94.4 | 165 | 392 (79 %) | 685 (20 %) | 572 (148) |
| 9 | reformat →/Resize (FP32/NHWC→FP32/NCHW) | FP32→FP32 | 0.064 | 0.9 | 0.0 | 164 | – | 2566 (77 %) | – |
| 10 | upsample_1 | FP32→FP32 | 0.391 | 5.4 | 0.0 | 410 | – | 1048 (31 %) | – |
| 11 | reformat (FP32/NCHW→FP32/NHWC) | FP32→FP32 | 0.234 | 3.3 | 0.0 | 655 | – | 2795 (83 %) | – |
| 12 | dconv_up2.conv1 | FP32→FP32 | 0.833 | 11.6 | 283.1 | 656 | 340 (69 %) | 788 (24 %) | 431 (148) |
| 13 | dconv_up2.conv2 | FP32→FP32 | 0.261 | 3.6 | 94.4 | 328 | 362 (73 %) | 1258 (38 %) | 288 (148) |
| 14 | reformat →/Resize_1 (FP32/NHWC→FP32/NCHW) | FP32→FP32 | 0.119 | 1.7 | 0.0 | 328 | – | 2751 (82 %) | – |
| 15 | upsample_2 | FP32→FP32 | 0.784 | 10.9 | 0.0 | 826 | – | 1053 (31 %) | – |
| 16 | reformat (FP32/NCHW→FP32/NHWC) | FP32→FP32 | 0.468 | 6.5 | 0.0 | 1324 | – | 2831 (84 %) | – |
| 17 | dconv_up1.conv1 | FP32→FP32 | 1.282 | 17.8 | 286.0 | 1324 | 223 (45 %) | 1033 (31 %) | 216 (148) |
| 18 | dconv_up1.conv2 | FP32→FP32 | 0.442 | 6.1 | 95.3 | 662 | 216 (44 %) | 1499 (45 %) | 144 (148) |
| 19 | conv_last | FP32→FP32 | 0.152 | 2.1 | 3.1 | 429 | 21 (4 %) | 2832 (85 %) | 7 (148) |
| 20 | reformat →/conv_last (FP32/NHWC→FP32/NCHW) | FP32→FP32 | 0.087 | 1.2 | 0.0 | 197 | – | 2246 (67 %) | – |

## 2. FP16 engine, batch 32: every layer

| # | layer | in→out | ms | % | GFLOP | MB moved | TFLOP/s (% of peak) | GB/s (% of HBM) | FLOP/byte (ridge) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | reformat →/dconv_down1 (FP32/NCHW→FP16/NHWC8) | FP32→FP16 | 0.081 | 2.5 | 0.0 | 160 | – | 1970 (59 %) | – |
| 1 | dconv_down1.conv1 | FP16→FP16 | 0.206 | 6.3 | 28.3 | 228 | 137 (14 %) | 1102 (33 %) | 124 (295) |
| 2 | dconv_down1.conv2 | FP16→FP16 | 0.220 | 6.8 | 95.3 | 331 | 433 (44 %) | 1503 (45 %) | 288 (295) |
| 3 | maxpool_1 | FP16→FP16 | 0.076 | 2.3 | 0.0 | 206 | – | 2711 (81 %) | – |
| 4 | dconv_down2.conv1 | FP16→FP16 | 0.082 | 2.5 | 47.2 | 123 | 578 (58 %) | 1508 (45 %) | 384 (295) |
| 5 | dconv_down2.conv2 | FP16→FP16 | 0.152 | 4.7 | 94.4 | 164 | 620 (63 %) | 1079 (32 %) | 575 (295) |
| 6 | maxpool_2 | FP16→FP16 | 0.042 | 1.3 | 0.0 | 102 | – | 2411 (72 %) | – |
| 7 | dconv_down3.conv1 | FP16→FP16 | 0.068 | 2.1 | 47.2 | 62 | 694 (70 %) | 912 (27 %) | 761 (295) |
| 8 | dconv_down3.conv2 | FP16→FP16 | 0.123 | 3.8 | 94.4 | 83 | 765 (77 %) | 674 (20 %) | 1136 (295) |
| 9 | upsample_1 | FP16→FP16 | 0.082 | 2.5 | 0.0 | 205 | – | 2494 (74 %) | – |
| 10 | reformat (FP16/NHWC8→FP16/NHWC8) | FP16→FP16 | 0.143 | 4.4 | 0.0 | 328 | – | 2295 (69 %) | – |
| 11 | dconv_up2.conv1 | FP16→FP16 | 0.413 | 12.7 | 283.1 | 329 | 686 (69 %) | 796 (24 %) | 862 (295) |
| 12 | dconv_up2.conv2 | FP16→FP16 | 0.146 | 4.5 | 94.4 | 164 | 645 (65 %) | 1121 (33 %) | 575 (295) |
| 13 | upsample_2 | FP16→FP16 | 0.160 | 4.9 | 0.0 | 413 | – | 2580 (77 %) | – |
| 14 | reformat (FP16/NHWC8→FP16/NHWC8) | FP16→FP16 | 0.282 | 8.6 | 0.0 | 662 | – | 2350 (70 %) | – |
| 15 | dconv_up1.conv1 | FP16→FP16 | 0.602 | 18.5 | 286.0 | 662 | 475 (48 %) | 1099 (33 %) | 432 (295) |
| 16 | dconv_up1.conv2 | FP16→FP16 | 0.221 | 6.8 | 95.3 | 331 | 432 (44 %) | 1500 (45 %) | 288 (295) |
| 17 | conv_last | FP16→FP16 | 0.089 | 2.7 | 3.1 | 228 | 35 (4 %) | 2546 (76 %) | 14 (295) |
| 18 | reformat →/conv_last (FP16/NHWC8→FP32/NCHW) | FP16→FP32 | 0.069 | 2.1 | 0.0 | 160 | – | 2315 (69 %) | – |

## 2. INT8 engine, batch 32: every layer

| # | layer | in→out | ms | % | GFLOP | MB moved | TFLOP/s (% of peak) | GB/s (% of HBM) | FLOP/byte (ridge) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | quantize→dconv_down1 (FP32/NCHW→INT8/NC/32HW32) | FP32→INT8 | 0.092 | 3.3 | 0.0 | 140 | – | 1520 (45 %) | – |
| 1 | dconv_down1.conv1 | INT8→INT8 | 0.073 | 2.6 | 28.3 | 124 | 388 (20 %) | 1702 (51 %) | 228 (591) |
| 2 | dconv_down1.conv2 | INT8→FP16 | 0.194 | 6.9 | 95.3 | 248 | 491 (25 %) | 1279 (38 %) | 384 (591) |
| 3 | quantize→maxpool (FP16/NC/32HW32→INT8/NC/32HW32) | FP16→INT8 | 0.134 | 4.7 | 0.0 | 248 | – | 1859 (56 %) | – |
| 4 | maxpool_1 | INT8→INT8 | 0.061 | 2.2 | 0.0 | 103 | – | 1682 (50 %) | – |
| 5 | dconv_down2.conv1 | INT8→INT8 | 0.051 | 1.8 | 47.2 | 62 | 932 (47 %) | 1215 (36 %) | 767 (591) |
| 6 | dconv_down2.conv2 | INT8→FP16 | 0.132 | 4.7 | 94.4 | 123 | 714 (36 %) | 931 (28 %) | 767 (591) |
| 7 | quantize→maxpool (FP16/NC/32HW32→INT8/NC/32HW32) | FP16→INT8 | 0.071 | 2.5 | 0.0 | 123 | – | 1737 (52 %) | – |
| 8 | maxpool_2 | INT8→INT8 | 0.035 | 1.2 | 0.0 | 51 | – | 1471 (44 %) | – |
| 9 | dconv_down3.conv1 | INT8→INT8 | 0.044 | 1.6 | 47.2 | 31 | 1072 (54 %) | 705 (21 %) | 1521 (591) |
| 10 | dconv_down3.conv2 | INT8→FP32 | 0.104 | 3.7 | 94.4 | 103 | 905 (46 %) | 988 (29 %) | 916 (591) |
| 11 | reformat →/Resize (FP32/NCHW→FP16/NHWC8) | FP32→FP16 | 0.051 | 1.8 | 0.0 | 123 | – | 2400 (72 %) | – |
| 12 | upsample_1 | FP16→FP16 | 0.082 | 2.9 | 0.0 | 205 | – | 2513 (75 %) | – |
| 13 | quantize→dconv_up2 (FP16/NC/32HW32→INT8/NC/32HW32) | FP16→INT8 | 0.072 | 2.5 | 0.0 | 123 | – | 1716 (51 %) | – |
| 14 | quantize→dconv_up2 (FP16/NHWC8→INT8/NC/32HW32) | FP16→INT8 | 0.139 | 4.9 | 0.0 | 246 | – | 1774 (53 %) | – |
| 15 | dconv_up2.conv1 | INT8→INT8 | 0.214 | 7.6 | 283.1 | 164 | 1325 (67 %) | 769 (23 %) | 1723 (591) |
| 16 | dconv_up2.conv2 | INT8→FP16 | 0.132 | 4.7 | 94.4 | 123 | 713 (36 %) | 930 (28 %) | 767 (591) |
| 17 | reformat →/Resize_1 (FP16/NC/32HW32→FP16/NHWC8) | FP16→FP16 | 0.080 | 2.8 | 0.0 | 164 | – | 2055 (61 %) | – |
| 18 | upsample_2 | FP16→FP16 | 0.158 | 5.6 | 0.0 | 413 | – | 2621 (78 %) | – |
| 19 | quantize→dconv_up1 (FP16/NC/32HW32→INT8/NC/32HW32) | FP16→INT8 | 0.134 | 4.7 | 0.0 | 248 | – | 1852 (55 %) | – |
| 20 | quantize→dconv_up1 (FP16/NHWC8→INT8/NC/32HW32) | FP16→INT8 | 0.270 | 9.5 | 0.0 | 496 | – | 1842 (55 %) | – |
| 21 | dconv_up1.conv1 | INT8→INT8 | 0.294 | 10.4 | 286.0 | 331 | 971 (49 %) | 1124 (34 %) | 864 (591) |
| 22 | dconv_up1.conv2 | INT8→INT8 | 0.118 | 4.2 | 95.3 | 166 | 811 (41 %) | 1408 (42 %) | 576 (591) |
| 23 | conv_last | INT8→FP32 | 0.091 | 3.2 | 3.1 | 181 | 34 (2 %) | 1980 (59 %) | 17 (591) |

## 3. INT8 vs FP16 conv by conv, batch 1

| conv | GFLOP | FP16 ms | FP16 TFLOP/s | INT8 ms | INT8 TOP/s | INT8 speed-up |
|---|---|---|---|---|---|---|
| dconv_down1.conv1 | 0.9 | 0.015 | 57 | 0.008 | 106 | 1.85× |
| dconv_down1.conv2 | 3.0 | 0.018 | 170 | 0.016 | 182 | 1.07× |
| dconv_down2.conv1 | 1.5 | 0.013 | 112 | 0.011 | 133 | 1.18× |
| dconv_down2.conv2 | 2.9 | 0.014 | 207 | 0.014 | 212 | 1.03× |
| dconv_down3.conv1 | 1.5 | 0.014 | 105 | 0.011 | 132 | 1.26× |
| dconv_down3.conv2 | 2.9 | 0.019 | 158 | 0.014 | 218 | 1.38× |
| dconv_up2.conv1 | 8.8 | 0.027 | 330 | 0.025 | 354 | 1.07× |
| dconv_up2.conv2 | 2.9 | 0.015 | 193 | 0.014 | 211 | 1.09× |
| dconv_up1.conv1 | 8.9 | 0.034 | 260 | 0.020 | 447 | 1.72× |
| dconv_up1.conv2 | 3.0 | 0.017 | 173 | 0.011 | 278 | 1.61× |
| conv_last | 0.1 | 0.009 | 11 | 0.014 | 7 | 0.68× |

| class | FP16 ms | INT8 ms | Δ ms |
|---|---|---|---|
| conv | 0.196 | 0.158 | -0.038 |
| quantize/reformat | 0.037 | 0.087 | +0.050 |
| upsample | 0.017 | 0.017 | +0.000 |
| maxpool | 0.013 | 0.013 | +0.001 |

## 3. INT8 vs FP16 conv by conv, batch 32

| conv | GFLOP | FP16 ms | FP16 TFLOP/s | INT8 ms | INT8 TOP/s | INT8 speed-up |
|---|---|---|---|---|---|---|
| dconv_down1.conv1 | 28.3 | 0.206 | 137 | 0.073 | 388 | 2.83× |
| dconv_down1.conv2 | 95.3 | 0.220 | 433 | 0.194 | 491 | 1.13× |
| dconv_down2.conv1 | 47.2 | 0.082 | 578 | 0.051 | 932 | 1.61× |
| dconv_down2.conv2 | 94.4 | 0.152 | 620 | 0.132 | 714 | 1.15× |
| dconv_down3.conv1 | 47.2 | 0.068 | 694 | 0.044 | 1072 | 1.55× |
| dconv_down3.conv2 | 94.4 | 0.123 | 765 | 0.104 | 905 | 1.18× |
| dconv_up2.conv1 | 283.1 | 0.413 | 686 | 0.214 | 1325 | 1.93× |
| dconv_up2.conv2 | 94.4 | 0.146 | 645 | 0.132 | 713 | 1.11× |
| dconv_up1.conv1 | 286.0 | 0.602 | 475 | 0.294 | 971 | 2.05× |
| dconv_up1.conv2 | 95.3 | 0.221 | 432 | 0.118 | 811 | 1.88× |
| conv_last | 3.1 | 0.089 | 35 | 0.091 | 34 | 0.98× |

| class | FP16 ms | INT8 ms | Δ ms |
|---|---|---|---|
| conv | 2.323 | 1.447 | -0.876 |
| quantize/reformat | 0.575 | 1.041 | +0.466 |
| upsample | 0.242 | 0.239 | -0.003 |
| maxpool | 0.119 | 0.096 | -0.022 |

## 4. End-to-end latency, plain vs CUDA Graph replay (ms per batch)

| backend | b1 plain | b1 graph | b32 plain | b32 graph |
|---|---|---|---|---|
| pytorch_fp32 | 2.436 | 2.391 | 37.173 | 36.889 |
| pytorch_amp | 0.832 | 0.727 | 16.335 | 16.197 |
| trt_tf32 | 0.373 | 0.361 | 7.173 | 7.160 |
| trt_fp16 | 0.215 | 0.201 | 3.284 | 3.188 |
| trt_int8 | 0.211 | 0.189 | 2.765 | 2.740 |

## 5. PyTorch: GPU kernel time by class (ms per forward; torch.profiler)

| backend | kernels/forward | total ms | conv | conv (FFT algorithm) | batchnorm | elementwise (ReLU/add) | upsample | maxpool | concat | copy/layout | other |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pytorch_fp32_b1 | 48 | 2.35 | 2.01 (86 %) | – | 0.11 (5 %) | 0.10 (4 %) | 0.08 (3 %) | 0.01 (1 %) | 0.03 (1 %) | – | – |
| pytorch_amp_b1 | 112 | 0.70 | 0.15 (21 %) | – | 0.11 (15 %) | 0.21 (30 %) | 0.08 (12 %) | 0.02 (2 %) | – | 0.11 (16 %) | 0.02 (3 %) |
| pytorch_fp32_b32 | 205 | 42.31 | 24.95 (59 %) | 5.91 (14 %) | 1.91 (5 %) | 3.33 (8 %) | 4.80 (11 %) | 0.38 (1 %) | 1.03 (2 %) | – | 0.00 (0 %) |
| pytorch_amp_b32 | 119 | 16.31 | 2.40 (15 %) | – | 1.26 (8 %) | 5.06 (31 %) | 4.80 (29 %) | 0.37 (2 %) | – | 2.40 (15 %) | 0.03 (0 %) |

## 6. Nsight Systems timeline (nsys_22401157.sqlite; 20 iterations per range)

| range | wall ms / iter | GPU busy ms / iter | GPU busy % | kernels / iter | mean kernel µs | top kernel (share) |
|---|---|---|---|---|---|---|
| pytorch_fp32_b1 | 2.459 | 2.385 | 97 % | 48 | 49.7 | implicit_convolve_sgemm (66 %) |
| pytorch_amp_b1 | 1.167 | 0.679 | 58 % | 105 | 6.5 | unrolled_elementwise_kernel (18 %) |
| trt_tf32_b1 | 0.385 | 0.340 | 88 % | 21 | 16.2 | sm90_xmma_fprop_implicit_gemm_f32f32_tf32f32_ (28 %) |
| trt_fp16_b1 | 0.221 | 0.192 | 87 % | 19 | 10.1 | sm90_xmma_fprop_implicit_gemm_f16f16_f16f16_f (30 %) |
| trt_int8_b1 | 0.216 | 0.179 | 83 % | 24 | 7.4 | permutationKernelPLC3 (27 %) |
| pytorch_fp32_b32 | 37.088 | 36.853 | 99 % | 205 | 206.3 | sm80_xmma_fprop_implicit_gemm_f32f32_f32f32_f (41 %) |
| pytorch_amp_b32 | 16.485 | 16.250 | 99 % | 110 | 147.7 | upsample_bilinear2d_out_frame (30 %) |
| trt_tf32_b32 | 7.199 | 7.136 | 99 % | 21 | 339.8 | sm90_xmma_fprop_implicit_gemm_f32f32_tf32f32_ (30 %) |
| trt_fp16_b32 | 3.239 | 3.180 | 98 % | 19 | 167.4 | sm90_xmma_fprop_implicit_gemm_f16f16_f16f16_f (32 %) |
| trt_int8_b32 | 2.840 | 2.781 | 98 % | 24 | 115.9 | permutationKernelPLC3 (37 %) |

## 7. Nsight Compute hardware counters (ncu_22401157.ncu-rep; one forward per range)

Throughput as % of the H100 peak, per kernel. Bound: compute if SM ≥ memory throughput, memory otherwise; latency/occupancy if neither reaches 60 % (the kernel cannot fill the GPU). 'memory %' is the busiest memory unit (L1/shared, L2 or DRAM); DRAM % = measured DRAM bytes / kernel time / 3.35 TB/s. Nsight Compute locks the clocks to base frequency, so its kernel times are a little longer than in the timing runs.

| range | kernels | GPU µs (sum) | time-weighted SM % | tensor-pipe % | memory % | DRAM % | compute-bound | memory-bound | latency-bound |
|---|---|---|---|---|---|---|---|---|---|
| pytorch_fp32_b1 | 48 | 3160 | 38 | 0 | 37 | 4 | 20 % | 0 % | 80 % |
| trt_fp16_b1 | 19 | 262 | 28 | 19 | 28 | 10 | 0 % | 0 % | 100 % |
| trt_int8_b1 | 24 | 261 | 26 | 12 | 21 | 8 | 0 % | 0 % | 100 % |
| pytorch_fp32_b32 | 58 | 49231 | 69 | 0 | 46 | 14 | 66 % | 18 % | 16 % |
| trt_fp16_b32 | 19 | 3433 | 70 | 48 | 74 | 40 | 37 % | 63 % | 0 % |
| trt_int8_b32 | 24 | 3246 | 71 | 32 | 57 | 37 | 71 % | 27 % | 3 % |

### pytorch_fp32_b32: per kernel

| # | kernel | µs | SM % | tensor % | memory % | DRAM % | L2 % | DRAM MB | bound |
|---|---|---|---|---|---|---|---|---|---|
| 0 | sm80_xmma_fprop_implicit_gemm_f32f32_f32f32_f32_nchwkcrs_nch | 1010.8 | 82 | 0 | 40 | 12 | 16 | 408 | compute |
| 1 | elementwise_kernel | 294.8 | 73 | 4 | 65 | 65 | 60 | 640 | compute |
| 2 | bn_fw_inf_1C11_kernel_NCHW | 297.4 | 19 | 0 | 66 | 66 | 71 | 655 | memory |
| 3 | vectorized_elementwise_kernel | 214.2 | 26 | 0 | 89 | 89 | 81 | 642 | memory |
| 4 | sm80_xmma_fprop_implicit_gemm_f32f32_f32f32_f32_nchwkcrs_nch | 2889.0 | 86 | 0 | 42 | 7 | 10 | 646 | compute |
| 5 | elementwise_kernel | 295.3 | 73 | 4 | 65 | 65 | 60 | 640 | compute |
| 6 | bn_fw_inf_1C11_kernel_NCHW | 295.1 | 19 | 0 | 66 | 66 | 72 | 654 | memory |
| 7 | vectorized_elementwise_kernel | 214.1 | 26 | 0 | 90 | 90 | 81 | 643 | memory |
| 8 | max_pool_forward_nchw | 296.4 | 81 | 1 | 57 | 57 | 59 | 562 | compute |
| 9 | sm80_xmma_fprop_implicit_gemm_f32f32_f32f32_f32_nchwkcrs_nch | 1450.8 | 85 | 0 | 41 | 5 | 9 | 226 | compute |
| 10 | elementwise_kernel | 147.2 | 73 | 4 | 62 | 62 | 60 | 305 | compute |
| 11 | bn_fw_inf_1C11_kernel_NCHW | 135.9 | 22 | 0 | 69 | 69 | 70 | 312 | memory |
| 12 | vectorized_elementwise_kernel | 106.0 | 26 | 0 | 87 | 87 | 80 | 309 | memory |
| 13 | sm80_xmma_fprop_implicit_gemm_f32f32_f32f32_f32_nchwkcrs_nch | 2810.4 | 86 | 0 | 42 | 3 | 8 | 314 | compute |
| 14 | elementwise_kernel | 147.2 | 73 | 4 | 62 | 62 | 59 | 305 | compute |
| 15 | bn_fw_inf_1C11_kernel_NCHW | 135.7 | 22 | 0 | 69 | 69 | 71 | 312 | memory |
| 16 | vectorized_elementwise_kernel | 104.2 | 26 | 0 | 88 | 88 | 82 | 309 | memory |
| 17 | max_pool_forward_nchw | 149.8 | 80 | 1 | 54 | 54 | 58 | 273 | compute |
| 18 | kern_precompute_indices | 2.6 | 0 | 0 | 12 | 0 | 14 | 0 | latency/occupancy |
| 19 | precomputed_convolve_sgemm | 1580.1 | 68 | 0 | 87 | 3 | 26 | 173 | memory |
| 20 | implicit_convolve_sgemm | 204.5 | 13 | 0 | 15 | 1 | 3 | 4 | latency/occupancy |
| 21 | implicit_convolve_sgemm | 204.0 | 13 | 0 | 15 | 1 | 3 | 4 | latency/occupancy |
| 22 | implicit_convolve_sgemm | 232.1 | 11 | 0 | 14 | 5 | 8 | 42 | latency/occupancy |
| 23 | implicit_convolve_sgemm | 231.5 | 11 | 0 | 14 | 5 | 7 | 42 | latency/occupancy |
| 24 | elementwise_kernel | 73.5 | 72 | 4 | 57 | 57 | 59 | 141 | compute |
| 25 | bn_fw_inf_1C11_kernel_NCHW | 69.0 | 30 | 0 | 64 | 64 | 72 | 149 | memory |
| 26 | vectorized_elementwise_kernel | 52.3 | 26 | 0 | 82 | 82 | 81 | 144 | memory |
| 27 | kern_precompute_indices | 2.7 | 1 | 0 | 12 | 0 | 14 | 0 | latency/occupancy |
| 28 | precomputed_convolve_sgemm | 3084.0 | 69 | 0 | 89 | 3 | 24 | 259 | memory |
| 29 | implicit_convolve_sgemm | 403.5 | 13 | 0 | 15 | 0 | 2 | 7 | latency/occupancy |
| 30 | implicit_convolve_sgemm | 402.5 | 13 | 0 | 15 | 0 | 2 | 7 | latency/occupancy |
| 31 | implicit_convolve_sgemm | 442.1 | 11 | 0 | 14 | 4 | 7 | 61 | latency/occupancy |
| 32 | implicit_convolve_sgemm | 442.8 | 11 | 0 | 14 | 4 | 6 | 61 | latency/occupancy |
| 33 | elementwise_kernel | 73.9 | 72 | 4 | 57 | 57 | 59 | 142 | compute |
| 34 | bn_fw_inf_1C11_kernel_NCHW | 69.9 | 29 | 0 | 63 | 64 | 71 | 149 | memory |
| 35 | vectorized_elementwise_kernel | 51.3 | 27 | 0 | 84 | 84 | 81 | 144 | memory |
| 36 | upsample_bilinear2d_out_frame | 3313.2 | 2 | 0 | 4 | 4 | 4 | 389 | latency/occupancy |
| 37 | CatArrayBatchedCopy_aligned16_contig | 341.7 | 78 | 1 | 84 | 84 | 79 | 966 | memory |
| 38 | sm80_xmma_fprop_implicit_gemm_f32f32_f32f32_f32_nchwkcrs_nch | 7869.9 | 91 | 0 | 44 | 3 | 9 | 670 | compute |
| 39 | elementwise_kernel | 146.6 | 73 | 4 | 62 | 62 | 60 | 305 | compute |
| 40 | bn_fw_inf_1C11_kernel_NCHW | 136.0 | 22 | 0 | 69 | 69 | 71 | 312 | memory |
| 41 | vectorized_elementwise_kernel | 106.3 | 26 | 0 | 87 | 87 | 80 | 308 | memory |
| 42 | sm80_xmma_fprop_implicit_gemm_f32f32_f32f32_f32_nchwkcrs_nch | 2809.6 | 86 | 0 | 42 | 3 | 8 | 314 | compute |
| 43 | elementwise_kernel | 146.7 | 73 | 4 | 62 | 62 | 59 | 305 | compute |
| 44 | bn_fw_inf_1C11_kernel_NCHW | 136.3 | 22 | 0 | 68 | 68 | 70 | 312 | memory |
| 45 | vectorized_elementwise_kernel | 105.4 | 26 | 0 | 87 | 87 | 81 | 308 | memory |
| 46 | upsample_bilinear2d_out_frame | 1776.4 | 8 | 0 | 15 | 14 | 16 | 805 | latency/occupancy |
| 47 | CatArrayBatchedCopy_aligned16_contig | 690.8 | 78 | 1 | 85 | 85 | 79 | 1969 | memory |
| 48 | sm80_xmma_fprop_implicit_gemm_f32f32_f32f32_f32_nchwkcrs_nch | 8137.6 | 90 | 0 | 43 | 5 | 10 | 1325 | compute |
| 49 | elementwise_kernel | 295.1 | 73 | 4 | 65 | 65 | 60 | 640 | compute |
| 50 | bn_fw_inf_1C11_kernel_NCHW | 294.4 | 19 | 0 | 66 | 66 | 72 | 655 | memory |
| 51 | vectorized_elementwise_kernel | 214.5 | 26 | 0 | 89 | 89 | 81 | 642 | memory |
| 52 | sm80_xmma_fprop_implicit_gemm_f32f32_f32f32_f32_nchwkcrs_nch | 2890.2 | 86 | 0 | 42 | 7 | 10 | 646 | compute |
| 53 | elementwise_kernel | 295.3 | 73 | 4 | 65 | 65 | 61 | 640 | compute |
| 54 | bn_fw_inf_1C11_kernel_NCHW | 296.4 | 19 | 0 | 66 | 66 | 72 | 656 | memory |
| 55 | vectorized_elementwise_kernel | 214.3 | 26 | 0 | 89 | 89 | 82 | 642 | memory |
| 56 | sm80_xmma_fprop_implicit_gemm_f32f32_f32f32_f32_nchwkcrs_nch | 310.1 | 80 | 0 | 53 | 41 | 49 | 422 | compute |
| 57 | elementwise_kernel | 87.7 | 73 | 4 | 59 | 59 | 60 | 174 | compute |

### trt_fp16_b32: per kernel

| # | layer | µs | SM % | tensor % | memory % | DRAM % | L2 % | DRAM MB | bound |
|---|---|---|---|---|---|---|---|---|---|
| 0 | reformat →/dconv_down1 (FP32/NCHW→FP16/NHWC8) | 86.3 | 77 | 1 | 52 | 52 | 61 | 150 | compute |
| 1 | dconv_down1.conv1 | 242.6 | 38 | 38 | 72 | 25 | 39 | 206 | memory |
| 2 | dconv_down1.conv2 | 240.1 | 53 | 53 | 80 | 39 | 80 | 315 | memory |
| 3 | maxpool_1 | 68.3 | 64 | 0 | 87 | 87 | 84 | 199 | memory |
| 4 | dconv_down2.conv1 | 80.7 | 78 | 78 | 69 | 38 | 60 | 102 | compute |
| 5 | dconv_down2.conv2 | 144.5 | 90 | 90 | 74 | 31 | 74 | 148 | compute |
| 6 | maxpool_2 | 35.6 | 62 | 0 | 81 | 81 | 79 | 96 | memory |
| 7 | dconv_down3.conv1 | 75.2 | 83 | 83 | 67 | 16 | 68 | 41 | compute |
| 8 | dconv_down3.conv2 | 145.4 | 88 | 88 | 69 | 14 | 58 | 68 | compute |
| 9 | upsample_1 | 92.2 | 77 | 1 | 59 | 59 | 73 | 183 | compute |
| 10 | reformat (FP16/NHWC8→FP16/NHWC8) | 151.8 | 78 | 1 | 62 | 62 | 71 | 313 | compute |
| 11 | dconv_up2.conv1 | 406.8 | 92 | 92 | 93 | 24 | 84 | 321 | memory |
| 12 | dconv_up2.conv2 | 169.6 | 76 | 76 | 81 | 26 | 69 | 148 | memory |
| 13 | upsample_2 | 185.4 | 78 | 1 | 63 | 63 | 73 | 390 | compute |
| 14 | reformat (FP16/NHWC8→FP16/NHWC8) | 303.3 | 79 | 1 | 64 | 64 | 71 | 648 | compute |
| 15 | dconv_up1.conv1 | 610.9 | 62 | 62 | 73 | 32 | 73 | 655 | memory |
| 16 | dconv_up1.conv2 | 239.6 | 53 | 53 | 79 | 39 | 79 | 315 | memory |
| 17 | conv_last | 87.1 | 46 | 12 | 75 | 75 | 74 | 218 | memory |
| 18 | reformat →/conv_last (FP16/NHWC8→FP32/NCHW) | 67.8 | 56 | 0 | 63 | 62 | 79 | 142 | memory |

### trt_int8_b32: per kernel

| # | layer | µs | SM % | tensor % | memory % | DRAM % | L2 % | DRAM MB | bound |
|---|---|---|---|---|---|---|---|---|---|
| 0 | quantize→dconv_down1 (FP32/NCHW→INT8/NC/32HW32) | 100.7 | 85 | 1 | 43 | 39 | 46 | 131 | compute |
| 1 | dconv_down1.conv1 | 84.2 | 59 | 59 | 48 | 37 | 48 | 104 | latency/occupancy |
| 2 | dconv_down1.conv2 | 236.9 | 43 | 39 | 70 | 29 | 35 | 228 | memory |
| 3 | quantize→maxpool (FP16/NC/32HW32→INT8/NC/32HW32) | 154.5 | 79 | 0 | 46 | 46 | 49 | 238 | compute |
| 4 | maxpool_1 | 65.1 | 76 | 0 | 45 | 45 | 52 | 98 | compute |
| 5 | dconv_down2.conv1 | 52.0 | 59 | 59 | 60 | 24 | 61 | 41 | memory |
| 6 | dconv_down2.conv2 | 160.5 | 57 | 57 | 72 | 19 | 26 | 102 | memory |
| 7 | quantize→maxpool (FP16/NC/32HW32→INT8/NC/32HW32) | 79.5 | 77 | 0 | 42 | 42 | 46 | 113 | compute |
| 8 | maxpool_2 | 35.0 | 71 | 0 | 40 | 40 | 48 | 47 | compute |
| 9 | dconv_down3.conv1 | 49.5 | 63 | 63 | 56 | 7 | 37 | 12 | compute |
| 10 | dconv_down3.conv2 | 113.6 | 55 | 55 | 61 | 22 | 61 | 82 | memory |
| 11 | reformat →/Resize (FP32/NCHW→FP16/NHWC8) | 47.5 | 70 | 2 | 71 | 71 | 83 | 113 | memory |
| 12 | upsample_1 | 93.1 | 77 | 1 | 59 | 59 | 72 | 182 | compute |
| 13 | quantize→dconv_up2 (FP16/NC/32HW32→INT8/NC/32HW32) | 79.9 | 77 | 0 | 42 | 42 | 45 | 113 | compute |
| 14 | quantize→dconv_up2 (FP16/NHWC8→INT8/NC/32HW32) | 155.7 | 79 | 0 | 45 | 45 | 54 | 237 | compute |
| 15 | dconv_up2.conv1 | 227.6 | 82 | 82 | 69 | 21 | 69 | 157 | compute |
| 16 | dconv_up2.conv2 | 162.2 | 57 | 57 | 72 | 19 | 25 | 102 | memory |
| 17 | reformat →/Resize_1 (FP16/NC/32HW32→FP16/NHWC8) | 92.7 | 82 | 1 | 48 | 48 | 55 | 149 | compute |
| 18 | upsample_2 | 184.8 | 78 | 1 | 63 | 63 | 73 | 390 | compute |
| 19 | quantize→dconv_up1 (FP16/NC/32HW32→INT8/NC/32HW32) | 155.7 | 79 | 0 | 46 | 46 | 49 | 238 | compute |
| 20 | quantize→dconv_up1 (FP16/NHWC8→INT8/NC/32HW32) | 307.1 | 80 | 0 | 47 | 47 | 55 | 488 | compute |
| 21 | dconv_up1.conv1 | 367.0 | 81 | 81 | 61 | 26 | 37 | 324 | compute |
| 22 | dconv_up1.conv2 | 143.4 | 70 | 70 | 54 | 31 | 40 | 150 | compute |
| 23 | conv_last | 97.6 | 42 | 4 | 68 | 50 | 80 | 162 | memory |
