## FP32 vs INT8, per blur range (mean over the 3 ensemble members; each on its own test windows)

| blur σ (Å) | model | Dice @0.5 | ΔDice vs FP32 | prob. MAE | mask IoU vs FP32 | size (MB) | CPU ms, batch 1, 16 threads | speed-up | CPU ms, 1 thread |
|---|---|---|---|---|---|---|---|---|---|
| 0.01–0.10 | FP32 | 0.5613 | – | – | – | 7.62 | 52 | 1.00× | 277 |
| | int8_all | 0.5039 | -0.0574 | 1.4e-03 | 0.844 | 1.94 | 9 | 5.90× | 73 |
| | int8_mixed | 0.5584 | -0.0029 | 8.2e-04 | 0.939 | 1.97 | 9 | 5.62× | 80 |
| 0.10–0.20 | FP32 | 0.6387 | – | – | – | 7.62 | 52 | 1.00× | 304 |
| | int8_all | 0.6283 | -0.0104 | 6.2e-04 | 0.939 | 1.94 | 12 | 4.40× | 72 |
| | int8_mixed | 0.6386 | -0.0000 | 4.9e-04 | 0.955 | 1.97 | 10 | 5.17× | 90 |
| 0.20–0.30 | FP32 | 0.5618 | – | – | – | 7.62 | 39 | 1.00× | 288 |
| | int8_all | 0.5439 | -0.0178 | 9.0e-04 | 0.925 | 1.94 | 10 | 3.78× | 71 |
| | int8_mixed | 0.5615 | -0.0003 | 7.1e-04 | 0.948 | 1.97 | 11 | 3.53× | 88 |
| 0.30–0.40 | FP32 | 0.4941 | – | – | – | 7.62 | 53 | 1.00× | 305 |
| | int8_all | 0.4822 | -0.0119 | 9.2e-04 | 0.931 | 1.94 | 9 | 6.04× | 74 |
| | int8_mixed | 0.4936 | -0.0005 | 6.6e-04 | 0.953 | 1.97 | 11 | 4.96× | 91 |
| 0.40–0.50 | FP32 | 0.5369 | – | – | – | 7.62 | 32 | 1.00× | 280 |
| | int8_all | 0.5223 | -0.0146 | 8.6e-04 | 0.927 | 1.94 | 9 | 3.53× | 68 |
| | int8_mixed | 0.5366 | -0.0004 | 6.0e-04 | 0.953 | 1.97 | 10 | 3.30× | 83 |

## 3-member ensemble (mean probability), member-0 test windows

| blur σ (Å) | FP32 Dice | int8_all Dice | int8_mixed Dice | int8_all mask IoU vs FP32 | int8_mixed mask IoU vs FP32 |
|---|---|---|---|---|---|
| 0.01–0.10 | 0.6110 | 0.6101 | 0.6092 | 0.931 | 0.963 |
| 0.10–0.20 | 0.6933 | 0.6943 | 0.6939 | 0.966 | 0.974 |
| 0.20–0.30 | 0.6485 | 0.6490 | 0.6489 | 0.961 | 0.970 |
| 0.30–0.40 | 0.6137 | 0.6150 | 0.6138 | 0.960 | 0.972 |
| 0.40–0.50 | 0.6214 | 0.6204 | 0.6214 | 0.960 | 0.972 |

## Per-layer sensitivity (blur 00_01, member 0; FP32 Dice 0.5352)

| configuration | Dice | ΔDice | prob. MAE | mask IoU vs FP32 |
|---|---|---|---|---|
| only dconv_down1.net.0 | 0.5344 | -0.0007 | 9.7e-04 | 0.920 |
| only dconv_down1.net.3 | 0.5350 | -0.0002 | 7.5e-04 | 0.937 |
| only dconv_down2.net.0 | 0.5347 | -0.0005 | 5.9e-04 | 0.951 |
| only dconv_down2.net.3 | 0.5340 | -0.0011 | 5.9e-04 | 0.951 |
| only dconv_down3.net.0 | 0.5336 | -0.0016 | 5.9e-04 | 0.951 |
| only dconv_down3.net.3 | 0.5336 | -0.0016 | 5.8e-04 | 0.951 |
| only dconv_up2.net.0 | 0.5341 | -0.0011 | 5.7e-04 | 0.952 |
| only dconv_up2.net.3 | 0.5338 | -0.0013 | 5.7e-04 | 0.952 |
| only dconv_up1.net.0 | 0.5336 | -0.0015 | 5.7e-04 | 0.952 |
| only dconv_up1.net.3 | 0.5336 | -0.0016 | 5.9e-04 | 0.951 |
| only conv_last | 0.4968 | -0.0384 | 8.7e-04 | 0.887 |
| scheme int8_all | 0.4962 | -0.0390 | 1.2e-03 | 0.873 |
| scheme int8_mixed | 0.5336 | -0.0016 | 8.0e-04 | 0.933 |
| all but dconv_down1.net.0 | 0.4962 | -0.0390 | 1.0e-03 | 0.880 |
| all but dconv_down1.net.3 | 0.4956 | -0.0395 | 1.2e-03 | 0.871 |
| all but dconv_down2.net.0 | 0.4958 | -0.0393 | 1.2e-03 | 0.873 |
| all but dconv_down2.net.3 | 0.4968 | -0.0384 | 1.2e-03 | 0.874 |
| all but dconv_down3.net.0 | 0.4965 | -0.0387 | 1.2e-03 | 0.873 |
| all but dconv_down3.net.3 | 0.4964 | -0.0388 | 1.2e-03 | 0.873 |
| all but dconv_up2.net.0 | 0.4962 | -0.0390 | 1.2e-03 | 0.873 |
| all but dconv_up2.net.3 | 0.4963 | -0.0389 | 1.2e-03 | 0.873 |
| all but dconv_up1.net.0 | 0.4965 | -0.0387 | 1.2e-03 | 0.873 |
| all but dconv_up1.net.3 | 0.4964 | -0.0388 | 1.2e-03 | 0.873 |
| all but conv_last | 0.5334 | -0.0018 | 1.0e-03 | 0.916 |

## GPU: NVIDIA H100 80GB HBM3 (TensorRT 10.7.0, ONNX Runtime 1.20.2, torch 2.5.1)

Accuracy over all 15 models (5 blur ranges x 3 members, 207 held-out windows each); reference = PyTorch FP32 with TF32 off.

| backend | mean ΔDice vs FP32 | worst ΔDice | mean mask IoU vs FP32 | worst mask IoU |
|---|---|---|---|---|
| pytorch_tf32 | +0.00001 | -0.00007 | 0.9994 | 0.9993 |
| pytorch_amp_fp16 | -0.00000 | -0.00027 | 0.9983 | 0.9976 |
| ort_cuda_fp32 | +0.00001 | +0.00004 | 0.9994 | 0.9993 |
| trt_tf32 | +0.00001 | -0.00014 | 0.9987 | 0.9978 |
| trt_fp16 | +0.00001 | +0.00025 | 0.9965 | 0.9957 |

Speed (one model; architecture identical for all 15), CUDA-event timing, input already on the GPU:

| backend | batch 1 ms | speed-up | batch 8 windows/s | batch 32 windows/s | speed-up (b32) |
|---|---|---|---|---|---|
| pytorch_fp32_strict | 2.37 | 1.0× | 710 | 861 | 1.0× |
| pytorch_tf32 | 0.81 | 2.9× | 1540 | 1618 | 1.9× |
| pytorch_amp_fp16 | 0.81 | 2.9× | 1874 | 1964 | 2.3× |
| ort_cuda_fp32 | 0.80 | 3.0× | 2030 | 2187 | 2.5× |
| trt_tf32 | 0.36 | 6.5× | 4144 | 4526 | 5.3× |
| trt_fp16 | 0.22 | 10.9× | 8874 | 9944 | 11.6× |

## GPU INT8: activation-calibration sweep (ModelOpt fake-quant, member 0; matches the TensorRT engine)

Cell = ΔDice vs FP32 / mask IoU vs FP32.  Selection criterion: agreement with FP32 (mask IoU), not Dice on the evaluation windows.

| calibration | blur 00_01 | blur 02_03 | blur 04_05 |
|---|---|---|---|
| max | -0.0067 / 0.900 | -0.0044 / 0.887 | +0.0005 / 0.904 |
| max+lastFP | -0.0058 / 0.901 | -0.0042 / 0.887 | +0.0009 / 0.905 |
| entropy | -0.0004 / 0.916 | +0.0041 / 0.910 | -0.0001 / 0.926 |
| entropy+lastFP | +0.0002 / 0.917 | +0.0042 / 0.910 | -0.0000 / 0.926 |
| mse | -0.5311 / 0.000 | -0.4711 / 0.000 | -0.5437 / 0.000 |
| mse+lastFP | -0.5311 / 0.000 | -0.4711 / 0.000 | -0.5437 / 0.000 |
| pct99.9 | +0.0207 / 0.836 | +0.0203 / 0.825 | +0.0065 / 0.883 |
| pct99.9+lastFP | +0.0211 / 0.836 | +0.0201 / 0.826 | +0.0061 / 0.883 |
| pct99.99 | +0.0001 / 0.921 | +0.0030 / 0.916 | -0.0009 / 0.932 |
| pct99.99+lastFP | +0.0005 / 0.921 | +0.0029 / 0.916 | -0.0009 / 0.932 |
| pct99.999 | -0.0042 / 0.920 | -0.0015 / 0.913 | -0.0016 / 0.925 |
| pct99.999+lastFP | -0.0036 / 0.921 | -0.0015 / 0.913 | -0.0016 / 0.925 |

## GPU INT8: TensorRT 10.7.0 on NVIDIA H100 80GB HBM3 (ModelOpt PTQ, explicit Q/DQ ONNX, all convs INT8)

| scheme | mean ΔDice vs FP32 | min / max ΔDice | mean mask IoU vs FP32 | worst mask IoU | fake-quant vs TRT max |ΔDice| | engine MB |
|---|---|---|---|---|---|---|
| int8_max | -0.0032 | -0.0106 / +0.0039 | 0.909 | 0.882 | 3.4e-04 | 2.82 |
| int8_pct99.99 | +0.0014 | -0.0022 / +0.0041 | 0.929 | 0.914 | 2.0e-04 | 2.76 |

Per blur range (mean over 3 members), ΔDice / mask IoU vs FP32:

| blur | FP32 Dice | int8_max | int8_pct99.99 |
|---|---|---|---|
| 00_01 | 0.5613 | -0.0072 / 0.899 | -0.0003 / 0.922 |
| 01_02 | 0.6387 | -0.0008 / 0.924 | +0.0017 / 0.937 |
| 02_03 | 0.5618 | -0.0021 / 0.909 | +0.0033 / 0.930 |
| 03_04 | 0.4941 | -0.0038 / 0.907 | +0.0020 / 0.931 |
| 04_05 | 0.5369 | -0.0019 / 0.905 | +0.0003 / 0.928 |

Speed (same GPU, CUDA events, input on GPU):

| backend | batch 1 ms | batch 8 windows/s | batch 32 windows/s | vs FP32 (b32) | vs TRT FP16 (b32) |
|---|---|---|---|---|---|
| trt_int8_max | 0.22 | 9929 | 11735 | 14.7× | 1.19× |
| trt_int8_pct99.99 | 0.21 | 9894 | 11606 | 14.5× | 1.18× |
| trt_fp16 | 0.22 | 8824 | 9837 | 12.3× | 1.00× |
| pytorch_fp32_strict | 2.31 | 690 | 799 | 1.0× | 0.08× |
