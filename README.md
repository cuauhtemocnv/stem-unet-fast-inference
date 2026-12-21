# Fast inference for a STEM focal-series U-Net: INT8 on CPU, FP16/INT8 with TensorRT on GPU

A U-Net segments point defects in simulated scanning-transmission-electron-microscopy (STEM) focal series: 19 consecutive defocus images of 201 × 201 px in, 19 per-slice defect masks out (dose 10⁶ e⁻/Å², filled-disk labels of radius 1 Å). There is one model per probe-blur range (σ = 0.01–0.10, …, 0.40–0.50 Å) and three ensemble members per range: **15 models**, all sharing one architecture (7.6 MB FP32, 10 Conv3×3+BN+ReLU, 2 max-pools, 2 bilinear upsamples, 1×1 output conv).

This repository takes those models from FP32 PyTorch to:

| target | toolchain | result |
|---|---|---|
| **CPU** | PyTorch FX post-training static INT8 (x86/fbgemm), TorchScript | **3.3–5.6× faster, 3.9× smaller**, ΔDice −0.003 to 0.000 |
| **GPU** | ONNX → TensorRT FP16 | **11.5× throughput, 10.9× lower latency**, ΔDice ±0.0003 |
| **GPU** | NVIDIA ModelOpt INT8 → Q/DQ ONNX → TensorRT INT8 | as exported: 1.18× over FP16; **after a profile-guided Q/DQ edit: 1.67× over FP16**, ΔDice −0.0003 to +0.0075, mask IoU vs FP32 0.923 |

Accuracy is always measured twice: against the ground-truth masks (Dice) and against the FP32 model (mask IoU, probability error).

## Method in brief

**No data leakage.** Calibration and evaluation windows both come from each member's *held-out* test split and are disjoint: 64 windows calibrate, the other 207 evaluate ([`stemq/data.py`](stemq/data.py) `calib_and_test`). The ensemble evaluation also drops every member's calibration windows.

**CPU: PyTorch FX** ([`stemq/quant.py`](stemq/quant.py), [`scripts/quantize_blur.py`](scripts/quantize_blur.py))
- `prepare_fx` fuses Conv+BN+ReLU and inserts histogram observers; calibration runs the 64 windows; `convert_fx` swaps in INT8 kernels.
- Weights: per-channel symmetric INT8. Activations: per-tensor, range from the histogram observer.
- Mixed precision via `QConfigMapping.set_module_name(layer, None)`. A one-layer-at-a-time scan ([`scripts/sensitivity.py`](scripts/sensitivity.py)) showed only `conv_last`, which produces the logits that are thresholded, is sensitive (−0.038 Dice alone). `int8_mixed` keeps it and the first conv in FP32: 3 % of the FLOPs.
- Saved as frozen TorchScript and **re-loaded from disk before evaluation**.

**GPU: TensorRT** ([`stemq/trt_utils.py`](stemq/trt_utils.py), [`scripts/trt_build_bench.py`](scripts/trt_build_bench.py))
- ONNX export (opset 17, dynamic batch), parity with ONNX Runtime max |Δlogit| ≤ 5e-4 ([`scripts/export_onnx.py`](scripts/export_onnx.py)).
- Engines built with the TensorRT Python API: optimisation profile for batch 1–32, run with `execute_async_v3` on torch CUDA tensors (zero-copy) on a dedicated stream.

**GPU INT8: explicit quantization** ([`stemq/modelopt_int8.py`](stemq/modelopt_int8.py), [`scripts/trt_int8_modelopt.py`](scripts/trt_int8_modelopt.py))
- BatchNorm folded into the convs; ModelOpt inserts fake-quant on every conv input (per tensor) and weight (per output channel).
- Exported as ONNX with QuantizeLinear/DequantizeLinear nodes; TensorRT fuses `DQ → Conv → ReLU → Q` into INT8 tensor-core kernels; everything else runs in FP16.
- **Activation calibration was the critical choice** ([`scripts/calib_sweep.py`](scripts/calib_sweep.py)). ModelOpt's default `max` range is stretched by rare outliers (ΔDice down to −0.011); a histogram clipped at the **99.99th percentile** fixes it. The method was chosen by agreement with FP32, not by Dice on the evaluation windows: the 99.9th percentile "gains" +0.02 Dice while agreeing less with FP32 (IoU 0.83), and MSE calibration collapses (Dice 0).
- The PyTorch fake-quant model and the TensorRT engine agree to ≤ 3.4e-4 Dice.

**GPU INT8 + SmoothQuant** ([`scripts/smoothquant_test.py`](scripts/smoothquant_test.py); blur 00_01 and 01_02 so far)
- Per-tensor activation scales give channels with a small range few integer levels. SmoothQuant divides each input channel of a conv by s_c = amax_x(c)^α / amax_W(c)^(1−α) and multiplies the matching weight input channel by s_c: the same function, with the activation channels evened out and part of the range moved into the weights (which are quantized per channel).
- ModelOpt's `smoothquant` handles only Linear layers, so it is done by hand. Every conv input is ReLU(conv(…)), possibly through MaxPool, bilinear Resize or Concat, and all of these commute with a positive per-channel scale. So 1/s is folded **exactly** into the producing conv (weights and bias); a skip tensor that feeds two convs gets one scale from both. The FP32 fold changes the logits by ≤ 9e-4. The ONNX graph and the engine have the same structure as plain INT8, so the speed is unchanged.
- α ∈ {0.25, 0.5, 0.75, 0.9} × calibrator {max, pct 99.99}, selected per member by mask IoU vs FP32 on the 64 calibration windows (no ground truth, no evaluation windows). All six members selected α = 0.75 or 0.9.

## Results

Full tables: [`results/summary.md`](results/summary.md) (generated by [`scripts/summarize.py`](scripts/summarize.py) from the JSON files in `results/`). Plan and findings: [`ROADMAP.md`](ROADMAP.md).

### CPU (Intel Xeon Gold 6248, batch 1; mean over 3 members per blur range)

| blur σ (Å) | FP32 Dice | int8_mixed ΔDice | mask IoU vs FP32 | 16 threads FP32 → INT8 (ms) | 1 thread FP32 → INT8 (ms) |
|---|---|---|---|---|---|
| 0.01–0.10 | 0.561 | −0.0029 | 0.939 | 52 → 9 (5.6×) | 277 → 80 |
| 0.10–0.20 | 0.639 | −0.0000 | 0.955 | 52 → 10 (5.2×) | 304 → 90 |
| 0.20–0.30 | 0.562 | −0.0003 | 0.948 | 39 → 11 (3.5×) | 288 → 88 |
| 0.30–0.40 | 0.494 | −0.0005 | 0.953 | 53 → 11 (5.0×) | 305 → 91 |
| 0.40–0.50 | 0.537 | −0.0004 | 0.953 | 32 → 10 (3.3×) | 280 → 83 |

Size 7.62 → 1.97 MB. 3-member ensemble: Dice within ±0.002 of the FP32 ensemble, mask IoU 0.96–0.97. All-INT8 (`int8_all`) costs −0.010 to −0.057 Dice.

### GPU (NVIDIA H100 80GB, TensorRT 10.7; accuracy over all 15 models)

| backend | ΔDice vs FP32 | mask IoU vs FP32 | batch 1 latency | batch 32 throughput | speed-up (b32) |
|---|---|---|---|---|---|
| PyTorch FP32 (TF32 off) | – | – | 2.37 ms | 861 windows/s | 1.0× |
| PyTorch TF32 | – | – | 0.81 ms | 1,618 windows/s | 1.9× |
| PyTorch AMP FP16 | – | – | 0.81 ms | 1,964 windows/s | 2.3× |
| ONNX Runtime CUDA EP | – | – | 0.80 ms | 2,187 windows/s | 2.5× |
| TensorRT TF32 | – | – | 0.36 ms | 4,526 windows/s | 5.3× |
| **TensorRT FP16** | **±0.0003** | **≥ 0.996** | **0.22 ms** | **9,944 windows/s** | **11.5×** |
| TensorRT INT8 (pct 99.99)¹ | −0.002 to +0.004 | 0.929 (worst 0.914) | 0.21 ms | 11,606 windows/s | 14.5× (1.18× over FP16) |
| TensorRT INT8, Q/DQ edit² | −0.0003 to +0.0075 | 0.923 (worst 0.904) | 0.17 ms | 16,546 windows/s | ≈19× (1.67× over FP16) |

¹ Separate benchmark run (FP32 799 windows/s, FP16 9,837 windows/s in that run); speed-ups are relative to that run.
² Shared skip-tensor scales + INT8 upsample (see Profiling below). Separate run, timed against FP16 in the same job (FP16 3.22 ms, edited INT8 1.93 ms per batch of 32); ≈19× = 11.5× × 1.67×.

CUDA-event timing, input already on the GPU, 5 warm-up + 20 timed runs.

### GPU INT8 with SmoothQuant (H100, blur 00_01 and 01_02, 3 members each)

Same job for all engines; timing median of 3 interleaved rounds (50 runs each), member 0.

| engine | ΔDice vs FP32 (00_01 / 01_02) | mask IoU vs FP32, mean (worst) (00_01 / 01_02) | prob MAE | batch 1 | batch 32 |
|---|---|---|---|---|---|
| TensorRT FP16 | 0.000 / 0.000 | 0.997 (0.997) / 0.997 (0.997) | 3e-5 | 0.23 ms | 3.22 ms |
| INT8 pct 99.99 | −0.000 / +0.002 | 0.922 (0.914) / 0.937 (0.932) | 9e-4 | 0.22 ms | 2.81 ms |
| INT8, Q/DQ edit | +0.003 / +0.005 | 0.911 (0.904) / 0.931 (0.925) | 1.0e-3 | 0.15 ms | 1.98 ms |
| **SmoothQuant INT8** | −0.002 / −0.000 | **0.942 (0.938) / 0.949 (0.944)** | 7e-4 | 0.21 ms | 2.80 ms |
| **SmoothQuant INT8, Q/DQ edit** | −0.001 / +0.002 | **0.937 (0.931) / 0.945 (0.937)** | 7e-4 | 0.16 ms | **1.92 ms** |

SmoothQuant raises the agreement with FP32 by 0.02–0.03 mask IoU and lowers the probability error by about 30 %, at no cost in speed; Dice against the ground truth stays within ±0.005 of FP32 for every engine. α = 0.75 and 0.9 give the same result (fake-quant IoU on the evaluation windows 0.940–0.942 for 00_01, 0.949–0.951 for 01_02); α = 0.25 gives almost no gain. Output: [`results/smoothquant_NVIDIA_H100_80GB_HBM3.json`](results/smoothquant_NVIDIA_H100_80GB_HBM3.json).

### Profiling: where the time goes and why
**Step-by-step explanation with figures, for readers new to GPU profiling: [docs/PROFILING.md](docs/PROFILING.md).**

![INT8 shrinks the convolutions but adds conversions](docs/figures/2_layer_strip.png)

[`scripts/profile_gpu.py`](scripts/profile_gpu.py) + [`scripts/profile_report.py`](scripts/profile_report.py) → [`results/profile_gpu.md`](results/profile_gpu.md). Four views of the same model:
1. TensorRT engine inspector: what each fused layer runs as (precision, data layout, kernel).
2. TensorRT `IProfiler`: per-layer time, plus FLOPs and bytes per layer for a roofline estimate.
3. Nsight Systems: timeline, GPU busy vs idle, kernels per forward. The trace is [`profiles/h100_pytorch_trt_fp16_int8.nsys-rep`](profiles/), which opens in the Nsight Systems GUI.
4. Nsight Compute: per-kernel hardware counters (SM, tensor-pipe, memory, DRAM throughput).

TensorRT engines, batch 32 (layer times from `IProfiler`):

| | FP16 engine | INT8 engine |
|---|---|---|
| layers / kernels | 19 | 24 |
| convolutions | 2.32 ms (71 %) | 1.45 ms (51 %): **1.6× faster** |
| quantize / layout conversions | 0.58 ms (18 %) | 1.04 ms (37 %): **+0.47 ms** |
| upsample + max-pool | 0.36 ms | 0.34 ms |
| tensor-pipe utilisation (time-weighted, Nsight Compute) | 48 % | 32 % |

- **INT8 does speed up the math, but the gain is spent on layout changes.** The INT8 convs are 1.6× faster in total, and the large decoder convs 1.9–2.0×. But the INT8 kernels use a channel-interleaved layout (NC/32HW32) while the upsample runs in FP16 NHWC. Each skip tensor is also quantized twice, with different scales, for the max-pool and for the concat. That adds five conversion layers. The conversion kernel (`permutationKernelPLC3`) is the single largest kernel in the INT8 engine (37 % of GPU time). Nsight Compute shows it limited by instruction issue (~80 % SM), not bandwidth (~45 % DRAM).
- **Most FP16 convolutions are compute-bound and efficient:** 76–92 % tensor-pipe in the 128–256-channel layers. The full-resolution 64-channel layers (first and last blocks) are limited by on-chip memory (L1/shared, L2) at 38–62 % tensor-pipe. DRAM is not what limits the convolutions: they use 14–39 % of HBM bandwidth (only the max-pools come close, at 81–87 %). Within the INT8 engine the split is set by what each conv may write: the six convs whose output goes to another INT8 conv are 1.5–2.8× faster than in FP16; the four whose output must be FP16/FP32 (before the skip concat or the upsample) gain only 1.1–1.2×.
- **Batch 1 is latency-bound, not launch-bound.** The GPU is 83–88 % busy during a TensorRT forward (Nsight Systems), and CUDA Graph replay saves only 7–10 % at batch 1. But each kernel is ~10 µs and reaches only 26–28 % SM throughput: one 201 × 201 window cannot fill an H100. Batch-1 latency is bounded by kernel duration, and throughput needs batching (or concurrent streams, e.g. the three ensemble members).
- **Why PyTorch FP32 is 11–12× slower:**
  - TensorRT folds BatchNorm and ReLU into the convolutions: 19 kernels per forward instead of 48 (batch 1) to 205 (batch 32).
  - PyTorch's bilinear upsample (`align_corners=True`, NCHW) runs at 2–8 % SM throughput: about 4.8 ms of a 37 ms forward, against 0.24 ms for TensorRT's Resize.
  - With AMP at batch 1 the GPU is idle 42 % of the time (105 small kernels, CPU-bound).
  - With AMP at batch 32, casts, BatchNorm and ReLU (31 %) and the upsample (29 %) dominate.

**Profile-guided fix ([`scripts/int8_qdq_fix.py`](scripts/int8_qdq_fix.py), [`stemq/qdq_surgery.py`](stemq/qdq_surgery.py)):** edit the exported Q/DQ graph so that no INT8 tensor meets an FP16 consumer. Each skip tensor is quantized once and shared by the max-pool and the concat, and each bilinear upsample gets a Q/DQ, both with the concat's calibrated scale. There is no retraining or recalibration. The engine then stays INT8 from the first conv to the last (18 layers, fewer than FP16's 19). The four convs that had to write FP16/FP32 become 1.7–1.9× faster than FP16:

| batch 32 (same job) | layers | end-to-end | vs FP16 | batch 1 | mask IoU vs FP32 (15 models), mean (worst) |
|---|---|---|---|---|---|
| TensorRT FP16 | 19 | 3.22 ms | 1.00× | 0.220 ms | ≥ 0.996 |
| INT8 as exported | 24 | 2.77 ms | 1.16× | 0.216 ms | 0.929 (0.914) |
| INT8, shared skip scales | 20 | 2.23 ms | 1.45× | 0.180 ms | 0.926 (0.909) |
| **INT8, shared skip scales + INT8 upsample** | **18** | **1.93 ms** | **1.67×** | **0.167 ms** | 0.923 (0.904) |

Dice against the ground truth does not drop (+0.004 mean vs FP32 for the last variant), but agreement with the FP32 masks drops by 0.007 IoU, so the speed has a small accuracy cost. See [docs/PROFILING.md, section 9](docs/PROFILING.md#9-the-profile-guided-int8-fix).

### Takeaways
- **CPU: INT8 is a large win.** 3–5× faster and 4× smaller with no measurable accuracy loss, provided the output conv stays in floating point.
- **GPU: the INT8 gain depended on the graph, not the math.** As exported, INT8 was only 1.16–1.18× faster than FP16, because the layout conversions it forced around the FP16 upsample and the skip connections took back more than half of the conv speed-up. After the profile-guided Q/DQ edit it is 1.67× faster than FP16 at batch 32 and 1.32× at batch 1, at mask IoU 0.923 vs FP32 (FP16: 0.996). FP16 stays the choice when exact agreement with the trained model matters; the edited INT8 engine is the choice when throughput matters.
- On GPU, **how** activations are calibrated matters more than **which** layers are quantized.
- **SmoothQuant is free accuracy for INT8 on this U-Net.** Folded exactly into the convs, it changes neither the graph nor the speed and brings the fastest engine (edited INT8, 1.7× over FP16) from mask IoU 0.91–0.93 to 0.94–0.95 vs FP32. It does not close the gap to FP16 (0.997).

## Repository layout

```
stemq/      unet.py          model definition (same layer names as training), load_fp32()
            data.py          dataset paths (env vars), held-out calibration/evaluation split, normalisation
            quant.py         PyTorch FX INT8 (CPU), TorchScript export
            trt_utils.py     TensorRT engine build / run / benchmark, metrics
            modelopt_int8.py BN folding, ModelOpt INT8 calibration, Q/DQ ONNX export
            qdq_surgery.py   Q/DQ graph edits from the profile (shared skip-tensor scales, INT8 Resize)
scripts/    quantize_blur.py     CPU INT8 for one blur range (3 members, 2 schemes) + evaluation
            sensitivity.py       per-layer INT8 sensitivity scan
            profile_ops.py       FLOPs and per-operator CPU time
            export_onnx.py       FP32 ONNX + ONNX Runtime parity
            trt_build_bench.py   TensorRT TF32/FP16 vs PyTorch and ONNX Runtime (accuracy + speed)
            calib_sweep.py       GPU INT8 activation-calibration sweep
            trt_int8_modelopt.py ModelOpt INT8 -> Q/DQ ONNX -> TensorRT INT8 (accuracy + speed)
            summarize.py         results/*.json -> results/summary.md
            profile_gpu.py       GPU profiling: TensorRT inspector + per-layer times, CUDA Graphs, torch.profiler, NVTX ranges
            profile_report.py    profiles (+ Nsight Systems / Compute) -> results/profile_gpu.md
            plot_profile.py      profiling figures -> docs/figures/
            int8_qdq_fix.py      profile-guided INT8 Q/DQ variants: layers, latency, accuracy
            smoothquant_test.py  SmoothQuant (exact conv fold) vs FP16 and plain INT8, with and without the Q/DQ edit
            predict.py           minimal inference from a saved model
slurm/      job scripts (+ local_env.example.sh for cluster-specific paths and modules)
models/     fp32/blur_<b>/member_0k.pth                      FP32 state_dict + config
            int8_mixed/, int8_all/  blur_<b>/member_0k.pt     CPU INT8 TorchScript (x86)
            onnx/blur_<b>/member_0k.onnx                     FP32 ONNX (opset 17, dynamic batch)
            onnx_int8_qdq/int8_pct99.99/blur_<b>/member_0k.onnx   INT8 Q/DQ ONNX for TensorRT
            onnx_int8_qdq/int8_pct99.99_int8_resize/...           same after the profile-guided Q/DQ edit (fastest INT8;
                                                             not committed: python -m stemq.qdq_surgery)
            onnx_int8_qdq/sq_int8/blur_<b>/member_0k.onnx        SmoothQuant INT8 Q/DQ ONNX (00_01, 01_02; the edited
                                                             variant is not committed: scripts/smoothquant_test.py)
results/    JSON per experiment + summary.md, profile_gpu.md
profiles/   Nsight Systems trace (open in the Nsight Systems GUI)
docs/       PROFILING.md (profiling explained) + figures/
```

Blur keys: `00_01` = σ 0.01–0.10 Å, `01_02` = 0.10–0.20, `02_03` = 0.20–0.30, `03_04` = 0.30–0.40, `04_05` = 0.40–0.50.

## Using the models

Input: `focal_series` `[B, 19, 201, 201]` float32, each image min-max normalised to [0, 1]. Output: `logits` `[B, 19, 201, 201]`; apply a sigmoid, threshold at 0.5.

**CPU INT8** (no project code needed):
```python
import torch
torch.backends.quantized.engine = "x86"
m = torch.jit.load("models/int8_mixed/blur_00_01/member_00.pt")
prob = torch.sigmoid(m(x))                     # x: [B, 19, 201, 201], min-max normalised
```
or `python scripts/predict.py models/int8_mixed/blur_00_01/member_00.pt series.npy` (does the normalisation).

**TensorRT** (engines are specific to a GPU and TensorRT version, so build them locally from the ONNX files):
```python
from stemq.trt_utils import build_engine, TRTModel
eng, _ = build_engine("models/onnx/blur_00_01/member_00.onnx", "fp16.engine", flags=("fp16",))
# INT8: build_engine("models/onnx_int8_qdq/int8_pct99.99_int8_resize/blur_00_01/member_00.onnx", "int8.engine", flags=("fp16", "int8"))
f = TRTModel(eng)
logits = f(x.cuda().contiguous())              # batch 1-32
```

## Reproducing

```bash
pip install -r requirements.txt               # CPU path
pip install -r requirements-gpu.txt           # GPU path (CUDA 12)
export STEMQ_DATA=/path/to/datasets           # combined_masks_<blur>_diskR1_cal.h5
export STEMQ_CKPT=/path/to/checkpoints        # training checkpoints
```
The training data and checkpoints are not part of this repository.

On a SLURM cluster, copy `slurm/local_env.example.sh` to `slurm/local_env.sh` (git-ignored), set paths/modules, and submit from the repository root:

```bash
sbatch slurm/quantize_all.sh                  # CPU INT8: 5 blur ranges + operator profile + sensitivity scan
python scripts/export_onnx.py                 # FP32 ONNX + parity
sbatch slurm/trt_gpu.sh                       # TensorRT TF32/FP16 + baselines
sbatch slurm/calib_sweep.sh                   # GPU INT8 calibration sweep
sbatch slurm/trt_int8.sh                      # TensorRT INT8, all 15 models
sbatch slurm/profile_gpu.sh                   # profiling: TensorRT layers, Nsight Systems, Nsight Compute
python scripts/plot_profile.py                # figures for docs/PROFILING.md
sbatch slurm/int8_qdq_fix.sh                  # profile-guided INT8 Q/DQ fix, all 15 models
sbatch slurm/smoothquant.sh                   # SmoothQuant INT8 vs FP16 / INT8, blur 00_01 + 01_02
python scripts/summarize.py                   # results/summary.md
```

Notes:
- Tested with torch 2.5.1, TensorRT 10.7.0, ONNX Runtime 1.20.2, ModelOpt 0.29.0, CUDA 12.
- ONNX Runtime's CUDA provider needs cuDNN 9; the job scripts take it from the torch wheel via `LD_LIBRARY_PATH`.
- The Q/DQ ONNX is traced from a CPU copy of the calibrated model: tracing ModelOpt's fake-quant ops on CUDA segfaults when its CUDA extension is not compiled. The calibrated ranges are identical.

## Limitations
- Evaluation windows are sliding 19-frame windows from the held-out split; they can share underlying simulations with training windows. An evaluation on fully independent volumes is still open (ROADMAP phase 1).
- CPU speed measured on Intel Xeon Gold 6248 (AVX-512 VNNI); on AMD Zen 3 (no VNNI) the INT8 gain is about 2×. GPU numbers are H100 only for INT8.
- Models trained on simulated data; not validated on experimental micrographs here.
