# Roadmap: fast inference for the STEM focal-series U-Net

Goal: take the dose-10⁶ defect-segmentation U-Net (5 blur ranges × 3 ensemble members) from FP32 PyTorch to INT8 on CPU (PyTorch, ONNX Runtime) and FP16/INT8 on GPU (TensorRT), with the accuracy cost measured against ground truth at every step.

## Models

- Source: `disk_masks_R1_cal/…_{00_01…04_05}_combinedalinad_diskR1_cal/ensemble_sigmoid_v2/member_0{0,1,2}.pt`, trained 2026-12-08.
- These are the latest trained models. They are trained on the corrected abTEM data: each image is divided by c(d_f) before blur and Poisson noise, which removes the abTEM 1.0.9 PRISM intensity bug.
- Check: in the `_cal` HDF5 sets the mean counts per pixel are flat over the 19 frames (198 → 198). In the old, buggy sets they vary 420× from the first frame to the last.
- Ground truth: filled disks of R = 1 Å, N_min = 16. Dose: 10⁶ e⁻/Å². Input: 19 × 201 × 201, each frame min-max normalised. Output: 19 per-slice logits.

## Architecture: what can be quantized

The network has 1.90 M parameters and costs 36.5 GFLOP per window. Almost all of that is in the 3×3 convolutions.

| layer | shape | GFLOP | share |
|---|---|---|---|
| dconv_down1.net.0 | 19→64 @ 201² | 0.88 | 2.4 % |
| dconv_down1.net.3 | 64→64 @ 201² | 2.98 | 8.2 % |
| dconv_down2 (2 convs) | 64→128→128 @ 100² | 4.42 | 12.1 % |
| dconv_down3 (2 convs) | 128→256→256 @ 50² | 4.42 | 12.1 % |
| **dconv_up2.net.0** | 384→128 @ 100² | **8.85** | **24.2 %** |
| dconv_up2.net.3 | 128→128 @ 100² | 2.95 | 8.1 % |
| **dconv_up1.net.0** | 192→64 @ 201² | **8.94** | **24.5 %** |
| dconv_up1.net.3 | 64→64 @ 201² | 2.98 | 8.2 % |
| conv_last | 64→19 1×1 @ 201² | 0.10 | 0.3 % |

How each operator handles INT8:

| operator | INT8 support | effect |
|---|---|---|
| Conv3×3 + BatchNorm + ReLU (10 of them) | BatchNorm folds into the conv, and ReLU fuses into it as well. INT8 kernels exist in PyTorch x86/fbgemm and oneDNN, ONNX Runtime QDQ, and TensorRT. | ~100 % of the compute; this is where all the speed-up comes from. |
| MaxPool 2×2 | Runs directly on INT8 tensors; no requantization needed. | Memory-bound and cheap. |
| Bilinear upsample (`align_corners=True`) | Has quantized kernels in PyTorch CPU and TensorRT (Resize). In ONNX Runtime it may fall back to FP32 through a dequantize step. | Memory-bound. |
| `torch.cat` (skip connections) | The two inputs must share one scale; the quantizer forces that or requantizes. TensorRT can remove the concatenation by fusing it. | A small accuracy risk when the skip and decoder activation ranges differ. |
| conv_last 1×1 → logits | Can be quantized, but it maps directly to the output logits and the 0.5 threshold. | Keep it FP32: it costs 0.3 % of the FLOPs. |
| First conv (19-channel min-max input) | Can be quantized, but it is the most input-sensitive layer. | Keep it FP32: 2.4 % of the FLOPs. |
| Min-max normalisation, sigmoid | Pre- and post-processing. | Stay FP32. |

So every layer *can* be INT8. The measurement so far (calibrated on training windows) shows that putting the first conv and conv_last into INT8 is where the accuracy goes:

| scheme | Dice change vs FP32 |
|---|---|
| all layers INT8 | −0.010 to −0.060 |
| first conv and conv_last FP32 (`int8_mixed`) | within 0.003 |

Keeping those two layers FP32 costs about 3 % of the FLOPs.

Hardware matters for INT8 speed:
- The batch-milan nodes are AMD EPYC (Zen 3): AVX2 only, no VNNI. The INT8 speed-up there is about 2× (single thread 490 → 260 ms).
- Intel nodes with AVX-512 VNNI should show more; this is a phase 1 item.
- On GPU, INT8 tensor cores need TensorRT, because PyTorch eager INT8 runs on CPU only.

## Phases

**0. Done: PyTorch post-training static quantization** (`stemq/`, `scripts/quantize_blur.py`)
- FX graph mode with the x86 backend.
- Weights: per-channel symmetric INT8. Activations: histogram observer.
- Two schemes, `int8_all` and `int8_mixed`.
- Calibration uses 64 windows from each member's **held-out test split**. Evaluation uses the remaining held-out windows, with no overlap.
- Saved as TorchScript `.pt` (loads with `torch.jit.load`; no training code needed). The saved file is reloaded and evaluated.
- Reported for every member and for the 3-member ensemble: Dice, IoU, precision and recall against ground truth; probability error and mask IoU against FP32; size; CPU latency on 1 and 16 threads.
- `scripts/profile_ops.py` gives the per-operator CPU time; `scripts/sensitivity.py` quantizes one layer at a time.

**1. Harden the post-training quantization** (CPU, PyTorch)
- Sweep the calibration size (16 / 32 / 64 / 128 windows) and the observer (histogram, min-max, percentile). Pick the smallest setup that stays within the accuracy target.
- Use the sensitivity scan to set the FP32 layer list per blur range, if it differs between ranges.
- Evaluate on a fully independent set: the held-out cascade volumes used by `paper_eval.py`. Their underlying simulations are separate from training, whereas the sliding-window test split shares some.
- Check whether the best threshold (0.3–0.8) shifts after quantization.
- Benchmark on Intel nodes with AVX-512 VNNI (batch-csl) as well as AMD (batch-milan), at batch 1 / 8 / 32.

**2. ONNX and ONNX Runtime** (separate conda env: `onnx`, `onnxruntime`, `onnxruntime-gpu`)
- Export FP32 to ONNX (opset 17, dynamic batch). Parity test against PyTorch (max |Δlogit| < 1e-4).
- Run an ONNX Runtime CPU FP32 baseline.
- Static INT8 in QDQ format with `quantize_static`: per-channel weights, the same calibration windows through a `CalibrationDataReader`, first and last conv excluded.
- Compare accuracy and latency with PyTorch INT8.

**3. Done: TensorRT** (H100; `trt-infer` env: TensorRT 10.7, ONNX Runtime 1.20.2, ModelOpt 0.29.0; tables in `results/summary.md`)
1. FP32 ONNX export, parity max |Δlogit| ≤ 5e-4 (`scripts/export_onnx.py`).
2. TF32 and FP16 engines through the Python API, dynamic batch 1–32 (`scripts/trt_build_bench.py`). FP16 over all 15 models: |ΔDice| ≤ 0.0003, mask IoU vs FP32 ≥ 0.996, 0.22 ms at batch 1, 12× the throughput of strict PyTorch FP32 at batch 32.
3. INT8 with explicit Q/DQ (`scripts/trt_int8_modelopt.py`, `stemq/modelopt_int8.py`):
   - BatchNorm folded; ModelOpt PTQ with INT8 weights per output channel and per-tensor activations on every conv input.
   - Calibration on the 64 held-out windows; Q/DQ ONNX traced from a CPU copy (tracing on CUDA segfaults without ModelOpt's compiled CUDA extension).
   - Engine built with the INT8 + FP16 flags.
   - The PyTorch fake-quant model matches the engine to ≤ 3.4e-4 Dice.
4. Activation calibration matters more than which layers stay in floating point (`scripts/calib_sweep.py`):
   - ModelOpt's default max range gives ΔDice down to −0.011 (mean mask IoU vs FP32 0.909).
   - The 99.99th percentile of a histogram gives ΔDice −0.002 to +0.004 over the 15 models (mean +0.0014; mask IoU 0.929, worst 0.914).
   - Leaving `conv_last` in floating point changes Dice by ≤ 0.001, so all convs are INT8.
   - MSE calibration collapses (Dice 0).
   - The 99.9th percentile raises Dice by +0.02 but lowers agreement with FP32 (IoU 0.83), so it was rejected: the selection criterion is agreement with FP32, not Dice on the evaluation windows.
5. Result: on the H100, INT8 gains only 1.18× over FP16 at batch 32 and nothing at batch 1 (0.21 vs 0.22 ms). Its mask agreement with FP32 is lower (0.93 vs 0.996). **FP16 is the GPU deployment choice; INT8 pays off on CPU** (3–5×, phase 0).
6. Done: profiling (`scripts/profile_gpu.py`, `scripts/profile_report.py`, `slurm/profile_gpu.sh` → `results/profile_gpu.md`): TensorRT engine inspector and per-layer times, Nsight Systems, Nsight Compute.
   - INT8 convolutions are 1.6× faster than FP16 (2.32 → 1.45 ms at batch 32). But 5 extra quantize/layout-conversion layers add 0.47 ms: the INT8 NC/32HW32 layout meets the FP16 upsample, and each skip tensor is quantized separately for max-pool and concat. The conversion kernel is instruction-bound (~80 % SM, ~45 % DRAM).
   - Most FP16 convs are compute-bound (76–92 % tensor pipe). The full-resolution 64-channel ones are limited by on-chip memory; the convs use only 14–39 % of HBM bandwidth.
   - Batch 1 is latency-bound (≈10 µs kernels, 26–28 % SM), not launch-bound (GPU 83–88 % busy; CUDA Graphs save 7–10 % at batch 1).
   - PyTorch: no BN/ReLU fusion (48–205 kernels vs 19), and a bilinear upsample kernel at 2–8 % SM (≈4.8 ms of 37 ms).
   Explained step by step with figures in `docs/PROFILING.md`. Further finding: INT8 convs that write INT8 are 1.5–2.8× faster than FP16, the four forced to write FP16/FP32 (before the skip concat and the upsample) only 1.1–1.2×.
7. Done: profile-guided Q/DQ edit (`stemq/qdq_surgery.py`, `scripts/int8_qdq_fix.py` → `results/int8_qdq_fix_<GPU>.json`). One shared INT8 scale per skip tensor (max-pool + concat) and Q/DQ before each Resize, using the concat's calibrated scale, with no recalibration. 24 → 18 layers, all INT8 NC/32HW32. Batch 32: 2.77 → 1.93 ms (1.16× → 1.67× over FP16); batch 1: 0.216 → 0.167 ms. Accuracy over 15 models: ΔDice vs FP32 +0.0037 (−0.0003 to +0.0075), mask IoU vs FP32 0.929 → 0.923 (worst 0.904). The shared-skip-only variant: 2.23 ms, IoU 0.926.
8. Next: calibrate the shared scales directly (percentile over all tensors sharing a scale) to win back IoU; remove the two concat copies (≈0.3 ms); concurrent streams for the 3 ensemble members at batch 1; A100 numbers.

**4. Quantization-aware training**
- Only if post-training INT8 misses the target, for example to get `int8_all` working.
- A short fine-tune with fake-quantization (`prepare_qat_fx`, or QAT in ModelOpt), starting from the `_cal` weights on the same training data.

**5. Ensemble and serving**
- Run the 3 members as one batched engine, or fuse them into one graph that averages the probabilities.
- End-to-end timing per 19-frame window, including min-max normalisation.

**6. Repository**
- README with the final tables, a model card (data, dose, blur, labels, limits), and reproducible scripts from SLURM job to table.
- Parity tests and a `requirements.txt` per environment.
- Weights: included in this private repository (FP32, CPU INT8, FP32 ONNX, INT8 Q/DQ ONNX). They are models from unpublished work; decide again before making the repository public.

## Accuracy targets

These are proposed defaults; adjust them as you prefer.
- Per blur range and per member: ΔDice ≥ −0.005 against FP32, and mask IoU against FP32 ≥ 0.95.
- 3-member ensemble: ΔDice ≥ −0.003.
- Every speed number states the hardware, the thread count or GPU, and the batch size.

## Layout

```
stemq/            unet.py (model), data.py (held-out calibration/eval split), quant.py (FX PTQ, TorchScript export),
                  trt_utils.py (engine build/run/bench), modelopt_int8.py (BN fold, ModelOpt INT8 calibration, Q/DQ export)
scripts/          quantize_blur.py, sensitivity.py, profile_ops.py, summarize.py, predict.py,
                  export_onnx.py, trt_build_bench.py, calib_sweep.py, trt_int8_modelopt.py
slurm/            quantize_all.sh, trt_gpu.sh, trt_int8.sh
models/           fp32/blur_*/member_0k.pth, int8_all/…/member_0k.pt, int8_mixed/…/member_0k.pt,
                  onnx/blur_*/member_0k.onnx, onnx_int8_qdq/{int8_max,int8_pct99.99}/blur_*/member_0k.onnx,
                  trt/<GPU>/… (engines; tied to GPU + TensorRT version, git-ignored)
results/          blur_*.json, sensitivity_*.json, profile_*.json, onnx_parity.json, gpu_<GPU>.json,
                  gpu_int8_<GPU>.json, calib_sweep.json, summary.md
```
