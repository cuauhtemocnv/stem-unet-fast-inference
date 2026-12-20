# Profiling the U-Net on an H100, explained

A benchmark tells you **how fast** something runs. A profile tells you **why**, which part to change, and how much
you can still gain. This page walks through the GPU profile of the STEM focal-series U-Net step by step, so that every
number can be checked with a pocket calculator. The raw tables are in [results/profile_gpu.md](../results/profile_gpu.md);
the figures are made by [scripts/plot_profile.py](../scripts/plot_profile.py).

Setup: one NVIDIA H100 80GB (SXM), TensorRT 10.7, PyTorch 2.5.1, model `blur 00_01 / member 0`. A *window* is one input
of 19 defocus images of 201 × 201 pixels; the network returns 19 maps of the same size.

---

## 0. Ten words you need

| word | meaning here |
|---|---|
| **kernel** | one program launched on the GPU, e.g. "run this convolution". A forward pass is a sequence of kernels. |
| **SM** | streaming multiprocessor, one of the GPU's 132 cores. A kernel is split into tiles that are spread over the SMs. |
| **tensor core** | the matrix-multiply units inside each SM; they do the convolution math in FP16 / TF32 / INT8. |
| **HBM / DRAM** | the 80 GB main memory of the GPU: 3.35 TB/s. Everything that does not fit on-chip goes through it. |
| **L2, L1 / shared memory** | on-chip memories (50 MB L2, ~256 KB per SM). Much faster, much smaller. |
| **peak** | what the chip can do at best: 989 TFLOP/s in FP16, 1979 TOP/s in INT8 (dense). |
| **layout** | how a 4-D tensor is ordered in memory. TensorRT uses vectorised layouts: *NHWC8* (channels in groups of 8, for FP16) and *NC/32HW32* (groups of 32, for INT8). |
| **reformat** | a kernel that only copies a tensor from one layout or precision to another. It does no math. |
| **Q/DQ** | QuantizeLinear / DequantizeLinear nodes in the ONNX file: "this tensor is stored in INT8 with scale *s*". TensorRT runs INT8 exactly where they are. |
| **fusion** | doing several operations in one kernel (conv + BatchNorm + ReLU), so the intermediate tensor never goes to memory. |

Tools used, in order of zoom:

1. **TensorRT engine inspector**: what each fused layer is (type, precision, layout, chosen kernel).
2. **TensorRT IProfiler**: GPU time of each layer.
3. **Nsight Systems**: the timeline of kernels, which shows idle gaps and the number of launches.
4. **Nsight Compute**: hardware counters for each kernel, showing which unit (math, on-chip memory, DRAM) is busiest.

---

## 1. The benchmark: what we want to explain

![throughput](figures/1_throughput.png)

The same weights run 13.5× faster with TensorRT INT8 than in plain PyTorch FP32. Two questions follow:

* Why is **PyTorch** so far behind TensorRT, even with mixed precision (AMP)?
* Why is **INT8 only about 1.2× faster than FP16** (2.77 vs 3.28 ms per batch of 32), when the INT8 peak is 2× the FP16 peak?

---

## 2. Counting the work: FLOPs, bytes, and the roofline

Before measuring anything, compute what the hardware *should* need. Take the most expensive layer,
`dconv_up1.conv1`: a 3 × 3 convolution from 192 channels (128 upsampled + 64 from the skip connection) to 64 channels,
on 201 × 201 pixels, batch 32.

**Math.** Every output pixel of every output channel needs `192 × 3 × 3` multiply-adds = 2 × that in FLOPs:

```
FLOPs = 2 × 32 × 201 × 201 × 64 × 192 × 9 = 286 GFLOP
time at the FP16 peak = 286e9 / 989e12 = 0.29 ms
```

**Memory.** At least the input and the output have to pass through DRAM once (2 bytes per value in FP16):

```
input  32 × 192 × 201 × 201 × 2 B = 496 MB
output 32 ×  64 × 201 × 201 × 2 B = 165 MB
time at 3.35 TB/s = 0.66 GB / 3.35 TB/s = 0.20 ms
```

The larger of the two limits wins: this layer **cannot** run faster than 0.29 ms in FP16, and math sets that limit.
The ratio of the two quantities, **arithmetic intensity** = FLOPs / bytes = 286e9 / 0.66e9 ≈ 430 FLOP/byte, says the same
in one number. The H100 can do 989e12 / 3.35e12 = **295 FLOP per byte** it loads (the *ridge point*): layers above
295 are limited by math, layers below by DRAM. In INT8 the math is twice as fast and the bytes half as many, so the
INT8 ridge is at 591.

The **roofline plot** puts every convolution on this picture: x = arithmetic intensity, y = achieved speed. The roof is
the best possible speed at that intensity.

![roofline](figures/5_roofline.png)

How to read it:

* Almost every convolution is **right of the FP16 ridge**: DRAM bandwidth is not what limits them.
* But they sit **below the roof**. `dconv_up1.conv1` measured 0.60 ms, i.e. 475 TFLOP/s = 48 % of the FP16 peak.
* `conv_last` (1 × 1, 64 → 19 channels) has almost no math per byte and sits on the DRAM slope, as expected.
* `dconv_down1.conv1` (19 input channels) is far below everything: 19 is not a multiple of 8 or 32, so the tensor-core
  tiles are partly padding.

So what *is* the wall for the layers below the roof? That needs the hardware counters (section 5).

---

## 3. Where the time goes, layer by layer

TensorRT fuses conv + BatchNorm + ReLU into one kernel, so the FP16 engine has only 19 layers. The strip below shows
them in execution order, each as wide as its GPU time (batch 32):

![layer strip](figures/2_layer_strip.png)

* **FP16**: 71 % of the time is convolution (blue). The rest is the two upsamples (aqua), the max-pools (yellow) and
  a few copies (orange): input FP32 → FP16, output FP16 → FP32, and the copies that build each `torch.cat`.
* **INT8**: the blue blocks are shorter, as hoped, but five more orange blocks appear (24 layers instead of 19).

The waterfall below adds up the change from FP16 to INT8, class by class:

![waterfall](figures/3_waterfall_fp16_to_int8.png)

INT8 saves 0.88 ms in the convolutions and gives 0.47 ms back in conversions: half the gain is lost.
(These are sums of per-layer times; the profiler synchronises after each layer, so they are slightly above the
end-to-end times. The end-to-end difference is 3.28 → 2.77 ms.)

### Why the conversions appear

A conversion reads a tensor and writes it again in another precision or layout; it costs pure memory traffic. The
biggest one in the INT8 engine converts the upsampled 128-channel full-resolution tensor from FP16/NHWC8 to INT8/NC/32HW32:

```
32 × 128 × 201 × 201 values: read 2 B + write 1 B each = 0.50 GB  ->  ≥ 0.15 ms at 3.35 TB/s; measured ≈ 0.31 ms
```

They appear because the exported Q/DQ graph treats each **skip tensor** (the output of `dconv_down1` and `dconv_down2`)
in two different ways:

```
conv -> ReLU -> Q(scale s_pool) -> MaxPool -> ...           (quantized for the encoder path)
            \-> Concat -> Q(scale s_cat) -> conv            (kept in FP16, quantized again after the concat)
```

Two consumers with different precisions force TensorRT to keep the conv output in FP16 and to run two separate
quantize kernels over the full-resolution tensor. On top of that, the bilinear upsample has no Q/DQ, so it runs in
FP16 with a layout conversion before and after it. And because the model reuses one `nn.MaxPool2d` module for both
pooling steps, both got the *same* quantizer, calibrated on two different tensors. Section 7 tests the fix.

---

## 4. Convolution by convolution: why not 2×?

![conv by conv](figures/4_conv_by_conv.png)

Even the convolutions alone do not all get the 2× that the peak numbers promise, and the split is sharp. The label
on each row says in which precision the INT8 engine's convolution **writes its output**. That is decided by the
next layer: a conv can write INT8 only if whatever reads its output also takes INT8.

* The six convolutions that write INT8 are **1.5–2.8× faster**. Each feeds the next conv of its own block, which
  has a Q/DQ on its input.
* The four that write FP16 or FP32 gain only **1.1–1.2×**. They are exactly the convolutions whose output
  goes to an FP16 consumer: `dconv_down1.conv2` and `dconv_down2.conv2` feed the skip concat, while `dconv_down3.conv2` and
  `dconv_up2.conv2` feed the bilinear upsample. Writing 2 or 4 bytes per value instead of 1 doubles or quadruples the
  output traffic, and these kernels become limited by memory (next section).
* `dconv_down1.conv1` gets 2.8×, more than 2×: its FP16 kernel was poor (19 input channels, 14 % of peak), and the
  INT8 kernel handles the padding better. Part of this is a different kernel choice, not INT8 math alone.
* `conv_last` gets nothing: it is limited by DRAM (section 2), and its output is FP32 either way.

So the precision boundary costs twice: once in the conversion kernels (section 3), and once in the slower
convolutions that sit just before it.

---

## 5. Hardware counters: compute-bound, memory-bound, or neither?

Nsight Compute replays each kernel and reads the hardware counters. For each kernel it reports how busy each unit was,
as % of its peak: SM (instruction issue), tensor pipe, the busiest memory unit (L1/shared, L2 or DRAM), and DRAM alone.
A simple reading rule:

* **compute-bound**: SM / tensor pipe is the busiest unit (≥ 60 %).
* **memory-bound**: a memory unit is the busiest (≥ 60 %). *Which* memory matters: DRAM, or on-chip.
* **latency-bound**: nothing reaches 60 %; the kernel is too small or stalls, and the GPU is half empty.

Selected FP16 kernels at batch 32:

| layer | time | tensor pipe | busiest memory unit | DRAM | reading |
|---|---|---|---|---|---|
| `dconv_up2.conv1` (384 → 128 ch, 100²) | 407 µs | 92 % | 93 % | 24 % | at the limit of both math and on-chip memory |
| `dconv_down3.conv2` (256 ch, 50²) | 145 µs | 88 % | 69 % | 14 % | compute-bound |
| `dconv_up1.conv1` (192 → 64 ch, 201²) | 611 µs | 62 % | 73 % | 32 % | on-chip memory (L1/L2), not DRAM |
| `dconv_down1.conv2` (64 ch, 201²) | 240 µs | 53 % | 80 % | 39 % | on-chip memory (L1/L2), not DRAM |
| `maxpool_1` | 68 µs | – | 87 % | 87 % | DRAM-bound, as a pooling layer should be |

This corrects a natural first guess ("the GPU is starved by memory bandwidth"). **DRAM never limits the 3 × 3
convolutions** (14–39 % busy). The deep, wide convolutions are compute-bound. The full-resolution convolutions with
only 64 output channels keep the on-chip memories busier than the tensor cores: each tile of input pixels is loaded
into shared memory and reused for only 64 output channels, so there is less math per byte moved on-chip. Only the
max-pools (81–87 %) and `conv_last` (75 %) come close to the DRAM limit; the conversion kernels reach 40–65 %.

The INT8 engine's largest single kernel is the `permutationKernelPLC3` conversion (37 % of the INT8 GPU time in
Nsight Systems). Nsight Compute shows ~80 % SM and ~45 % DRAM for it: it is limited by its own index arithmetic, not
by bandwidth. It is pure overhead.

---

## 6. Batch size: why one window at a time wastes the GPU

![batch size](figures/6_batch_size.png)

**(a)** One window costs 0.22 ms alone but 0.10 ms per window in a batch of 32 (FP16). **(b)** Nsight Compute shows why:
at batch 1 the SMs are only 26–28 % busy. Every kernel is short (~10 µs) and every layer of the batch-1 table is
"latency-bound".

A rough count shows the cause. A convolution is computed as a matrix product with one row per output pixel, cut into
tiles of, say, 128 × 128. In `dconv_down3` (50 × 50 pixels, 256 channels):

```
batch 1 : 50 × 50 = 2,500 rows -> 20 row tiles × 2 channel tiles =    40 tiles for 132 SMs  (~30 % of the GPU)
batch 32: 32 × 2,500 = 80,000 rows                               -> 1,250 tiles             (~9 full waves)
```

At batch 1 the GPU is not too slow; it is too **wide** for one 201 × 201 window.

Is kernel *launch* overhead the issue? Nsight Systems shows the GPU busy for 87 % of the wall time at batch 1
(FP16), and replaying the whole forward pass from a **CUDA Graph** (one launch instead of 19) saves only
7–10 % (FP16 0.215 → 0.201 ms, INT8 0.211 → 0.189 ms; at batch 32, 1–3 %). Launches cost a little; the small kernels cost most.
Batching windows, or running several ensemble members side by side on separate CUDA streams, is the lever.

---

## 7. Why PyTorch is 11–12× slower than TensorRT FP16

![pytorch vs tensorrt](figures/7_pytorch_vs_tensorrt.png)

(GPU kernel time per forward at batch 32, from `torch.profiler`; TensorRT from its layer profiler.)

* **No fusion.** PyTorch runs conv, BatchNorm and ReLU as separate kernels (205 kernels per forward at batch 32
  vs TensorRT's 19). Each BatchNorm or ReLU reads and writes the full activation once more: 5.2 ms in FP32 (pink).
* **A slow upsample.** `F.interpolate(mode="bilinear")` takes 4.8 ms per forward. The kernel reaches 2–8 % of the
  SM throughput; TensorRT's Resize does the same work in 0.24 ms (20× faster).
* **FP32 math.** The PyTorch FP32 convolutions use the CUDA cores, not the tensor cores (31 ms vs 2.3 ms).
* **AMP helps the convolutions only.** With autocast the convs drop to 2.4 ms, but the unfused BatchNorm/ReLU
  (6.3 ms), the same upsample (4.8 ms) and the FP32 ↔ FP16 casts (orange) remain: 16.3 ms in total.
  At batch 1, AMP is limited by the CPU: Nsight Systems shows the GPU only 58 % busy, waiting for Python to launch
  ~110 kernels.

---

## 8. What the profile changed in the plan

| profile finding | action |
|---|---|
| INT8 adds 0.47 ms of conversions around skip tensors and Resize, and the 4 convs before them must write FP16/FP32 | share one INT8 scale per skip tensor and quantize the Resize: **done, INT8 1.16× → 1.67× over FP16** ([section 9](#9-the-profile-guided-int8-fix)) |
| batch 1 fills ~27 % of the SMs | serve batches; run the 3 ensemble members on concurrent streams |
| launch overhead is small (CUDA Graph −7…10 % at batch 1) | use CUDA Graphs for batch-1 serving, but expect little |
| PyTorch: unfused BN/ReLU and a 20× slower upsample | for PyTorch deployment fold BN, use `torch.compile`; or just use TensorRT |
| full-resolution 64-channel convs limited on-chip | not fixable by quantization; would need a different architecture (e.g. fewer full-resolution channels) |

---

## 9. The profile-guided INT8 fix

Sections 3 and 4 point to one cause: every place where an INT8 tensor meets an FP16 consumer costs a conversion
kernel *and* slows down the convolution in front of it. The fix is to edit the Q/DQ graph so that there are no such
places ([stemq/qdq_surgery.py](../stemq/qdq_surgery.py)). There is no retraining and no new calibration; it only
rewires the exported ONNX file:

* **A, as exported**: the engine profiled above.
* **B, shared skip scales**: each skip tensor is quantized **once**, and the max-pool and the concat read the same
  INT8 copy. The scale is the one ModelOpt calibrated for the concat input, which already covers the skip tensor
  (plus the upsampled half). Max-pool output values are a subset of its input values, so the same scale is valid
  after the pool. This also removes the shared-max-pool quantizer.
* **C, B + INT8 upsample**: a Q/DQ in front of each bilinear Resize, with the scale of the concat it feeds. Bilinear
  interpolation averages neighbouring values, so its output stays inside the input range and one scale fits both sides.

![int8 fix](figures/8_int8_fix.png)

| batch 32, blur 00_01 / member 0 | layers | conv | conversions | end-to-end | vs FP16 |
|---|---|---|---|---|---|
| TensorRT FP16 | 19 | 2.32 ms | 0.57 ms | 3.22 ms | 1.00× |
| INT8 A, as exported | 24 | 1.45 ms | 1.03 ms | 2.77 ms | 1.16× |
| INT8 B, shared skip scales | 20 | 1.33 ms | 0.63 ms | 2.23 ms | 1.45× |
| INT8 C, + INT8 upsample | **18** | **1.26 ms** | **0.40 ms** | **1.93 ms** | **1.67×** |

(Batch 1: FP16 0.220 ms, A 0.216, B 0.180, C 0.167 ms; with CUDA Graph replay C reaches 0.149 ms. All variants were
timed in the same job, interleaved over 3 rounds.)

What happened, layer by layer:

* In C **every tensor stays INT8 in the NC/32HW32 layout** from the first convolution to `conv_last`. It has one layer
  fewer than the FP16 engine.
* The prediction from section 4 holds: the four convolutions that had to write FP16/FP32 are now free to write INT8,
  and they went from 1.10–1.31× to **1.66–1.86×** faster than FP16 (`dconv_down1.conv2` 0.194 → 0.118 ms,
  `dconv_down2.conv2` 0.132 → 0.089, `dconv_down3.conv2` 0.092 → 0.070, `dconv_up2.conv2` 0.132 → 0.087).
* What is left of the orange: the FP32 → INT8 quantize of the network input (0.09 ms, unavoidable while the input
  arrives in FP32) and two copies that place the upsampled tensors into the concat buffers (0.10 + 0.20 ms).

**Accuracy (all 15 models, 207 held-out windows each).** The edit changes some scales, e.g. the `dconv_down1` skip
tensor goes from 0.040 (shared max-pool quantizer) to 0.064 (concat quantizer), so it has to be checked:

| | Dice − FP32 Dice, mean (range) | mask IoU vs FP32, mean (worst) |
|---|---|---|
| INT8 A, as exported | +0.0014 (−0.0022 to +0.0041) | 0.929 (0.914) |
| INT8 B, shared skip scales | +0.0012 (−0.0042 to +0.0052) | 0.926 (0.909) |
| INT8 C, + INT8 upsample | +0.0037 (−0.0003 to +0.0075) | 0.923 (0.904) |

Dice against the ground truth does not get worse; in C it is slightly higher. Agreement with the FP32 masks drops a
little, by 0.003 (B) and 0.007 (C) in mean IoU; no model improves (C: every model drops, by 0.002–0.012). This project selects INT8 settings by
agreement with FP32, not by Dice (a higher Dice on the evaluation windows is not evidence of a better model), so C is a
trade: **1.43× faster than the INT8 engine as exported, for 0.7 points of mask IoU**. FP16 (IoU ≥ 0.996) remains the
choice when exact agreement with the trained model matters.

Possible next steps: calibrate each shared scale directly (one percentile over all tensors that share it) instead of
reusing the concat scale, which may recover some IoU; and remove the two concat copies (≈0.3 ms).

---

## Reproducing

```bash
sbatch slurm/profile_gpu.sh          # IProfiler + inspector + CUDA Graphs + torch.profiler, Nsight Systems, Nsight Compute
python scripts/profile_report.py     # -> results/profile_gpu.md, results/profile_layers_<GPU>.json
python scripts/plot_profile.py       # -> docs/figures/*.png
```

The Nsight Systems trace is in [profiles/](../profiles/) and opens in the Nsight Systems GUI (`nsys-ui`): each
backend/batch is an NVTX range named e.g. `trt_int8_b32`.
