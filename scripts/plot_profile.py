"""Figures for docs/PROFILING.md from the profiling results (no GPU needed).

Inputs : results/profile_layers_<GPU>.json (scripts/profile_report.py), results/profile_gpu_<GPU>.json,
         results/profile_ncu_<GPU>.json, results/gpu_<GPU>.json, results/gpu_int8_<GPU>.json,
         results/int8_qdq_fix_<GPU>.json (optional, scripts/int8_qdq_fix.py)
Output : docs/figures/*.png
usage  : python scripts/plot_profile.py [--gpu NVIDIA_H100_80GB_HBM3]
"""
import os, re, json, argparse
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); ap.add_argument("--gpu", default="NVIDIA_H100_80GB_HBM3"); a = ap.parse_args()
OUT = f"{ROOT}/docs/figures"; os.makedirs(OUT, exist_ok=True)
J = lambda n: json.load(open(f"{ROOT}/results/{n}_{a.gpu}.json"))
LAY, PROF, NCU = J("profile_layers"), J("profile_gpu"), J("profile_ncu")
BENCH, BENCH8 = J("gpu")["bench"], J("gpu_int8")["bench"]
FIX = J("int8_qdq_fix") if os.path.exists(f"{ROOT}/results/int8_qdq_fix_{a.gpu}.json") else None
PEAK = {"FP16": 989.4, "INT8": 1978.9, "TF32": 494.7}; HBM = 3350.0          # H100 SXM5 dense, TFLOP/s and GB/s

# design tokens (light surface): text inks, recessive grid, categorical slots in fixed order
SURF, INK, INK2, GRID, OTHER = "#ffffff", "#191919", "#666666", "#e6e6e6", "#b3b3b3"
S = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
CLS = {"conv": S[0], "quantize/reformat": S[1], "upsample": S[2], "maxpool": S[3], "batchnorm + ReLU": S[4], "other": OTHER}
LABEL = {"conv": "convolution", "quantize/reformat": "conversion (quantize, cast, layout)", "upsample": "bilinear upsample",
         "maxpool": "max-pool", "batchnorm + ReLU": "BatchNorm + ReLU (unfused)", "other": "other"}
plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.titlecolor": INK,
                     "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.dpi": 150,
                     "savefig.facecolor": SURF, "axes.spines.top": False, "axes.spines.right": False})


def style(ax, grid="x"):
    ax.grid(axis=grid, color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
    for s in ("left", "bottom"): ax.spines[s].set_color(GRID)


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", bbox_inches="tight", pad_inches=0.15); plt.close(fig); print("wrote", f"docs/figures/{name}.png")


def legend(ax, keys, **kw):
    ax.legend(handles=[Patch(color=CLS[k], label=LABEL[k]) for k in keys], frameon=False, ncol=len(keys), handlelength=1.0,
              handleheight=1.0, columnspacing=1.2, labelcolor=INK, **kw)


# ---------- 1. throughput ladder (batch 32) ----------
ladder = [("PyTorch FP32", BENCH["pytorch_fp32_strict"]), ("PyTorch TF32", BENCH["pytorch_tf32"]), ("PyTorch AMP (FP16)", BENCH["pytorch_amp_fp16"]),
          ("ONNX Runtime CUDA", BENCH["ort_cuda_fp32"]), ("TensorRT TF32", BENCH["trt_tf32"]), ("TensorRT FP16", BENCH["trt_fp16"]),
          ("TensorRT INT8*", BENCH8["trt_int8_pct99.99"])]
w = [r["32"]["windows_per_s"] for _, r in ladder]
fig, ax = plt.subplots(figsize=(7.2, 3.4)); y = np.arange(len(ladder))[::-1]
ax.barh(y, w, height=0.55, color=S[0])
for yi, wi in zip(y, w):
    ax.text(wi + 150, yi, f"{wi:,.0f}  ({wi / w[0]:.1f}×)", va="center", fontsize=9, color=INK)
ax.set_yticks(y, [n for n, _ in ladder]); ax.set_xlim(0, max(w) * 1.25); ax.set_xlabel("windows per second (batch 32; higher is better)")
ax.set_title(f"Same network, same GPU: {w[-1] / w[0]:.1f}× more throughput from the runtime alone", pad=10); style(ax)
ax.text(0, -0.22, "H100 80GB, one 201×201×19 window = one forward. ×: relative to PyTorch FP32. *INT8 from a separate benchmark run.",
        transform=ax.transAxes, fontsize=8, color=INK2)
save(fig, "1_throughput")

# ---------- 2. layer-by-layer strip (batch 32) ----------
strips = [("TensorRT FP16", LAY["fp16_b32"]), ("TensorRT INT8, as exported", LAY["int8_b32"])]
if FIX:
    for v, nm in (("B", "INT8, shared skip scales"), ("C", "INT8, + INT8 upsample")):
        if v in FIX["bench"]:
            Lv = FIX["bench"][v]
            strips.append((nm, [dict(type=l["category"], ms=Lv["layer_ms_b32"].get(l["name"], 0.0)) for l in Lv["layers"]]))
fig, ax = plt.subplots(figsize=(9.2, 0.75 + 0.62 * len(strips)))
for i, (nm, R) in enumerate(strips):
    yi = len(strips) - 1 - i; x = 0.0
    for r in R:
        c = r["type"] if r["type"] in CLS else "other"
        ax.barh(yi, r["ms"], left=x, height=0.5, color=CLS[c], edgecolor=SURF, linewidth=1.5); x += r["ms"]
    ax.text(x + 0.04, yi, f"{x:.2f} ms · {len(R)} layers", va="center", fontsize=9, color=INK)
ax.set_yticks(range(len(strips)), [n for n, _ in strips][::-1]); ax.set_xlim(0, 4.1)
ax.set_xlabel("GPU time, ms (layers in execution order; batch 32, TensorRT per-layer profiler)")
ax.set_title("INT8 shrinks the convolutions (blue) but adds conversions (orange)" + ("; the fixes remove most of them" if FIX else ""), pad=24); style(ax)
legend(ax, ["conv", "quantize/reformat", "upsample", "maxpool"], loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8.5)
save(fig, "2_layer_strip")

# ---------- 3. waterfall: FP16 -> INT8 ----------
def by_class(R):
    d = defaultdict(float)
    for r in R: d[r["type"]] += r["ms"]
    return d
f16, i8 = by_class(LAY["fp16_b32"]), by_class(LAY["int8_b32"])
steps = [("conv", i8["conv"] - f16["conv"]), ("quantize/reformat", i8["quantize/reformat"] - f16["quantize/reformat"]),
         ("upsample", i8["upsample"] - f16["upsample"]), ("maxpool", i8["maxpool"] - f16["maxpool"])]
T16, T8 = sum(f16.values()), sum(i8.values())
fig, ax = plt.subplots(figsize=(7.2, 3.6)); x, lvl = 0, T16
ax.bar(x, T16, width=0.55, color=OTHER); ax.text(x, T16 + 0.05, f"{T16:.2f} ms", ha="center", fontsize=9)
for k, d in steps:
    x += 1; lo = min(lvl, lvl + d)
    ax.bar(x, abs(d), bottom=lo, width=0.55, color=CLS[k])
    ax.text(x, max(lvl, lvl + d) + 0.05, "0.00" if abs(d) < 0.005 else f"{d:+.2f}", ha="center", fontsize=9)
    ax.plot([x - 1 + 0.275, x - 0.275], [lvl, lvl], color=INK2, lw=0.8); lvl += d
x += 1; ax.plot([x - 1 + 0.275, x - 0.275], [lvl, lvl], color=INK2, lw=0.8)
ax.bar(x, T8, width=0.55, color=OTHER); ax.text(x, T8 + 0.05, f"{T8:.2f} ms", ha="center", fontsize=9)
ax.set_xticks(range(x + 1), ["FP16\nengine", "convolutions\n(INT8 math)", "quantize /\nconversions", "upsample", "max-pool", "INT8\nengine"])
ax.set_ylim(2.0, 3.65); ax.set_ylabel("layer time sum, ms (batch 32)")
ax.set_title(f"INT8 saves {-steps[0][1]:.2f} ms in the convs, then spends {steps[1][1]:.2f} ms converting data", pad=10); style(ax, "y")
ax.text(0, -0.3, "y axis starts at 2 ms to make the steps visible; the bars are a waterfall (each step starts where the previous ended).",
        transform=ax.transAxes, fontsize=8, color=INK2)
save(fig, "3_waterfall_fp16_to_int8")

# ---------- 4. conv by conv ----------
c16 = {r["layer"]: r for r in LAY["fp16_b32"] if r["type"] == "conv"}; c8 = {r["layer"]: r for r in LAY["int8_b32"] if r["type"] == "conv"}
names = [k for k in c16 if k in c8]
fig, ax = plt.subplots(figsize=(7.6, 4.6)); y = np.arange(len(names))[::-1]; h = 0.36
ax.barh(y + h / 2, [c16[k]["ms"] for k in names], height=h, color=S[0], label="FP16", edgecolor=SURF, linewidth=1)
ax.barh(y - h / 2, [c8[k]["ms"] for k in names], height=h, color=S[1], label="INT8", edgecolor=SURF, linewidth=1)
for yi, k in zip(y, names):
    ax.text(max(c16[k]["ms"], c8[k]["ms"]) + 0.01, yi, f"{c16[k]['ms'] / c8[k]['ms']:.1f}×", va="center", fontsize=9)
lbl = [f"{k}  → writes {c8[k]['io'].split('→')[1]}" for k in names]
ax.set_yticks(y, lbl); ax.set_xlabel("ms per batch of 32"); style(ax)
ax.set_title("INT8 convs gain 1.5–2.8× when they can write INT8, 1.0–1.2× when not", pad=10)
ax.text(0, -0.17, "Label: output precision of the INT8 engine's conv (set by what the next layer accepts). Right: FP16 time / INT8 time.",
        transform=ax.transAxes, fontsize=8, color=INK2)
ax.legend(frameon=False, loc="lower right", labelcolor=INK)
save(fig, "4_conv_by_conv")

# ---------- 5. roofline ----------
fig, ax = plt.subplots(figsize=(7.4, 4.8)); xs = np.logspace(0, 3.6, 200)
for p, col, ls in (("FP16", INK2, "-"), ("INT8", INK2, "--")):
    ax.plot(xs, np.minimum(PEAK[p], xs * HBM / 1000), color=col, lw=1.2, ls=ls)
    ax.text(1.2, PEAK[p] * 1.08, f"{p} peak {PEAK[p]:.0f} TFLOP/s", ha="left", fontsize=8.5, color=INK2)
ax.text(1.6, 1.6 * HBM / 1000 * 1.35, "HBM 3.35 TB/s", rotation=33, fontsize=8.5, color=INK2)
for p, R, col in (("FP16", LAY["fp16_b32"], S[0]), ("INT8", LAY["int8_b32"], S[1])):
    C = [r for r in R if r["type"] == "conv"]
    ax.scatter([r["ai"] for r in C], [r["tflops"] for r in C], s=46, color=col, edgecolor=SURF, linewidth=1.5, zorder=3, label=f"{p} convolutions")
OFF = {"dconv_up1.conv1": (-175, -42), "dconv_down1.conv2": (8, -16), "conv_last": (8, -12), "dconv_down1.conv1": (8, -4), "dconv_down3.conv1": (8, -14)}
for r in LAY["fp16_b32"]:
    if r["layer"] in OFF:
        ax.annotate(f"{r['layer']} (FP16)", (r["ai"], r["tflops"]), xytext=OFF[r["layer"]], textcoords="offset points", fontsize=8, color=INK,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6) if r["layer"] == "dconv_up1.conv1" else None)
for p, ls in (("FP16", "-"), ("INT8", "--")):
    rid = PEAK[p] * 1000 / HBM; ax.plot([rid, rid], [5, PEAK[p]], color=GRID, lw=1, ls=ls, zorder=1)
    ax.text(rid * 0.93, 6, f"{p} ridge {rid:.0f}", rotation=90, ha="right", va="bottom", fontsize=8, color=INK2)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1, 4000); ax.set_ylim(5, 4000)
ax.set_xlabel("arithmetic intensity, FLOP per byte of DRAM traffic (minimum, from tensor shapes)"); ax.set_ylabel("achieved TFLOP/s (TOP/s for INT8)")
ax.set_title("Roofline, batch 32: DRAM is not the wall, but most convs stay below peak", pad=10); style(ax, "both")
ax.legend(frameon=False, loc="center right", bbox_to_anchor=(1, 0.3), labelcolor=INK)
save(fig, "5_roofline")

# ---------- 6. batch size: per-window cost and how busy the GPU is ----------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw=dict(width_ratios=[1.1, 1], wspace=0.35))
bs = [1, 8, 32]
for nm, r, col in (("TensorRT FP16", BENCH["trt_fp16"], S[0]), ("TensorRT INT8", BENCH8["trt_int8_pct99.99"], S[1]), ("PyTorch FP32", BENCH["pytorch_fp32_strict"], S[2])):
    v = [1000 / r[str(b)]["windows_per_s"] for b in bs]
    ax1.plot(bs, v, color=col, lw=2, marker="o", ms=6, mec=SURF, mew=1.5)
    ax1.text(36, v[-1], nm, va="center", fontsize=8.5)
ax1.set_xscale("log", base=2); ax1.set_yscale("log"); ax1.set_xticks(bs, [str(b) for b in bs]); ax1.set_xlim(0.8, 130)
ax1.set_yticks([0.1, 0.2, 0.5, 1, 2], ["0.1", "0.2", "0.5", "1", "2"])
ax1.set_xlabel("batch size (windows per call)"); ax1.set_ylabel("ms per window (lower is better)")
ax1.set_title("(a) Cost per window falls with batch size", pad=8); style(ax1, "both")
tags = [("TensorRT FP16", "trt_fp16", S[0]), ("TensorRT INT8", "trt_int8", S[1])]; xg = np.arange(2); h = 0.36
for j, (nm, t, col) in enumerate(tags):
    vals = []
    for b in (1, 32):
        ks = NCU[f"{t}_b{b}"]["kernels"]; tot = sum(k["us"] for k in ks); vals.append(sum(k["sm"] * k["us"] for k in ks) / tot)
    ax2.bar(xg + (j - 0.5) * h, vals, width=h, color=col, edgecolor=SURF, linewidth=1, label=nm)
    for xi, v in zip(xg + (j - 0.5) * h, vals): ax2.text(xi, v + 1.5, f"{v:.0f} %", ha="center", fontsize=8.5)
ax2.set_xticks(xg, ["batch 1", "batch 32"]); ax2.set_ylim(0, 100); ax2.set_ylabel("SM throughput, % of peak (time-weighted)")
ax2.set_title("(b) At batch 1 the GPU is three-quarters idle", pad=8); style(ax2, "y"); ax2.legend(frameon=False, labelcolor=INK, loc="upper left")
save(fig, "6_batch_size")

# ---------- 7. PyTorch vs TensorRT by operation ----------
def kcls(k):
    s = k.lower()
    if "upsample" in s: return "upsample"
    if "max_pool" in s: return "maxpool"
    if "bn_fw" in s or "batch_norm" in s or "elementwise" in s or "relu" in s: return "batchnorm + ReLU"
    if any(x in s for x in ("conv", "fprop", "sgemm", "xmma", "gemm", "winograd", "cutlass", "fft", "cf32", "complex")): return "conv"
    if "copy" in s or "cast" in s or "nchwtonhwc" in s or "nhwctonchw" in s: return "quantize/reformat"
    return "other"
bars = []
for nm, key in (("PyTorch FP32", "pytorch_fp32_b32"), ("PyTorch AMP", "pytorch_amp_b32")):
    d = defaultdict(float)
    for r in PROF["pytorch_kernels"][key]: d[kcls(r["kernel"])] += r["ms_per_forward"]
    bars.append((nm, d))
bars.append(("TensorRT FP16", by_class(LAY["fp16_b32"])))
order = ["conv", "batchnorm + ReLU", "upsample", "maxpool", "quantize/reformat", "other"]
fig, ax = plt.subplots(figsize=(9, 2.9))
for i, (nm, d) in enumerate(bars):
    yi = len(bars) - 1 - i; x = 0
    for k in order:
        if d.get(k, 0) > 0:
            ax.barh(yi, d[k], left=x, height=0.5, color=CLS[k], edgecolor=SURF, linewidth=1.5)
            if d[k] > 2.5: ax.text(x + d[k] / 2, yi, f"{d[k]:.1f}", ha="center", va="center", fontsize=8.5, color="#ffffff" if k == "conv" else INK)
            x += d[k]
    ax.text(x + 0.4, yi, f"{x:.1f} ms", va="center", fontsize=9)
ax.set_yticks(range(len(bars)), [n for n, _ in bars][::-1]); ax.set_xlim(0, 50)
ax.set_xlabel("GPU kernel time per forward, ms (batch 32)"); style(ax)
ax.set_title("Where PyTorch spends its time: not only the convolutions", pad=24)
legend(ax, order[:5], loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8)
save(fig, "7_pytorch_vs_tensorrt")

# ---------- 8. the profile-guided INT8 fix: speed and agreement with FP32 ----------
if FIX:
    B, M = FIX["bench"], FIX["members"]
    V = [("fp16", "TensorRT FP16", OTHER), ("A", "INT8 as exported", S[0]), ("B", "INT8, shared skip scales", S[1]), ("C", "INT8, + INT8 upsample", S[2])]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw=dict(width_ratios=[1.15, 1], wspace=0.55))
    xg = np.arange(2); h = 0.2
    for j, (v, nm, col) in enumerate(V):
        t = [B[v]["e2e"][f"b{b}"]["ms_median"] / b * 1000 for b in (1, 32)]          # µs per window
        xs = xg + (j - 1.5) * h
        ax1.bar(xs, t, width=h, color=col, edgecolor=SURF, linewidth=1, label=nm)
        for xi, ti in zip(xs, t): ax1.text(xi, ti + 3, f"{ti:.0f}", ha="center", fontsize=8)
    ax1.set_xticks(xg, ["batch 1", "batch 32"]); ax1.set_ylabel("µs per window (lower is better)"); ax1.set_ylim(0, 250)
    ax1.set_title("(a) Latency per window", pad=8); style(ax1, "y")
    ax1.legend(frameon=False, labelcolor=INK, fontsize=8, loc="upper right")
    keys = list(M); rng = np.random.default_rng(0)
    for j, (v, nm, col) in enumerate(V[1:]):
        iou = np.array([M[k][v]["mask_iou_vs_fp32"] for k in keys])
        ax2.scatter(j + rng.uniform(-0.12, 0.12, len(iou)), iou, s=30, color=col, edgecolor=SURF, linewidth=1.2, zorder=3)
        ax2.plot([j - 0.25, j + 0.25], [iou.mean()] * 2, color=INK, lw=1.5)
        ax2.text(j + 0.28, iou.mean(), f"{iou.mean():.3f}", va="center", fontsize=8.5)
    ax2.set_xticks(range(3), ["as exported", "shared skip\nscales", "+ INT8\nupsample"]); ax2.set_xlim(-0.5, 2.7)
    ax2.set_ylabel("mask IoU vs PyTorch FP32"); ax2.set_ylim(0.895, 0.95)
    ax2.set_title("(b) Agreement with FP32, 15 models", pad=8); style(ax2, "y")
    ax2.text(0, -0.3, "TensorRT FP16: IoU ≥ 0.996. Dots: one model each (5 blur ranges × 3 members); line: mean.",
             transform=ax2.transAxes, fontsize=8, color=INK2)
    r = lambda v: B["fp16"]["e2e"]["b32"]["ms_median"] / B[v]["e2e"]["b32"]["ms_median"]
    fig.suptitle(f"Removing the precision boundaries: INT8 goes from {r('A'):.2f}× to {r('C'):.2f}× over FP16 (batch 32)", x=0.07, ha="left", fontsize=11.5, fontweight="bold", y=1.04)
    save(fig, "8_int8_fix")
