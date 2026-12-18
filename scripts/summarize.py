"""Collect results/blur_*.json and results/sensitivity_*.json into markdown tables (results/summary.md)."""
import os, json, glob
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
L = []
rs = [json.load(open(f)) for f in sorted(glob.glob(f"{ROOT}/results/blur_*.json"))]
if rs:
    th = rs[0]["threads"]
    L += ["## FP32 vs INT8, per blur range (mean over the 3 ensemble members; each on its own test windows)", "",
          f"| blur σ (Å) | model | Dice @0.5 | ΔDice vs FP32 | prob. MAE | mask IoU vs FP32 | size (MB) | CPU ms, batch 1, {th} threads | speed-up | CPU ms, 1 thread |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rs:
        M = r["members"].values(); g = lambda f: np.mean([f(m) for m in M])
        f32 = g(lambda m: m["fp32"]["seg"]["dice"]); t32 = g(lambda m: m["fp32"][f"ms_batch1_{th}threads"])
        L.append(f"| {r['blur_sigma_A'][0]:.2f}–{r['blur_sigma_A'][1]:.2f} | FP32 | {f32:.4f} | – | – | – | {g(lambda m: m['fp32']['size_MB']):.2f} | "
                 f"{t32:.0f} | 1.00× | {g(lambda m: m['fp32']['ms_batch1_1threads']):.0f} |")
        for s in r["schemes"]:
            t = g(lambda m: m[s][f"ms_batch1_{th}threads"])
            L.append(f"| | {s} | {g(lambda m: m[s]['seg']['dice']):.4f} | {g(lambda m: m[s]['seg']['dice']) - f32:+.4f} | "
                     f"{g(lambda m: m[s]['fidelity']['prob_mae']):.1e} | {g(lambda m: m[s]['fidelity']['mask_iou_fp32_vs_int8']):.3f} | "
                     f"{g(lambda m: m[s]['size_MB']):.2f} | {t:.0f} | {t32 / t:.2f}× | {g(lambda m: m[s]['ms_batch1_1threads']):.0f} |")
    L += ["", "## 3-member ensemble (mean probability), member-0 test windows", "",
          "| blur σ (Å) | FP32 Dice | int8_all Dice | int8_mixed Dice | int8_all mask IoU vs FP32 | int8_mixed mask IoU vs FP32 |", "|---|---|---|---|---|---|"]
    for r in rs:
        e = r["ensemble_on_member0_test"]
        L.append(f"| {r['blur_sigma_A'][0]:.2f}–{r['blur_sigma_A'][1]:.2f} | {e['fp32']['dice']:.4f} | {e['int8_all']['seg']['dice']:.4f} | "
                 f"{e['int8_mixed']['seg']['dice']:.4f} | {e['int8_all']['mask_iou_fp32_vs_int8']:.3f} | {e['int8_mixed']['mask_iou_fp32_vs_int8']:.3f} |")
for f in sorted(glob.glob(f"{ROOT}/results/sensitivity_*.json")):
    s = json.load(open(f))
    L += ["", f"## Per-layer sensitivity (blur {s['blur']}, member {s['member']}; FP32 Dice {s['fp32_dice']:.4f})", "",
          "| configuration | Dice | ΔDice | prob. MAE | mask IoU vs FP32 |", "|---|---|---|---|---|"]
    for k, v in s["layers"].items():
        L.append(f"| {k} | {v['dice']:.4f} | {v['d_dice']:+.4f} | {v['prob_mae']:.1e} | {v['mask_iou_fp32_vs_int8']:.3f} |")
open(f"{ROOT}/results/summary.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))

# ---- GPU (TensorRT / ONNX Runtime / PyTorch) ----
G = []
for f in sorted(glob.glob(f"{ROOT}/results/gpu_*.json")):
    if os.path.basename(f).startswith("gpu_int8_"): continue
    g = json.load(open(f))
    if len(g["members"]) < 15: continue                     # skip single-model test runs
    names = ["pytorch_tf32", "pytorch_amp_fp16", "ort_cuda_fp32", "trt_tf32", "trt_fp16"]
    G += ["", f"## GPU: {g['gpu'].replace('_', ' ')} (TensorRT {g['tensorrt']}, ONNX Runtime {g['onnxruntime']}, torch {g['torch']})", "",
          "Accuracy over all 15 models (5 blur ranges x 3 members, 207 held-out windows each); reference = PyTorch FP32 with TF32 off.", "",
          "| backend | mean ΔDice vs FP32 | worst ΔDice | mean mask IoU vs FP32 | worst mask IoU |", "|---|---|---|---|---|"]
    for n in names:
        dd = [r[n]["seg"]["dice"] - r["pytorch_fp32"]["seg"]["dice"] for r in g["members"].values()]
        io = [r[n]["mask_iou_vs_fp32"] for r in g["members"].values()]
        G.append(f"| {n} | {np.mean(dd):+.5f} | {max(dd, key=abs):+.5f} | {np.mean(io):.4f} | {min(io):.4f} |")
    G += ["", "Speed (one model; architecture identical for all 15), CUDA-event timing, input already on the GPU:", "",
          "| backend | batch 1 ms | speed-up | batch 8 windows/s | batch 32 windows/s | speed-up (b32) |", "|---|---|---|---|---|---|"]
    ref = g["bench"]["pytorch_fp32_strict"]
    for n in ["pytorch_fp32_strict"] + names:
        v = g["bench"][n]
        G.append(f"| {n} | {v['1']['ms_per_batch']:.2f} | {ref['1']['ms_per_batch'] / v['1']['ms_per_batch']:.1f}× | {v['8']['windows_per_s']:.0f} | "
                 f"{v['32']['windows_per_s']:.0f} | {v['32']['windows_per_s'] / ref['32']['windows_per_s']:.1f}× |")

# ---- GPU INT8 (ModelOpt Q/DQ -> TensorRT) ----
cs = f"{ROOT}/results/calib_sweep.json"
if os.path.exists(cs):
    c = json.load(open(cs)); keys = list(c)
    G += ["", "## GPU INT8: activation-calibration sweep (ModelOpt fake-quant, member 0; matches the TensorRT engine)", "",
          "Cell = ΔDice vs FP32 / mask IoU vs FP32.  Selection criterion: agreement with FP32 (mask IoU), not Dice on the evaluation windows.", "",
          "| calibration | " + " | ".join(f"blur {k.split('/')[0]}" for k in keys) + " |", "|---" * (len(keys) + 1) + "|"]
    for meth in c[keys[0]]["methods"]:
        G.append(f"| {meth} | " + " | ".join(f"{c[k]['methods'][meth]['d_dice']:+.4f} / {c[k]['methods'][meth]['mask_iou_vs_fp32']:.3f}" for k in keys) + " |")
for f in sorted(glob.glob(f"{ROOT}/results/gpu_int8_*.json")):
    g = json.load(open(f))
    if len(g["members"]) < 15: continue
    sch = list(g["schemes"]); M = g["members"]
    G += ["", f"## GPU INT8: TensorRT {g['tensorrt']} on {g['gpu'].replace('_', ' ')} (ModelOpt PTQ, explicit Q/DQ ONNX, all convs INT8)", "",
          "| scheme | mean ΔDice vs FP32 | min / max ΔDice | mean mask IoU vs FP32 | worst mask IoU | fake-quant vs TRT max |ΔDice| | engine MB |",
          "|---|---|---|---|---|---|---|"]
    for s in sch:
        dd = [r[s]["trt"]["seg"]["dice"] - r["pytorch_fp32"]["seg"]["dice"] for r in M.values()]
        io = [r[s]["trt"]["mask_iou_vs_fp32"] for r in M.values()]
        fq = max(abs(r[s]["trt"]["seg"]["dice"] - r[s]["fakequant_pytorch"]["seg"]["dice"]) for r in M.values())
        G.append(f"| {s} | {np.mean(dd):+.4f} | {min(dd):+.4f} / {max(dd):+.4f} | {np.mean(io):.3f} | {min(io):.3f} | {fq:.1e} | "
                 f"{np.mean([r[s]['engine_MB'] for r in M.values()]):.2f} |")
    G += ["", "Per blur range (mean over 3 members), ΔDice / mask IoU vs FP32:", "",
          "| blur | FP32 Dice | " + " | ".join(sch) + " |", "|---" * (len(sch) + 2) + "|"]
    for b in sorted({k.split("/")[0] for k in M}):
        R = [r for k, r in M.items() if k.startswith(b)]; f32 = np.mean([r["pytorch_fp32"]["seg"]["dice"] for r in R])
        G.append(f"| {b} | {f32:.4f} | " + " | ".join(
            f"{np.mean([r[s]['trt']['seg']['dice'] for r in R]) - f32:+.4f} / {np.mean([r[s]['trt']['mask_iou_vs_fp32'] for r in R]):.3f}" for s in sch) + " |")
    ref = g["bench"]["pytorch_fp32_strict"]; f16 = g["bench"].get("trt_fp16")
    G += ["", "Speed (same GPU, CUDA events, input on GPU):", "",
          "| backend | batch 1 ms | batch 8 windows/s | batch 32 windows/s | vs FP32 (b32) | vs TRT FP16 (b32) |", "|---|---|---|---|---|---|"]
    for n, v in g["bench"].items():
        G.append(f"| {n} | {v['1']['ms_per_batch']:.2f} | {v['8']['windows_per_s']:.0f} | {v['32']['windows_per_s']:.0f} | "
                 f"{v['32']['windows_per_s'] / ref['32']['windows_per_s']:.1f}× | "
                 f"{(v['32']['windows_per_s'] / f16['32']['windows_per_s']) if f16 else float('nan'):.2f}× |")
if G:
    open(f"{ROOT}/results/summary.md", "a").write("\n".join(G) + "\n"); print("\n".join(G))
