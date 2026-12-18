"""Activation-calibration sweep for GPU INT8 (ModelOpt fake-quant; matches the TensorRT engine to ~2e-4 Dice).

Weights: INT8 per output channel, max (as in trt_int8_modelopt.py).  Activations (conv inputs, per tensor) calibrated on the
64 held-out calibration windows with: max, or a 2048-bin histogram reduced by entropy (KL), MSE, or percentile.
Each method is evaluated with conv_last quantized and with conv_last left in floating point.
Statistics are collected once per model; each method only re-derives the clipping range (amax) from the same statistics.

usage: python scripts/calib_sweep.py [--blurs 00_01,02_03,04_05] [--member 0]      (trt-infer env, one GPU)
Output: results/calib_sweep.json
"""
import os, sys, copy, json, argparse
import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.fusion import fuse_conv_bn_eval
from scipy.special import expit
import modelopt.torch.quantization as mtq
from modelopt.torch.quantization.nn import TensorQuantizer
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from stemq.unet import UNet, DoubleConv
from stemq.data import calib_and_test, load_samples
from stemq.trt_utils import run, seg, vs_ref

ap = argparse.ArgumentParser()
ap.add_argument("--blurs", default="00_01,02_03,04_05"); ap.add_argument("--member", type=int, default=0)
ap.add_argument("--n-calib", type=int, default=64)
a = ap.parse_args()
STREAM = torch.cuda.Stream()
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
METHODS = [("max", None, {}), ("entropy", "entropy", {}), ("mse", "mse", {}),
           ("pct99.9", "percentile", dict(percentile=99.9)), ("pct99.99", "percentile", dict(percentile=99.99)),
           ("pct99.999", "percentile", dict(percentile=99.999))]


def fold_bn(m):
    m = copy.deepcopy(m).eval()
    for mod in m.modules():
        if isinstance(mod, DoubleConv):
            n = mod.net
            mod.net = nn.Sequential(fuse_conv_bn_eval(n[0], n[1]), nn.ReLU(), fuse_conv_bn_eval(n[3], n[4]), nn.ReLU())
    return m


def quantize_with_stats(mf, Xc, calibrator):
    """Insert quantizers, collect calibration statistics; amax is set later per method."""
    cfg = copy.deepcopy(mtq.INT8_DEFAULT_CFG)
    cfg["quant_cfg"]["*input_quantizer"] = dict(cfg["quant_cfg"]["*input_quantizer"], calibrator=calibrator)
    Xt = torch.from_numpy(Xc)

    def loop(model):
        with torch.no_grad():
            for i in range(0, len(Xt), 8):
                model(Xt[i:i + 8].cuda())
    if calibrator == "max":
        return mtq.quantize(copy.deepcopy(mf), cfg, forward_loop=loop)
    cfg["algorithm"] = None                                     # insert quantizers only; collect histograms by hand
    q = mtq.quantize(copy.deepcopy(mf), cfg)
    from modelopt.torch.quantization.model_calib import enable_stats_collection
    enable_stats_collection(q); loop(q)
    for name, mod in q.named_modules():                         # weights: max per channel, right away
        if isinstance(mod, TensorQuantizer) and not mod._disabled and name.endswith("weight_quantizer"):
            mod.load_calib_amax()
    return q


def set_input_amax(q, method, kw):
    for name, mod in q.named_modules():
        if isinstance(mod, TensorQuantizer) and not mod._disabled and name.endswith("input_quantizer"):
            mod.load_calib_amax(method, **kw); mod.enable_quant(); mod.disable_calib()
    for name, mod in q.named_modules():
        if isinstance(mod, TensorQuantizer) and not mod._disabled and name.endswith("weight_quantizer"):
            mod.enable_quant(); mod.disable_calib()
    q.cuda()                                                    # histogram calibrators return amax on the CPU


def set_last(q, on):
    for qz in (q.conv_last.input_quantizer, q.conv_last.weight_quantizer):
        qz.enable() if on else qz.disable()


out = f"{ROOT}/results/calib_sweep.json"
res = json.load(open(out)) if os.path.exists(out) else {}
for b in a.blurs.split(","):
    k = a.member; ck = torch.load(f"{ROOT}/models/fp32/blur_{b}/member_{k:02d}.pth", weights_only=False)
    m = UNet(); m.load_state_dict(ck["state_dict"]); m = m.eval().cuda()
    ci, ti = calib_and_test(b, int(ck["seed"]), a.n_calib)
    Xc, _ = load_samples(b, ci, with_masks=False); X, Y = load_samples(b, ti)
    pr = expit(run(m, X, STREAM)); f32 = seg(pr, Y)["dice"]
    R = dict(fp32_dice=f32, n_eval=len(X), n_calib=len(Xc), methods={})
    mf = fold_bn(m)
    qmax = quantize_with_stats(mf, Xc, "max"); qh = quantize_with_stats(mf, Xc, "histogram")
    for name, meth, kw in METHODS:
        q = qmax if meth is None else qh
        if meth is not None:
            set_input_amax(q, meth, kw)
        for last_q in (True, False):
            set_last(q, last_q)
            p = expit(run(q, X, STREAM)); s = seg(p, Y); v = vs_ref(p, pr)
            tag = f"{name}{'' if last_q else '+lastFP'}"
            R["methods"][tag] = dict(dice=s["dice"], d_dice=s["dice"] - f32, **v)
            print(f"{b}/m{k} {tag:18s} dice {s['dice']:.4f} ({s['dice'] - f32:+.4f})  IoU-vs-fp32 {v['mask_iou_vs_fp32']:.4f}  "
                  f"prob MAE {v['prob_mae']:.1e}", flush=True)
        set_last(q, True)
    res[f"{b}/member_{k:02d}"] = R
    json.dump(res, open(out, "w"), indent=1)
print("done")
