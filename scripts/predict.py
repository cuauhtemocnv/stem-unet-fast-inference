"""Minimal inference with a saved model (no training code needed for the INT8 TorchScript files).

usage: python scripts/predict.py models/int8_mixed/blur_00_01/member_00.pt focal_series.npy [--thr 0.5]
focal_series.npy: [19, 201, 201] (or [B, 19, 201, 201]) detector counts, 19 consecutive defocus images.
Writes <input>_prob.npy with per-slice defect probabilities.
"""
import sys, argparse
import numpy as np
import torch

ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("series"); ap.add_argument("--thr", type=float, default=0.5)
a = ap.parse_args()
x = np.load(a.series).astype(np.float32)
x = x[None] if x.ndim == 3 else x
mn = x.min(axis=(-2, -1), keepdims=True); mx = x.max(axis=(-2, -1), keepdims=True)
x = (x - mn) / np.where(mx > mn, mx - mn, 1.0)                      # per-image min-max, as in training
if a.model.endswith(".pt"):
    torch.backends.quantized.engine = "x86"
    model = torch.jit.load(a.model)                                  # INT8 TorchScript
else:
    sys.path.insert(0, __file__.rsplit("/scripts/", 1)[0])
    from stemq.unet import load_fp32
    model = load_fp32(a.model)                                       # FP32 .pth
with torch.inference_mode():
    p = torch.sigmoid(model(torch.from_numpy(x))).numpy()
out = a.series.replace(".npy", "_prob.npy"); np.save(out, p)
print(f"wrote {out}: {p.shape}; pixels above {a.thr} per slice:", (p >= a.thr).sum((0, 2, 3)).tolist())
