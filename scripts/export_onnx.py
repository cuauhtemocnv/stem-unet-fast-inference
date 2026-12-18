"""Export the FP32 models to ONNX (opset 17, dynamic batch) and check parity against PyTorch with ONNX Runtime (CPU).

usage: python scripts/export_onnx.py [--blurs 00_01,01_02,02_03,03_04,04_05] [--members 0,1,2] [--n-check 8]
Input  name 'focal_series' [B, 19, 201, 201] (min-max normalised per frame); output 'logits' [B, 19, 201, 201].
Writes models/onnx/blur_<b>/member_0k.onnx and results/onnx_parity.json.  Run in the trt-infer env.
"""
import os, sys, json, argparse
import numpy as np
import torch
import onnx
import onnxruntime as ort
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from stemq.unet import UNet
from stemq.data import BLURS, calib_and_test, load_samples

ap = argparse.ArgumentParser()
ap.add_argument("--blurs", default=",".join(BLURS)); ap.add_argument("--members", default="0,1,2"); ap.add_argument("--n-check", type=int, default=8)
a = ap.parse_args()
res = {}
for b in a.blurs.split(","):
    for k in [int(m) for m in a.members.split(",")]:
        ck = torch.load(f"{ROOT}/models/fp32/blur_{b}/member_{k:02d}.pth", weights_only=False)
        m = UNet(); m.load_state_dict(ck["state_dict"]); m.eval()
        d = f"{ROOT}/models/onnx/blur_{b}"; os.makedirs(d, exist_ok=True); path = f"{d}/member_{k:02d}.onnx"
        torch.onnx.export(m, torch.zeros(1, 19, 201, 201), path, opset_version=17, input_names=["focal_series"], output_names=["logits"],
                          dynamic_axes={"focal_series": {0: "batch"}, "logits": {0: "batch"}}, do_constant_folding=True, dynamo=False)
        onnx.checker.check_model(onnx.load(path))
        _, ti = calib_and_test(b, int(ck["seed"]))                  # same held-out evaluation windows as the INT8 runs
        X, _ = load_samples(b, ti[:a.n_check], with_masks=False)
        with torch.inference_mode(): ref = m(torch.from_numpy(X)).numpy()
        so = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        out = so.run(["logits"], {"focal_series": X})[0]
        res[f"{b}/member_{k:02d}"] = dict(max_abs_logit_diff=float(np.abs(out - ref).max()), mean_abs_logit_diff=float(np.abs(out - ref).mean()),
                                          size_MB=os.path.getsize(path) / 1e6, n_windows=len(X))
        r = res[f"{b}/member_{k:02d}"]
        print(f"{b} member {k}: {path} | {r['size_MB']:.2f} MB | ORT vs PyTorch max |dlogit| {r['max_abs_logit_diff']:.2e}", flush=True)
json.dump(res, open(f"{ROOT}/results/onnx_parity.json", "w"), indent=1)
