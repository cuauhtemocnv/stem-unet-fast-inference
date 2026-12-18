"""GPU INT8: NVIDIA ModelOpt post-training quantization -> ONNX with explicit Q/DQ -> TensorRT INT8 (+FP16 fallback).

Per model: BatchNorm folded into the convs; every conv INT8 (weights per output channel, activations per tensor),
calibrated on the same 64 held-out windows as the CPU runs; exported to ONNX (opset 17) with QuantizeLinear /
DequantizeLinear nodes; TensorRT engine built with INT8 + FP16 flags.  Activation-range schemes:
  int8_max       : ModelOpt default, clipping range = largest value seen in calibration
  int8_pct99.99  : clipping range = 99.99th percentile of a 2048-bin histogram   <- scripts/calib_sweep.py
(Leaving conv_last in floating point changed Dice by <= 0.001 in the sweep, so all convs are INT8.)
Evaluated on the 207 held-out windows against PyTorch FP32 (TF32 off).  Benchmarked for blur 00_01, first member.

usage: python scripts/trt_int8_modelopt.py [--blurs ...] [--members 0,1,2]     (trt-infer env, one GPU)
Outputs: models/onnx_int8_qdq/<scheme>/blur_<b>/member_0k.onnx (portable), models/trt/<gpu>/... engines,
         results/gpu_int8_<gpu>.json
"""
import os, sys, json, argparse
import numpy as np
import torch
from scipy.special import expit
import tensorrt as trt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from stemq.unet import UNet
from stemq.data import BLURS, calib_and_test, load_samples
from stemq.trt_utils import build_engine, TRTModel, run, bench, seg, vs_ref
from stemq.modelopt_int8 import fold_bn, quantize_int8, export_onnx

ap = argparse.ArgumentParser()
ap.add_argument("--blurs", default=",".join(BLURS)); ap.add_argument("--members", default="0,1,2")
ap.add_argument("--bench-blur", default="00_01"); ap.add_argument("--n-calib", type=int, default=64)
a = ap.parse_args()
GPU = torch.cuda.get_device_name(0).replace(" ", "_"); STREAM = torch.cuda.Stream()
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
print("GPU", GPU, "| TensorRT", trt.__version__, flush=True)

SCHEMES = {"int8_max": dict(method="max"), "int8_pct99.99": dict(method="percentile", percentile=99.99)}
FIRST = int(a.members.split(",")[0])
res = dict(gpu=GPU, tensorrt=trt.__version__, torch=torch.__version__, schemes={s: str(v) for s, v in SCHEMES.items()},
           calibration="64 held-out windows per member", members={}, bench={})
for b in a.blurs.split(","):
    for k in [int(m) for m in a.members.split(",")]:
        key = f"{b}/member_{k:02d}"; ck = torch.load(f"{ROOT}/models/fp32/blur_{b}/member_{k:02d}.pth", weights_only=False)
        m = UNet(); m.load_state_dict(ck["state_dict"]); m = m.eval().cuda()
        ci, ti = calib_and_test(b, int(ck["seed"]), a.n_calib)
        Xc, _ = load_samples(b, ci, with_masks=False); X, Y = load_samples(b, ti)
        pr = expit(run(m, X, STREAM)); R = dict(n_eval=len(X), n_calib=len(Xc), pytorch_fp32=dict(seg=seg(pr, Y)))
        R["bn_fold_max_abs_dlogit"] = float(np.abs(run(fold_bn(m), X[:8], STREAM) - run(m, X[:8], STREAM)).max())
        for sch, kw in SCHEMES.items():
            q = quantize_int8(m, Xc, **kw)
            p_fq = expit(run(q, X, STREAM))                      # PyTorch fake-quant (simulated INT8)
            d = f"{ROOT}/models/onnx_int8_qdq/{sch}/blur_{b}"; os.makedirs(d, exist_ok=True); onnx_path = f"{d}/member_{k:02d}.onnx"
            export_onnx(q, torch.from_numpy(Xc[:1]), onnx_path)
            de = f"{ROOT}/models/trt/{GPU}/blur_{b}"; os.makedirs(de, exist_ok=True); ep = f"{de}/member_{k:02d}_{sch}.engine"
            eng, bt = build_engine(onnx_path, ep, flags=("fp16", "int8"))
            f = TRTModel(eng); p = expit(run(f, X, STREAM))
            R[sch] = dict(trt=dict(seg=seg(p, Y), **vs_ref(p, pr)), fakequant_pytorch=dict(seg=seg(p_fq, Y), **vs_ref(p_fq, pr)),
                          onnx_MB=os.path.getsize(onnx_path) / 1e6, build_s=bt, engine_MB=os.path.getsize(ep) / 1e6)
            if b == a.bench_blur and k == FIRST:
                res["bench"][f"trt_{sch}"] = {bs: bench(f, bs, STREAM) for bs in (1, 8, 32)}
        if b == a.bench_blur and k == FIRST:
            fp16_eng = f"{ROOT}/models/trt/{GPU}/blur_{b}/member_{k:02d}_fp16.engine"
            if os.path.exists(fp16_eng):                         # same-GPU FP16 engine from trt_build_bench.py, for reference
                e16 = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(open(fp16_eng, "rb").read())
                res["bench"]["trt_fp16"] = {bs: bench(TRTModel(e16), bs, STREAM) for bs in (1, 8, 32)}
            res["bench"]["pytorch_fp32_strict"] = {bs: bench(m, bs, STREAM) for bs in (1, 8, 32)}
            for n, v in res["bench"].items():
                print(f"   bench {n:20s} " + " ".join(f"b{bs}: {r['ms_per_batch']:6.2f} ms ({r['windows_per_s']:6.0f} win/s)" for bs, r in v.items()), flush=True)
        res["members"][key] = R
        print(f"{key}: FP32 dice {R['pytorch_fp32']['seg']['dice']:.4f} | " + " | ".join(
            f"{s}: TRT dice {R[s]['trt']['seg']['dice']:.4f} IoU-vs-fp32 {R[s]['trt']['mask_iou_vs_fp32']:.4f} (fake-quant {R[s]['fakequant_pytorch']['seg']['dice']:.4f})"
            for s in SCHEMES), flush=True)
        json.dump(res, open(f"{ROOT}/results/gpu_int8_{GPU}.json", "w"), indent=1)
print("done")
