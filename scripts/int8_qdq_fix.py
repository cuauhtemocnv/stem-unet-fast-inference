"""Profile-guided INT8 fix: does quantizing each skip tensor once (and the Resize inputs) remove the extra
quantize/reformat layers, and what does it cost in accuracy?

Variants of the int8_pct99.99 Q/DQ ONNX (see stemq/qdq_surgery.py):
  A  as exported by ModelOpt (the engine profiled in results/profile_gpu.md)
  B  share_skip          one quantizer per skip tensor, shared by MaxPool and Concat (concat scale)
  C  share_skip + int8_resize   also Q/DQ in front of both bilinear Resize layers
Per model: TensorRT INT8+FP16 engine, Dice on the 207 held-out windows, mask IoU / probability error vs PyTorch FP32.
Bench model (blur 00_01, member 0): layer count and per-layer time by class (IProfiler, batch 32) and end-to-end
latency at batch 1 / 8 / 32, plain and CUDA Graph, together with the FP16 engine, interleaved over 3 rounds.

usage: python scripts/int8_qdq_fix.py [--blurs ...] [--members 0,1,2]     (trt-infer env, one GPU)
Output: models/onnx_int8_qdq/int8_pct99.99_{share_skip,int8_resize}/..., results/int8_qdq_fix_<GPU>.json
"""
import os, sys, json, argparse
from collections import defaultdict
import numpy as np
import torch
from scipy.special import expit
import tensorrt as trt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from stemq.unet import UNet
from stemq.data import BLURS, calib_and_test, load_samples
from stemq.trt_utils import build_engine, TRTModel, run, seg, vs_ref, IN, OUT
from stemq.qdq_surgery import rewrite

ap = argparse.ArgumentParser()
ap.add_argument("--blurs", default=",".join(BLURS)); ap.add_argument("--members", default="0,1,2")
ap.add_argument("--bench-blur", default="00_01"); ap.add_argument("--iters", type=int, default=50)
a = ap.parse_args()
GPU = torch.cuda.get_device_name(0).replace(" ", "_"); LOG = trt.Logger(trt.Logger.WARNING)
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
STREAM = torch.cuda.Stream()
VARIANTS = {"A": None, "B": dict(share_skip=True, int8_resize=False), "C": dict(share_skip=True, int8_resize=True)}
SUB = {"B": "int8_pct99.99_share_skip", "C": "int8_pct99.99_int8_resize"}
FIRST = int(a.members.split(",")[0])
print("GPU", GPU, "| TensorRT", trt.__version__, flush=True)


def onnx_of(v, b, k):
    src = f"{ROOT}/models/onnx_int8_qdq/int8_pct99.99/blur_{b}/member_{k:02d}.onnx"
    if v == "A": return src, {}
    d = f"{ROOT}/models/onnx_int8_qdq/{SUB[v]}/blur_{b}"; os.makedirs(d, exist_ok=True); dst = f"{d}/member_{k:02d}.onnx"
    return dst, rewrite(src, dst, **VARIANTS[v])


def engine_of(v, b, k, path):
    d = f"{ROOT}/models/trt/{GPU}/qdq_fix"; os.makedirs(d, exist_ok=True)
    return build_engine(path, f"{d}/blur_{b}_member_{k:02d}_{v}.engine", flags=("fp16", "int8"), detailed=True)[0]


class Static:
    def __init__(self, eng, bs):
        self.ctx = eng.create_execution_context(); self.ctx.set_input_shape(IN, (bs, 19, 201, 201))
        self.x = torch.rand(bs, 19, 201, 201, device="cuda"); self.y = torch.empty_like(self.x)
        self.ctx.set_tensor_address(IN, self.x.data_ptr()); self.ctx.set_tensor_address(OUT, self.y.data_ptr())

    def __call__(self):
        self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)


class LayerTimes(trt.IProfiler):
    def __init__(self):
        trt.IProfiler.__init__(self); self.t = defaultdict(list)

    def report_layer_time(self, name, ms):
        self.t[name].append(ms)


def time_it(fn, n):
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    for _ in range(5): fn()
    torch.cuda.synchronize(); s.record()
    for _ in range(n): fn()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / n


def graph_of(fn):
    st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        for _ in range(3): fn()
    torch.cuda.current_stream().wait_stream(st); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g.replay


def category(t):
    return {"CaskConvolution": "conv", "CaskPooling": "maxpool", "Resize": "upsample", "Reformat": "quantize/reformat"}.get(t, t)


def layers(eng):
    ctx = eng.create_execution_context(); ctx.set_input_shape(IN, (32, 19, 201, 201))
    ins = eng.create_engine_inspector(); ins.execution_context = ctx
    L = json.loads(ins.get_engine_information(trt.LayerInformationFormat.JSON))["Layers"]
    return [dict(name=l["Name"], type=l["LayerType"], category=category(l["LayerType"]),
                 inputs=[t["Format/Datatype"] for t in l.get("Inputs", [])], outputs=[t["Format/Datatype"] for t in l.get("Outputs", [])],
                 tactic=l.get("TacticName", "")) for l in L]


res = dict(gpu=GPU, tensorrt=trt.__version__, variants={k: str(v) for k, v in VARIANTS.items()}, members={}, bench={})
torch.cuda.set_stream(STREAM)
for b in a.blurs.split(","):
    for k in [int(m) for m in a.members.split(",")]:
        key = f"{b}/member_{k:02d}"; ck = torch.load(f"{ROOT}/models/fp32/blur_{b}/member_{k:02d}.pth", weights_only=False)
        m = UNet(); m.load_state_dict(ck["state_dict"]); m = m.eval().cuda()
        _, ti = calib_and_test(b, int(ck["seed"]), 64); X, Y = load_samples(b, ti)
        pr = expit(run(m, X, STREAM)); R = dict(n_eval=len(X), pytorch_fp32=dict(seg=seg(pr, Y)))
        E = {}
        for v in VARIANTS:
            try:
                path, log = onnx_of(v, b, k); E[v] = engine_of(v, b, k, path)
                p = expit(run(TRTModel(E[v]), X, STREAM))
                R[v] = dict(seg=seg(p, Y), **vs_ref(p, pr), scales=log)
            except Exception as ex:
                R[v] = dict(error=repr(ex)[:500]); print(key, v, "FAILED", repr(ex)[:300], flush=True)
        print(f"{key}: FP32 {R['pytorch_fp32']['seg']['dice']:.4f} | " + " | ".join(
            f"{v} dice {R[v]['seg']['dice']:.4f} IoU {R[v]['mask_iou_vs_fp32']:.4f}" for v in VARIANTS if "seg" in R[v]), flush=True)
        res["members"][key] = R
        if b == a.bench_blur and k == FIRST:
            fp16 = f"{ROOT}/models/trt/{GPU}/profile/blur_{b}_member_{k:02d}_fp16.engine"
            if os.path.exists(fp16):
                E["fp16"] = trt.Runtime(LOG).deserialize_cuda_engine(open(fp16, "rb").read())
            for v, eng in E.items():
                L = layers(eng); st = Static(eng, 32); lt = LayerTimes(); st.ctx.profiler = lt
                for _ in range(a.iters): st()
                torch.cuda.synchronize()
                med = {n: float(np.median(t[3:])) for n, t in lt.t.items()}
                by = defaultdict(float)
                for l in L: by[l["category"]] += med.get(l["name"], 0.0)
                res["bench"][v] = dict(n_layers=len(L), layers=L, layer_ms_b32=med, by_class_ms_b32=dict(by), e2e={})
                print(f"  {v}: {len(L)} layers | b32 by class " + ", ".join(f"{c} {t:.3f}" for c, t in by.items()), flush=True)
            for rnd in range(3):                          # interleave variants so clock drift hits all of them
                for bs in (1, 8, 32):
                    for v, eng in E.items():
                        f = Static(eng, bs); r = res["bench"][v]["e2e"].setdefault(f"b{bs}", dict(ms=[], ms_cuda_graph=[]))
                        r["ms"].append(time_it(f, a.iters)); r["ms_cuda_graph"].append(time_it(graph_of(f), a.iters))
            for v in E:
                for bs, r in res["bench"][v]["e2e"].items():
                    r["ms_median"], r["ms_cuda_graph_median"] = float(np.median(r["ms"])), float(np.median(r["ms_cuda_graph"]))
                print(f"  {v}: " + " ".join(f"{bs} {r['ms_median']:.3f}/{r['ms_cuda_graph_median']:.3f} ms" for bs, r in res["bench"][v]["e2e"].items()), flush=True)
        json.dump(res, open(f"{ROOT}/results/int8_qdq_fix_{GPU}.json", "w"), indent=1)
print("done")
