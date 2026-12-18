"""GPU: build TensorRT engines (FP32/TF32 and FP16) from the ONNX models, evaluate accuracy on the held-out windows, and
benchmark against PyTorch and ONNX Runtime (CUDA EP).

usage: python scripts/trt_build_bench.py [--blurs ...] [--members 0,1,2]     (trt-infer env, one GPU)
Engines: models/trt/<gpu>/blur_<b>/member_0k_<prec>.engine (tied to this GPU + TensorRT version; not portable).
Results: results/gpu_<gpu>.json
Accuracy reference = PyTorch FP32 on GPU with TF32 disabled.  Same held-out evaluation windows as the CPU INT8 runs.
"""
import os, sys, json, time, argparse
import numpy as np
import torch
import tensorrt as trt
import onnxruntime as ort
from scipy.special import expit
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from stemq.unet import UNet
from stemq.data import BLURS, calib_and_test, load_samples

ap = argparse.ArgumentParser()
ap.add_argument("--blurs", default=",".join(BLURS)); ap.add_argument("--members", default="0,1,2")
ap.add_argument("--batches", default="1,8,32"); ap.add_argument("--thr", type=float, default=0.5); ap.add_argument("--bench-blur", default="00_01")
a = ap.parse_args()
dev = torch.device("cuda"); GPU = torch.cuda.get_device_name(0).replace(" ", "_")
LOG = trt.Logger(trt.Logger.WARNING); BMAX = max(int(b) for b in a.batches.split(","))
print("GPU", GPU, "| TensorRT", trt.__version__, "| ORT", ort.__version__, "| torch", torch.__version__, flush=True)


def build(onnx_path, prec, out):
    builder = trt.Builder(LOG); net = builder.create_network(0); parser = trt.OnnxParser(net, LOG)
    assert parser.parse(open(onnx_path, "rb").read()), [parser.get_error(i) for i in range(parser.num_errors)]
    cfg = builder.create_builder_config(); cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    if prec == "fp16": cfg.set_flag(trt.BuilderFlag.FP16)
    prof = builder.create_optimization_profile()
    prof.set_shape("focal_series", (1, 19, 201, 201), (8, 19, 201, 201), (BMAX, 19, 201, 201)); cfg.add_optimization_profile(prof)
    t = time.time(); ser = builder.build_serialized_network(net, cfg); bt = time.time() - t
    open(out, "wb").write(ser)
    eng = trt.Runtime(LOG).deserialize_cuda_engine(ser)
    return eng, bt


class TRTModel:
    def __init__(self, eng):
        self.eng, self.ctx = eng, eng.create_execution_context()

    def __call__(self, x):                                       # x: contiguous float32 CUDA tensor
        self.ctx.set_input_shape("focal_series", tuple(x.shape)); y = torch.empty_like(x)
        self.ctx.set_tensor_address("focal_series", x.data_ptr()); self.ctx.set_tensor_address("logits", y.data_ptr())
        self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        return y


class ORTModel:
    def __init__(self, path):
        so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
        self.s = ort.InferenceSession(path, so, providers=[("CUDAExecutionProvider", {"device_id": 0, "cudnn_conv_algo_search": "EXHAUSTIVE"})])
        assert self.s.get_providers()[0] == "CUDAExecutionProvider", self.s.get_providers()

    def __call__(self, x):
        y = torch.empty_like(x); io = self.s.io_binding()
        io.bind_input("focal_series", "cuda", 0, np.float32, tuple(x.shape), x.data_ptr())
        io.bind_output("logits", "cuda", 0, np.float32, tuple(y.shape), y.data_ptr())
        torch.cuda.current_stream().synchronize(); self.s.run_with_iobinding(io)
        return y


def amp(m):
    def f(x):
        with torch.autocast("cuda", dtype=torch.float16):
            return m(x)
    return f


STREAM = None                                                   # dedicated (non-default) CUDA stream for all inference


def run(f, X, bs=8):
    with torch.inference_mode(), torch.cuda.stream(STREAM):
        return torch.cat([f(torch.from_numpy(X[i:i + bs]).to(dev).contiguous()).float().cpu() for i in range(0, len(X), bs)]).numpy()


def bench(f, b, n=20):
    x = torch.rand(b, 19, 201, 201, device=dev)
    with torch.inference_mode(), torch.cuda.stream(STREAM):
        for _ in range(5): f(x)
        torch.cuda.synchronize(); s, e = torch.cuda.Event(True), torch.cuda.Event(True); s.record()
        for _ in range(n): f(x)
        e.record(); torch.cuda.synchronize()
    ms = s.elapsed_time(e) / n
    return dict(ms_per_batch=ms, windows_per_s=1000 * b / ms)


def seg(p, Y):
    P = p >= a.thr; G = Y > 0; tp, fp, fn = int((P & G).sum()), int((P & ~G).sum()), int((~P & G).sum())
    return dict(dice=2 * tp / max(2 * tp + fp + fn, 1), precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1))


def vs_ref(p, pr):
    d = np.abs(p - pr); M, Mr = p >= a.thr, pr >= a.thr
    return dict(prob_mae=float(d.mean()), prob_max=float(d.max()), mask_iou_vs_fp32=float((M & Mr).sum() / max((M | Mr).sum(), 1)))


torch.backends.cudnn.benchmark = True
STREAM = torch.cuda.Stream()
res = dict(gpu=GPU, tensorrt=trt.__version__, onnxruntime=ort.__version__, torch=torch.__version__, members={}, bench={})
for b in a.blurs.split(","):
    for k in [int(m) for m in a.members.split(",")]:
        key = f"{b}/member_{k:02d}"; ck = torch.load(f"{ROOT}/models/fp32/blur_{b}/member_{k:02d}.pth", weights_only=False)
        m = UNet(); m.load_state_dict(ck["state_dict"]); m = m.eval().to(dev)
        _, ti = calib_and_test(b, int(ck["seed"])); X, Y = load_samples(b, ti)
        onnx_path = f"{ROOT}/models/onnx/blur_{b}/member_{k:02d}.onnx"
        models = {}
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        pr = expit(run(m, X)); R = {"n_eval": len(X), "pytorch_fp32": dict(seg=seg(pr, Y))}
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        models["pytorch_tf32"] = m
        models["pytorch_amp_fp16"] = amp(m)
        models["ort_cuda_fp32"] = ORTModel(onnx_path)
        for prec in ("tf32", "fp16"):
            d = f"{ROOT}/models/trt/{GPU}/blur_{b}"; os.makedirs(d, exist_ok=True)
            eng, bt = build(onnx_path, prec, f"{d}/member_{k:02d}_{prec}.engine")
            models[f"trt_{prec}"] = TRTModel(eng); R[f"trt_{prec}_build_s"] = bt
        for name, f in models.items():
            p = expit(run(f, X)); R[name] = dict(seg=seg(p, Y), **vs_ref(p, pr))
            if b == a.bench_blur and k == 0:
                res["bench"][name] = {bs: bench(f, int(bs)) for bs in a.batches.split(",")}
        if b == a.bench_blur and k == 0:
            torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
            res["bench"]["pytorch_fp32_strict"] = {bs: bench(m, int(bs)) for bs in a.batches.split(",")}
        res["members"][key] = R
        print(f"{key}: n {len(X)} | FP32 dice {R['pytorch_fp32']['seg']['dice']:.4f} | " + " | ".join(
            f"{n} dice {R[n]['seg']['dice']:.4f} IoU-vs-fp32 {R[n]['mask_iou_vs_fp32']:.4f}" for n in models), flush=True)
        if res["bench"] and b == a.bench_blur and k == 0:
            for n, v in res["bench"].items():
                print(f"   bench {n:20s} " + " ".join(f"b{bs}: {r['ms_per_batch']:7.2f} ms ({r['windows_per_s']:6.0f} win/s)" for bs, r in v.items()), flush=True)
        json.dump(res, open(f"{ROOT}/results/gpu_{GPU}.json", "w"), indent=1)
print("done")
