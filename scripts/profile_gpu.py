"""GPU profiling (not just timing): where does the time go in PyTorch FP32 / AMP and in the TensorRT TF32 / FP16 / INT8
engines, and why does INT8 gain so little over FP16?

--mode full  (run on its own, no external profiler attached)
  1. TensorRT engine inspector: every fused layer with its type, precision/format, tactic (kernel), shapes, weights.
  2. TensorRT IProfiler: per-layer GPU time (ms) at each batch size.
  3. End-to-end engine latency, plain vs replayed from a captured CUDA Graph (removes per-kernel launch overhead).
  4. torch.profiler for PyTorch FP32 (TF32 off) and AMP FP16: CUDA kernels grouped by operator class.
--mode trace (run under Nsight Systems or Nsight Compute; see slurm/profile_gpu.sh)
  Only the timed loops, each inside an NVTX range named "<backend>_b<batch>", so the external tool can attribute kernels.

Engines are rebuilt from the repository ONNX files with detailed profiling verbosity and cached in models/trt/<GPU>/profile/.
usage: python scripts/profile_gpu.py [--mode full|trace] [--blur 00_01] [--member 0] [--batches 1,32] [--iters 50]
Output (full): results/profile_gpu_<GPU>.json
"""
import os, sys, json, argparse
from collections import defaultdict
import numpy as np
import torch
import tensorrt as trt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from stemq.unet import UNet
from stemq.trt_utils import build_engine, IN, OUT

ap = argparse.ArgumentParser()
ap.add_argument("--mode", default="full", choices=["full", "trace"]); ap.add_argument("--blur", default="00_01")
ap.add_argument("--member", type=int, default=0); ap.add_argument("--batches", default="1,32")
ap.add_argument("--iters", type=int, default=50); ap.add_argument("--backends", default="pytorch_fp32,pytorch_amp,trt_tf32,trt_fp16,trt_int8")
a = ap.parse_args()
BATCHES = [int(b) for b in a.batches.split(",")]; BACKENDS = a.backends.split(",")
GPU = torch.cuda.get_device_name(0).replace(" ", "_"); LOG = trt.Logger(trt.Logger.WARNING)
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = True
nvtx = torch.cuda.nvtx

ONNX = {"tf32": f"{ROOT}/models/onnx/blur_{a.blur}/member_{a.member:02d}.onnx",
        "fp16": f"{ROOT}/models/onnx/blur_{a.blur}/member_{a.member:02d}.onnx",
        "int8": f"{ROOT}/models/onnx_int8_qdq/int8_pct99.99/blur_{a.blur}/member_{a.member:02d}.onnx"}
FLAGS = {"tf32": (), "fp16": ("fp16",), "int8": ("fp16", "int8")}
EDIR = f"{ROOT}/models/trt/{GPU}/profile"; os.makedirs(EDIR, exist_ok=True)


def engine(prec):
    path = f"{EDIR}/blur_{a.blur}_member_{a.member:02d}_{prec}.engine"
    if os.path.exists(path):
        return trt.Runtime(LOG).deserialize_cuda_engine(open(path, "rb").read())
    return build_engine(ONNX[prec], path, flags=FLAGS[prec], detailed=True)[0]


class Engine:
    """Static input/output buffers so the same enqueue can be captured in a CUDA Graph."""
    def __init__(self, eng, b):
        self.ctx = eng.create_execution_context(); self.ctx.set_input_shape(IN, (b, 19, 201, 201))
        self.x = torch.rand(b, 19, 201, 201, device="cuda"); self.y = torch.empty_like(self.x)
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
    """Capture fn (one forward / one enqueue) in a CUDA Graph and return the replay function."""
    st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        for _ in range(3): fn()                     # warm-up on the capture stream (TensorRT allocates on first enqueue)
    torch.cuda.current_stream().wait_stream(st); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    return g.replay


ck = torch.load(f"{ROOT}/models/fp32/blur_{a.blur}/member_{a.member:02d}.pth", weights_only=False)
m = UNet(); m.load_state_dict(ck["state_dict"]); m = m.eval().cuda()


def torch_fn(b, amp):
    x = torch.rand(b, 19, 201, 201, device="cuda")

    def f():
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            return m(x)
    return f


def fns(b):
    out = {}
    for name in BACKENDS:
        if name.startswith("pytorch"):
            out[name] = torch_fn(b, amp=name == "pytorch_amp")
        else:
            out[name] = Engine(ENG[name.split("_")[1]], b)
    return out


ENG = {p: engine(p) for p in ("tf32", "fp16", "int8") if f"trt_{p}" in BACKENDS}
torch.cuda.set_stream(torch.cuda.Stream())                 # everything on a non-default stream (TensorRT syncs extra on the default one)
print("GPU", GPU, "| TensorRT", trt.__version__, "| torch", torch.__version__, "| engines ready", flush=True)

if a.mode == "trace":                                   # external profiler attached: only NVTX-ranged loops
    for b in BATCHES:
        for name, f in fns(b).items():
            for _ in range(3): f()
            torch.cuda.synchronize(); nvtx.range_push(f"{name}_b{b}")
            for _ in range(a.iters): f()
            torch.cuda.synchronize(); nvtx.range_pop()
    print("trace done", flush=True); sys.exit(0)

res = dict(gpu=GPU, tensorrt=trt.__version__, torch=torch.__version__, blur=a.blur, member=a.member, iters=a.iters,
           engines={}, layer_times={}, e2e={}, pytorch_kernels={})

# 1. engine inspector (layer structure, per batch size so the shapes are concrete)
for p, eng in ENG.items():
    ctx = eng.create_execution_context(); ctx.set_input_shape(IN, (1, 19, 201, 201))
    ins = eng.create_engine_inspector(); ins.execution_context = ctx
    res["engines"][p] = json.loads(ins.get_engine_information(trt.LayerInformationFormat.JSON))
    print(f"engine {p}: {len(res['engines'][p]['Layers'])} layers", flush=True)

for b in BATCHES:
    F = fns(b)
    # 2. per-layer times (the profiler synchronises after every layer, so the sum exceeds the end-to-end time)
    for p in ENG:
        e = Engine(ENG[p], b); lt = LayerTimes(); e.ctx.profiler = lt      # separate context: no profiler on the timed ones
        for _ in range(a.iters): e()
        torch.cuda.synchronize()
        res["layer_times"][f"{p}_b{b}"] = {k: float(np.median(v[3:] if len(v) > 5 else v)) for k, v in lt.t.items()}
    # 3. end-to-end, plain vs CUDA Graph
    for name, f in F.items():
        r = dict(ms=time_it(f, a.iters))
        try:
            r["ms_cuda_graph"] = time_it(graph_of(f), a.iters)
        except Exception as ex:                          # capture can fail (e.g. cudnn.benchmark autotuning)
            r["cuda_graph_error"] = repr(ex)[:300]
        res["e2e"][f"{name}_b{b}"] = r
        print(f"b{b} {name:14s} {r['ms']:7.3f} ms" + (f" | CUDA graph {r['ms_cuda_graph']:7.3f} ms" if "ms_cuda_graph" in r else ""), flush=True)
    # 4. PyTorch kernels
    from torch.profiler import profile, ProfilerActivity
    for name in [n for n in BACKENDS if n.startswith("pytorch")]:
        f = F[name]
        for _ in range(5): f()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as pr:
            for _ in range(10): f()
            torch.cuda.synchronize()
        rows = []
        for ev in pr.key_averages():
            dt = getattr(ev, "self_device_time_total", None) or getattr(ev, "self_cuda_time_total", 0)
            if ev.device_type == torch.autograd.DeviceType.CUDA and dt > 0:
                rows.append(dict(kernel=ev.key, ms_per_forward=dt / 1e3 / 10, calls_per_forward=ev.count / 10))
        rows.sort(key=lambda r: -r["ms_per_forward"]); res["pytorch_kernels"][f"{name}_b{b}"] = rows

json.dump(res, open(f"{ROOT}/results/profile_gpu_{GPU}.json", "w"), indent=1)
print("wrote", f"results/profile_gpu_{GPU}.json")
