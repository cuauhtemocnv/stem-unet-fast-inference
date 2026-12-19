"""TensorRT helpers: build an engine from ONNX, run it on torch CUDA tensors, benchmark, segmentation metrics."""
import time
import numpy as np
import torch
import tensorrt as trt

LOG = trt.Logger(trt.Logger.WARNING)
IN, OUT = "focal_series", "logits"


def build_engine(onnx_path, out_path, flags=("fp16",), bmin=1, bopt=8, bmax=32, workspace_gb=4, detailed=False):
    """flags: any of 'fp16', 'int8' (explicit Q/DQ in the ONNX file decides what runs in INT8).
    detailed: keep per-layer details (precision, tactic, shapes) in the engine for the engine inspector / profiling."""
    builder = trt.Builder(LOG); net = builder.create_network(0); parser = trt.OnnxParser(net, LOG)
    if not parser.parse(open(onnx_path, "rb").read()):
        raise RuntimeError([str(parser.get_error(i)) for i in range(parser.num_errors)])
    cfg = builder.create_builder_config(); cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb << 30)
    if detailed:
        cfg.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    for f in flags:
        cfg.set_flag({"fp16": trt.BuilderFlag.FP16, "int8": trt.BuilderFlag.INT8}[f])
    prof = builder.create_optimization_profile()
    prof.set_shape(IN, (bmin, 19, 201, 201), (bopt, 19, 201, 201), (bmax, 19, 201, 201)); cfg.add_optimization_profile(prof)
    t = time.time(); ser = builder.build_serialized_network(net, cfg); bt = time.time() - t
    if ser is None:
        raise RuntimeError("TensorRT build failed")
    open(out_path, "wb").write(ser)
    return trt.Runtime(LOG).deserialize_cuda_engine(ser), bt


class TRTModel:
    def __init__(self, engine):
        self.engine, self.ctx = engine, engine.create_execution_context()

    def __call__(self, x):                                       # contiguous float32 CUDA tensor [B,19,201,201]
        self.ctx.set_input_shape(IN, tuple(x.shape)); y = torch.empty_like(x)
        self.ctx.set_tensor_address(IN, x.data_ptr()); self.ctx.set_tensor_address(OUT, y.data_ptr())
        self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        return y


def run(f, X, stream, bs=8):
    with torch.inference_mode(), torch.cuda.stream(stream):
        return torch.cat([f(torch.from_numpy(X[i:i + bs]).cuda().contiguous()).float().cpu() for i in range(0, len(X), bs)]).numpy()


def bench(f, b, stream, n=20):
    x = torch.rand(b, 19, 201, 201, device="cuda")
    with torch.inference_mode(), torch.cuda.stream(stream):
        for _ in range(5): f(x)
        torch.cuda.synchronize(); s, e = torch.cuda.Event(True), torch.cuda.Event(True); s.record()
        for _ in range(n): f(x)
        e.record(); torch.cuda.synchronize()
    ms = s.elapsed_time(e) / n
    return dict(ms_per_batch=ms, windows_per_s=1000 * b / ms)


def seg(p, Y, thr=0.5):
    P = p >= thr; G = Y > 0; tp, fp, fn = int((P & G).sum()), int((P & ~G).sum()), int((~P & G).sum())
    return dict(dice=2 * tp / max(2 * tp + fp + fn, 1), precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1))


def vs_ref(p, pr, thr=0.5):
    d = np.abs(p - pr); M, Mr = p >= thr, pr >= thr
    return dict(prob_mae=float(d.mean()), prob_max=float(d.max()), mask_iou_vs_fp32=float((M & Mr).sum() / max((M | Mr).sum(), 1)))
