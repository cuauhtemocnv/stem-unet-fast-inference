"""Q/DQ graph surgery on the ModelOpt INT8 ONNX export, guided by the GPU profile (results/profile_gpu.md, sec. 3).

The profile showed that the INT8 engine spends 0.47 ms more than FP16 in quantize / reformat layers at batch 32.
Cause: each U-Net skip tensor (dconv_down1 / dconv_down2 output) has two consumers that see it differently,
    conv -> ReLU -> Q(s_pool)/DQ -> MaxPool          (quantized, scale of the shared maxpool quantizer)
                 \\-> Concat -> Q(s_cat)/DQ -> conv    (unquantized; quantized again after the concat)
so TensorRT keeps the conv output in FP16 and runs two separate quantize kernels over the full-resolution tensor.
The bilinear Resize has no Q/DQ at all, so it runs FP16 with layout conversions on both sides.

share_skip   : quantize each skip tensor once, with the scale of its concat quantizer (which was calibrated on the
               concatenated tensor, i.e. on the skip tensor and the upsampled half together), and feed the same
               DQ output to MaxPool and Concat.  MaxPool commutes with quantization, so the pool input range is covered.
int8_resize  : also put Q/DQ with the same scale in front of each Resize, so the conv before it can write INT8 and the
               Resize, Concat and following conv can stay INT8.  Bilinear interpolation output lies inside the input
               range, so one scale serves both sides.
"""
import numpy as np
import onnx
from onnx import helper, numpy_helper

# (skip ReLU, maxpool Q, maxpool DQ, concat, concat Q)   names from torch.onnx.export of stemq.unet.UNet
SKIPS = [("/dconv_down1/net/net.3/Relu", "/maxpool/input_quantizer", "/Concat_5", "/dconv_up1/net/net.0/input_quantizer"),
         ("/dconv_down2/net/net.3/Relu", "/maxpool/input_quantizer_1", "/Concat_2", "/dconv_up2/net/net.0/input_quantizer")]
RESIZES = [("/Resize", "/Concat_2", "/dconv_up2/net/net.0/input_quantizer"),
           ("/Resize_1", "/Concat_5", "/dconv_up1/net/net.0/input_quantizer")]


class _G:
    def __init__(self, m):
        self.m, self.g = m, m.graph
        self.node = {n.name: n for n in self.g.node}
        self.const = {n.output[0]: numpy_helper.to_array(n.attribute[0].t) for n in self.g.node if n.op_type == "Constant"}
        self.const.update({i.name: numpy_helper.to_array(i) for i in self.g.initializer})

    def consumers(self, t):
        return [n for n in self.g.node if t in n.input]

    def redirect(self, t, new, keep=()):
        for n in self.consumers(t):
            if n.name in keep: continue
            for i, x in enumerate(n.input):
                if x == t: n.input[i] = new

    def scale_of(self, qname):
        return float(self.const[self.node[qname + "/QuantizeLinear"].input[1]])

    def add_scalar(self, name, value, dtype):
        self.g.initializer.append(numpy_helper.from_array(np.array(value, dtype=dtype), name)); return name


def rewrite(src, dst, share_skip=True, int8_resize=False):
    """Returns {tensor: (old scale, new scale)} for the report."""
    G = _G(onnx.load(src)); log = {}
    zp = G.add_scalar("qdq_fix/zero_point", 0, np.int8)
    if share_skip:
        for relu, mpq, cat, catq in SKIPS:
            s = G.scale_of(catq); q, dq = G.node[mpq + "/QuantizeLinear"], G.node[mpq + "/DequantizeLinear"]
            assert q.input[0] == G.node[relu].output[0], (relu, q.input[0])
            log[relu] = dict(pool_scale_before=G.scale_of(mpq), concat_scale=s)
            sn = G.add_scalar(f"qdq_fix/scale{relu.replace('/', '_')}", s, np.float32)
            q.input[1] = dq.input[1] = sn
            G.redirect(G.node[relu].output[0], dq.output[0], keep={q.name})      # Concat (and Shape) read the INT8 copy
    if int8_resize:
        for rs, cat, catq in RESIZES:
            r = G.node[rs]; x = r.input[0]; s = G.scale_of(catq)
            sn = G.add_scalar(f"qdq_fix/scale{rs.replace('/', '_')}", s, np.float32)
            qo, dqo = f"{rs}/qdq_fix/q", f"{rs}/qdq_fix/dq"
            qn = helper.make_node("QuantizeLinear", [x, sn, zp], [qo], name=f"{rs}/qdq_fix/QuantizeLinear")
            dqn = helper.make_node("DequantizeLinear", [qo, sn, zp], [dqo], name=f"{rs}/qdq_fix/DequantizeLinear")
            G.redirect(x, dqo)
            pos = [i for i, n in enumerate(G.g.node) if x in n.output][0] + 1         # keep topological order
            G.g.node.insert(pos, dqn); G.g.node.insert(pos, qn)
            log[rs] = dict(resize_input_scale=s)
    onnx.checker.check_model(G.m)
    onnx.save(G.m, dst)
    return log


if __name__ == "__main__":       # python -m stemq.qdq_surgery : rewrite all committed int8_pct99.99 models
    import glob, os
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for src in sorted(glob.glob(f"{root}/models/onnx_int8_qdq/int8_pct99.99/blur_*/member_*.onnx")):
        for sub, kw in (("int8_pct99.99_share_skip", dict(int8_resize=False)), ("int8_pct99.99_int8_resize", dict(int8_resize=True))):
            dst = src.replace("/int8_pct99.99/", f"/{sub}/"); os.makedirs(os.path.dirname(dst), exist_ok=True)
            rewrite(src, dst, share_skip=True, **kw)
        print(os.path.relpath(src, root), "->", "share_skip, int8_resize")
