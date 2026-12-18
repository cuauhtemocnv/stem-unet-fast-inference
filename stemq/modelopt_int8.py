"""ModelOpt INT8 post-training quantization for the U-Net (GPU / TensorRT path).

Weights: INT8 per output channel, max range.  Activations (every conv input): INT8 per tensor, clipping range from the
calibration windows by 'max' (ModelOpt default) or from a 2048-bin histogram ('percentile', 'entropy').
BatchNorm is folded into the convs first so TensorRT sees plain Conv+ReLU with Q/DQ on input and weight.
"""
import copy
import torch
import torch.nn as nn
from torch.nn.utils.fusion import fuse_conv_bn_eval
import modelopt.torch.quantization as mtq
from modelopt.torch.quantization.nn import TensorQuantizer
from modelopt.torch.quantization.model_calib import enable_stats_collection
from .unet import DoubleConv


def fold_bn(m):
    m = copy.deepcopy(m).eval()
    for mod in m.modules():
        if isinstance(mod, DoubleConv):
            n = mod.net
            mod.net = nn.Sequential(fuse_conv_bn_eval(n[0], n[1]), nn.ReLU(), fuse_conv_bn_eval(n[3], n[4]), nn.ReLU())
    return m


def _quantizers(q, suffix):
    return [m for n, m in q.named_modules() if isinstance(m, TensorQuantizer) and not m._disabled and n.endswith(suffix)]


def collect(mf, Xc, calibrator="histogram", bs=8):
    """Insert quantizers into a copy of the (BN-folded, CUDA) model and run the calibration windows through it.
    calibrator='max' -> ready-to-use model; 'histogram' -> call set_activation_range() next."""
    cfg = copy.deepcopy(mtq.INT8_DEFAULT_CFG)
    cfg["quant_cfg"]["*input_quantizer"] = dict(cfg["quant_cfg"]["*input_quantizer"], calibrator=calibrator)
    Xt = torch.from_numpy(Xc)

    def loop(model):
        with torch.no_grad():
            for i in range(0, len(Xt), bs):
                model(Xt[i:i + bs].cuda())
    if calibrator == "max":
        return mtq.quantize(copy.deepcopy(mf), cfg, forward_loop=loop)
    cfg["algorithm"] = None                                     # insert quantizers only; statistics collected below
    q = mtq.quantize(copy.deepcopy(mf), cfg)
    enable_stats_collection(q); loop(q)
    for qz in _quantizers(q, "weight_quantizer"):
        qz.load_calib_amax()                                    # weights: max per output channel
    return q


def set_activation_range(q, method, **kw):
    """method: 'percentile' (kw percentile=99.99) or 'entropy'; re-derivable from the same histograms."""
    for qz in _quantizers(q, "input_quantizer"):
        qz.load_calib_amax(method, **kw)
    for qz in _quantizers(q, "_quantizer"):
        qz.enable_quant(); qz.disable_calib()
    return q.cuda()                                             # histogram calibrators return amax on the CPU


def quantize_int8(m, Xc, method="percentile", **kw):
    """One call: BN fold + INT8 calibration.  method in {'max', 'percentile', 'entropy'}."""
    mf = fold_bn(m)
    if method == "max":
        return collect(mf, Xc, "max")
    return set_activation_range(collect(mf, Xc, "histogram"), method, **kw)


def export_onnx(q, x1, path):
    """Q/DQ ONNX (opset 17, dynamic batch).  Traced from a CPU copy: tracing the fake-quant ops on CUDA segfaults when
    modelopt's CUDA extension is not compiled; the calibrated ranges are identical."""
    with torch.no_grad():
        torch.onnx.export(copy.deepcopy(q).cpu(), x1.cpu(), path, opset_version=17, input_names=["focal_series"],
                          output_names=["logits"], dynamic_axes={"focal_series": {0: "batch"}, "logits": {0: "batch"}},
                          dynamo=False)
