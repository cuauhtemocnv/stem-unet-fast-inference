"""Post-training static INT8 quantization (PyTorch FX graph mode, x86/fbgemm CPU backend).

- Conv + BatchNorm + ReLU are fused before quantization.
- Weights: per-channel symmetric INT8.  Activations: per-tensor affine UINT8, ranges from a histogram observer
  run over real calibration windows.
- `float_layers` keeps the named conv layers in FP32 (mixed precision); quant/dequant stubs are inserted around them.
"""
import copy
import torch
from torch.ao.quantization import get_default_qconfig_mapping
from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx

SCHEMES = {
    "int8_all": [],                                   # every conv in INT8
    "int8_mixed": ["dconv_down1.net.0", "conv_last"],  # first conv (raw 19-channel input) and output conv in FP32
}


def quantize(model_fp32, calib_x: torch.Tensor, float_layers=(), backend: str = "x86", batch: int = 4):
    torch.backends.quantized.engine = backend
    qmap = get_default_qconfig_mapping(backend)
    for name in float_layers:
        qmap = qmap.set_module_name(name, None)
    m = copy.deepcopy(model_fp32).eval()
    prepared = prepare_fx(m, qmap, example_inputs=(calib_x[:1],))
    with torch.inference_mode():
        for i in range(0, len(calib_x), batch):
            prepared(calib_x[i:i + batch])
    return convert_fx(prepared).eval()


def to_torchscript(model, example: torch.Tensor):
    with torch.inference_mode():
        ts = torch.jit.trace(model, example, check_trace=False)
    return torch.jit.freeze(ts.eval())
