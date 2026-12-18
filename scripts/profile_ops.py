"""Where the time goes: analytic FLOPs per layer and measured CPU time per operator, FP32 vs INT8 (both schemes).

usage: python scripts/profile_ops.py --blur 00_01 [--threads 16]   (run after quantize_blur.py for that blur)
Output: results/profile_blur<b>.json and a printed table.
"""
import os, sys, json, argparse
import torch
from torch.profiler import profile, ProfilerActivity
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from stemq.unet import UNet
from stemq.quant import to_torchscript

ap = argparse.ArgumentParser(); ap.add_argument("--blur", default="00_01"); ap.add_argument("--threads", type=int, default=os.cpu_count())
a = ap.parse_args(); torch.set_num_threads(a.threads); torch.backends.quantized.engine = "x86"

# analytic FLOPs (2 x MACs) per conv layer for a 19 x 201 x 201 input
m = UNet(); x = torch.zeros(1, 19, 201, 201); flops = {}
def hook(name):
    def f(mod, inp, out):
        flops[name] = 2 * out.numel() * mod.in_channels * mod.kernel_size[0] * mod.kernel_size[1] // mod.groups
    return f
for n, mod in m.named_modules():
    if isinstance(mod, torch.nn.Conv2d): mod.register_forward_hook(hook(n))
with torch.inference_mode(): m(x)
tot = sum(flops.values())
print(f"total {tot / 1e9:.1f} GFLOP per 19 x 201 x 201 window")
for n, f in flops.items(): print(f"  {n:22s} {f / 1e9:6.2f} GFLOP  {100 * f / tot:5.1f} %")

ck = torch.load(f"{ROOT}/models/fp32/blur_{a.blur}/member_00.pth", weights_only=False)
fp32 = UNet(); fp32.load_state_dict(ck["state_dict"]); fp32.eval()
models = {"fp32": to_torchscript(fp32, x)}
for s in ("int8_all", "int8_mixed"): models[s] = torch.jit.load(f"{ROOT}/models/{s}/blur_{a.blur}/member_00.pt")
xin = torch.rand(1, 19, 201, 201)
out = dict(flops=flops, total_gflop=tot / 1e9, ops={})
for name, mod in models.items():
    with torch.inference_mode():
        for _ in range(3): mod(xin)
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            for _ in range(5): mod(xin)
    ev = sorted(prof.key_averages(), key=lambda e: -e.self_cpu_time_total)
    total = sum(e.self_cpu_time_total for e in ev)
    out["ops"][name] = {e.key: dict(ms=e.self_cpu_time_total / 5e3, calls=e.count // 5) for e in ev[:15]}
    print(f"\n{name}: {total / 5e3:.0f} ms per window ({a.threads} threads), top operators by self time:")
    for e in ev[:10]:
        print(f"  {e.key:40s} {e.self_cpu_time_total / 5e3:8.1f} ms  {100 * e.self_cpu_time_total / total:5.1f} %  x{e.count // 5}")
json.dump(out, open(f"{ROOT}/results/profile_blur{a.blur}.json", "w"), indent=1)
