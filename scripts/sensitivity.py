"""Per-layer INT8 sensitivity: quantize ONE conv layer at a time (all others FP32) and measure the damage.

usage: python scripts/sensitivity.py --blur 00_01 [--member 0] [--n-calib 32] [--n-test 32]
Output: results/sensitivity_blur<b>_member<k>.json  (Dice change vs FP32 and probability error per layer)
"""
import os, sys, json, argparse
import numpy as np
import torch
from scipy.special import expit
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from stemq.unet import load_fp32, CONV_LAYERS
from stemq.data import ckpt_path, member_seed, calib_and_test, load_samples
from stemq.quant import quantize, SCHEMES

ap = argparse.ArgumentParser()
ap.add_argument("--blur", default="00_01"); ap.add_argument("--member", type=int, default=0); ap.add_argument("--version", default="v2")
ap.add_argument("--n-calib", type=int, default=32); ap.add_argument("--n-test", type=int, default=32); ap.add_argument("--thr", type=float, default=0.5)
ap.add_argument("--threads", type=int, default=os.cpu_count())
a = ap.parse_args()
torch.set_num_threads(a.threads)
ck = ckpt_path(a.blur, a.member, a.version); fp32 = load_fp32(ck)
ci, ti = calib_and_test(a.blur, member_seed(ck), a.n_calib, a.n_test)
Xc, _ = load_samples(a.blur, ci, with_masks=False); Xt, Yt = load_samples(a.blur, ti); G = Yt > 0


@torch.inference_mode()
def probs(m):
    return expit(torch.cat([m(torch.from_numpy(Xt[i:i + 4])) for i in range(0, len(Xt), 4)]).numpy())


def dice(p):
    P = p >= a.thr; tp = (P & G).sum(); return float(2 * tp / max(2 * tp + (P & ~G).sum() + (~P & G).sum(), 1))


pf = probs(fp32); d0 = dice(pf); out = dict(blur=a.blur, member=a.member, fp32_dice=d0, layers={})
print(f"FP32 dice {d0:.4f}", flush=True)
configs = {f"only {l}": [x for x in CONV_LAYERS if x != l] for l in CONV_LAYERS}
configs.update({f"scheme {k}": v for k, v in SCHEMES.items()})
configs.update({f"all but {l}": [l] for l in CONV_LAYERS})
for name, fl in configs.items():
    pq = probs(quantize(fp32, torch.from_numpy(Xc), fl)); d = np.abs(pf - pq)
    Mf, Mq = pf >= a.thr, pq >= a.thr
    out["layers"][name] = dict(dice=dice(pq), d_dice=dice(pq) - d0, prob_mae=float(d.mean()), prob_max=float(d.max()),
                               mask_iou_fp32_vs_int8=float((Mf & Mq).sum() / max((Mf | Mq).sum(), 1)))
    r = out["layers"][name]
    print(f"{name:28s} dice {r['dice']:.4f} ({r['d_dice']:+.4f}) | prob MAE {r['prob_mae']:.2e} | mask IoU vs fp32 {r['mask_iou_fp32_vs_int8']:.4f}", flush=True)
json.dump(out, open(f"{ROOT}/results/sensitivity_blur{a.blur}_member{a.member}.json", "w"), indent=1)
