"""Quantize the 3 ensemble members of one blur range to INT8 (two schemes), save TorchScript models, evaluate vs FP32.

usage: python scripts/quantize_blur.py --blur 00_01 [--version v2] [--n-calib 64] [--n-test 128] [--threads 16]
Outputs:
  models/fp32/blur_<b>/member_0k.pth            clean FP32 state_dict + config (starting point for ONNX / TensorRT)
  models/<scheme>/blur_<b>/member_0k.pt         TorchScript INT8 model (torch.jit.load, no code needed; x86 CPU)
  results/blur_<b>.json                         fidelity, accuracy vs ground truth, size and CPU latency
"""
import os, sys, json, time, argparse
import numpy as np
import torch
from scipy.special import expit
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from stemq.unet import load_fp32
from stemq.data import ckpt_path, member_seed, calib_and_test, load_samples, BLURS
from stemq.quant import quantize, to_torchscript, SCHEMES

ap = argparse.ArgumentParser()
ap.add_argument("--blur", required=True, choices=list(BLURS)); ap.add_argument("--version", default="v2")
ap.add_argument("--n-calib", type=int, default=64); ap.add_argument("--n-test", type=int, default=0, help="0 = all remaining held-out windows")
ap.add_argument("--threads", type=int, default=os.cpu_count()); ap.add_argument("--thr", type=float, default=0.5)
ap.add_argument("--members", default="0,1,2")
a = ap.parse_args()
torch.set_num_threads(a.threads)
B = 4


@torch.inference_mode()
def run(model, X):
    return torch.cat([model(torch.from_numpy(X[i:i + B])) for i in range(0, len(X), B)]).numpy()


def seg(p, Y, thr):
    P = p >= thr; G = Y > 0
    tp, fp, fn = int((P & G).sum()), int((P & ~G).sum()), int((~P & G).sum())
    return dict(dice=2 * tp / max(2 * tp + fp + fn, 1), iou=tp / max(tp + fp + fn, 1),
                precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1), tp=tp, fp=fp, fn=fn)


def fidelity(lf, lq, thr):
    pf, pq = expit(lf), expit(lq); Mf, Mq = pf >= thr, pq >= thr
    d = np.abs(pf - pq)
    return dict(logit_mae=float(np.abs(lf - lq).mean()), prob_mae=float(d.mean()), prob_max=float(d.max()),
                prob_p999=float(np.quantile(d, 0.999)), mask_iou_fp32_vs_int8=float((Mf & Mq).sum() / max((Mf | Mq).sum(), 1)),
                pixels_flipped=int((Mf != Mq).sum()), pixels_positive_fp32=int(Mf.sum()))


def latency(model, x, n=5):
    with torch.inference_mode():
        for _ in range(2): model(x)
        t = time.perf_counter()
        for _ in range(n): model(x)
    return 1000 * (time.perf_counter() - t) / n


def bench(model, x):
    out = {}
    for th in sorted({1, a.threads}):
        torch.set_num_threads(th); out[f"ms_batch1_{th}threads"] = latency(model, x)
    torch.set_num_threads(a.threads)
    return out


CPU = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "unknown")
res = dict(cpu=CPU, node=os.uname().nodename, blur=a.blur, blur_sigma_A=BLURS[a.blur], version=a.version, dose="1e6 e-/A^2", threshold=a.thr, n_calib=a.n_calib,
           n_test=a.n_test, backend="x86 (fbgemm)", torch=torch.__version__, threads=a.threads, members={}, schemes=SCHEMES)
ens_logits = {}
MEM = [int(m) for m in a.members.split(',')]
ALL_CAL = set().union(*[set(calib_and_test(a.blur, member_seed(ckpt_path(a.blur, m, a.version)), a.n_calib, a.n_test)[0]) for m in MEM])
for k in MEM:
    ck = ckpt_path(a.blur, k, a.version); seed = member_seed(ck)
    fp32 = load_fp32(ck)
    ci, ti = calib_and_test(a.blur, seed, a.n_calib, a.n_test)
    Xc, _ = load_samples(a.blur, ci, with_masks=False); Xt, Yt = load_samples(a.blur, ti)
    print(f"[{a.blur} member {k}] seed {seed}: calib {len(ci)} / eval {len(ti)} held-out test windows (disjoint)", flush=True)
    d = f"{ROOT}/models/fp32/blur_{a.blur}"; os.makedirs(d, exist_ok=True)
    torch.save(dict(state_dict=fp32.state_dict(), config=dict(in_channels=19, out_channels=19, base_filters=64),
                    blur_sigma_A=BLURS[a.blur], dose_per_A2=1e6, seed=seed, source=os.path.relpath(ck, os.environ["STEMQ_CKPT"])), f"{d}/member_{k:02d}.pth")
    x1 = torch.from_numpy(Xt[:1])
    lf = run(fp32, Xt)
    R = dict(seed=seed, calib_idx=ci.tolist(), test_idx=ti.tolist(), fp32=dict(seg=seg(expit(lf), Yt, a.thr),
             size_MB=os.path.getsize(f"{d}/member_{k:02d}.pth") / 1e6, **bench(to_torchscript(fp32, x1), x1)))
    if k == MEM[0]:
        keep = np.array([i not in ALL_CAL for i in ti]); ens_idx = ti[keep]; ens_X, ens_Y = Xt[keep], Yt[keep]
        ens_logits["fp32"] = [lf[keep]]
    else: ens_logits["fp32"].append(run(fp32, ens_X))
    for sch, fl in SCHEMES.items():
        t0 = time.time(); q = quantize(fp32, torch.from_numpy(Xc), fl); tq = time.time() - t0
        ts = to_torchscript(q, x1)
        d = f"{ROOT}/models/{sch}/blur_{a.blur}"; os.makedirs(d, exist_ok=True); path = f"{d}/member_{k:02d}.pt"
        torch.jit.save(ts, path)
        ts2 = torch.jit.load(path)                                   # evaluate the saved file itself
        lq = run(ts2, Xt)
        R[sch] = dict(path=os.path.relpath(path, ROOT), size_MB=os.path.getsize(path) / 1e6, quantize_s=tq,
                      seg=seg(expit(lq), Yt, a.thr), fidelity=fidelity(lf, lq, a.thr), **bench(ts2, x1))
        ens_logits.setdefault(sch, []).append(lq[keep] if k == MEM[0] else run(ts2, ens_X))
        f_, s_ = R[sch]["fidelity"], R[sch]["seg"]
        print(f"   {sch:10s}: dice {s_['dice']:.4f} (fp32 {R['fp32']['seg']['dice']:.4f}) | prob MAE {f_['prob_mae']:.2e} max {f_['prob_max']:.3f} | "
              f"mask IoU fp32 vs int8 {f_['mask_iou_fp32_vs_int8']:.4f} | {R[sch]['size_MB']:.2f} MB (fp32 {R['fp32']['size_MB']:.2f}) | "
              f"{R[sch][f'ms_batch1_{a.threads}threads']:.0f} ms vs fp32 {R['fp32'][f'ms_batch1_{a.threads}threads']:.0f} ms ({a.threads} thr)", flush=True)
    res["members"][str(k)] = R

# ensemble (mean of member probabilities) on member 0's test windows
sig = expit
pf = np.mean([sig(l) for l in ens_logits["fp32"]], 0)
res["ensemble_on_member0_test"] = dict(n_windows=int(len(ens_idx)), note="member-0 eval windows, excluding every member's calibration windows", fp32=seg(pf, ens_Y, a.thr))
for sch in SCHEMES:
    pq = np.mean([sig(l) for l in ens_logits[sch]], 0); d = np.abs(pf - pq); Mf, Mq = pf >= a.thr, pq >= a.thr
    res["ensemble_on_member0_test"][sch] = dict(seg=seg(pq, ens_Y, a.thr), prob_mae=float(d.mean()), prob_max=float(d.max()),
                                                mask_iou_fp32_vs_int8=float((Mf & Mq).sum() / max((Mf | Mq).sum(), 1)))
os.makedirs(f"{ROOT}/results", exist_ok=True)
json.dump(res, open(f"{ROOT}/results/blur_{a.blur}.json", "w"), indent=1)
print("wrote", f"{ROOT}/results/blur_{a.blur}.json")
