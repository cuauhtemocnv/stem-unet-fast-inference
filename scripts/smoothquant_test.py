"""SmoothQuant for the conv U-Net, GPU INT8: does migrating activation range into the weights improve INT8?

SmoothQuant (Xiao et al. 2023): for a layer y = W x, scale each input channel c of x by 1/s_c and the matching weight
input channel by s_c, with s_c = amax_x(c)^alpha / amax_W(c)^(1 - alpha).  The product is unchanged; per-tensor activation
quantization then sees channels of similar range.  ModelOpt's smoothquant only handles Linear layers, so it is done here
by hand: every conv input in this U-Net is ReLU(conv(...)), possibly through MaxPool / bilinear Resize / Concat, and all
of these commute with a positive per-channel scale, so 1/s is folded exactly into the producing conv's output channels
(weights and bias; its per-output-channel weight quantization is unaffected).  A skip tensor feeding two convs (via
MaxPool and via Concat) gets one scale from both consumers.  The network input (min-max normalised, all channels [0, 1])
is not smoothed.  The ONNX graph and the TensorRT engine are therefore identical in structure to the plain INT8 ones.

Per model (blur 00_01 and 01_02, members 0-2, dose 1e6):
  fp32            PyTorch reference (TF32 off)
  fp16            TensorRT FP16 from models/onnx
  int8            ModelOpt INT8, activations pct 99.99          (as in results/gpu_int8_*.json)
  int8+edit       same, Q/DQ edit share_skip + int8_resize     (as in results/int8_qdq_fix_*.json)
  sq-int8(+edit)  SmoothQuant fold, then the same INT8 pipeline
SmoothQuant alpha in {0.25, 0.5, 0.75, 0.9} x activation calibrator {max, pct99.99} is swept with PyTorch fake-quant and
selected by mask IoU vs FP32 on the 64 *calibration* windows (no ground truth, no evaluation windows).
Evaluation: Dice vs ground truth and mask IoU / probability MAE vs FP32 on the 207 held-out evaluation windows.
Speed: member 0 of each blur, batch 1 and 32, engines interleaved over 3 rounds (median).

usage: python scripts/smoothquant_test.py [--blurs 00_01,01_02] [--members 0,1,2]     (trt-infer env, one GPU)
Output: models/onnx_int8_qdq/sq_int8/..., results/smoothquant_<GPU>.json
"""
import os, sys, copy, json, argparse
import numpy as np
import torch
from scipy.special import expit
import tensorrt as trt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from stemq.unet import UNet
from stemq.data import calib_and_test, load_samples
from stemq.trt_utils import build_engine, TRTModel, run, bench, seg, vs_ref
from stemq.modelopt_int8 import fold_bn, collect, set_activation_range, export_onnx
from stemq.qdq_surgery import rewrite

ap = argparse.ArgumentParser()
ap.add_argument("--blurs", default="00_01,01_02"); ap.add_argument("--members", default="0,1,2")
ap.add_argument("--alphas", default="0.25,0.5,0.75,0.9"); ap.add_argument("--n-calib", type=int, default=64)
a = ap.parse_args()
GPU = torch.cuda.get_device_name(0).replace(" ", "_"); STREAM = torch.cuda.Stream()
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
ALPHAS = [float(x) for x in a.alphas.split(",")]
print("GPU", GPU, "| TensorRT", trt.__version__, flush=True)


def groups(m):
    """(producer conv, [(consumer conv, input-channel slice)]) for every smoothable tensor of the BN-folded U-Net."""
    d1, d2, d3, u2, u1 = m.dconv_down1.net, m.dconv_down2.net, m.dconv_down3.net, m.dconv_up2.net, m.dconv_up1.net
    A = slice(None)
    return [(d1[0], [(d1[2], A)]),
            (d1[2], [(d2[0], A), (u1[0], slice(128, 192))]),     # conv1: MaxPool -> down2, and skip -> up1 concat
            (d2[0], [(d2[2], A)]),
            (d2[2], [(d3[0], A), (u2[0], slice(256, 384))]),     # conv2: MaxPool -> down3, and skip -> up2 concat
            (d3[0], [(d3[2], A)]),
            (d3[2], [(u2[0], slice(0, 256))]),                   # through bilinear Resize
            (u2[0], [(u2[2], A)]),
            (u2[2], [(u1[0], slice(0, 128))]),                   # through bilinear Resize
            (u1[0], [(u1[2], A)]),
            (u1[2], [(m.conv_last, A)])]


def input_amax(m, Xc, bs=8):
    """Per-input-channel max |x| of every conv over the calibration windows."""
    st, hs = {}, []
    for mod in m.modules():
        if isinstance(mod, torch.nn.Conv2d):
            def h(mod, inp, out):
                v = inp[0].detach().abs().amax(dim=(0, 2, 3))
                st[mod] = torch.maximum(st[mod], v) if mod in st else v
            hs.append(mod.register_forward_hook(h))
    with torch.no_grad():
        for i in range(0, len(Xc), bs):
            m(torch.from_numpy(Xc[i:i + bs]).cuda())
    for h in hs: h.remove()
    return st


def smooth(mf, Xc, alpha):
    m = copy.deepcopy(mf); st = input_amax(m, Xc)
    with torch.no_grad():
        for prod, cons in groups(m):
            C = prod.out_channels
            ax = torch.zeros(C, device="cuda"); aw = torch.zeros(C, device="cuda")
            for c, sl in cons:
                ax = torch.maximum(ax, st[c][sl]); aw = torch.maximum(aw, c.weight[:, sl].abs().amax(dim=(0, 2, 3)))
            s = ax.clamp_min(1e-5).pow(alpha) / aw.clamp_min(1e-5).pow(1 - alpha)
            s = torch.where(ax > 0, s, torch.ones_like(s))          # dead channels: leave alone
            prod.weight.div_(s.view(-1, 1, 1, 1)); prod.bias.div_(s)
            for c, sl in cons:
                c.weight[:, sl] *= s.view(1, -1, 1, 1)
    torch.cuda.synchronize()                                    # in-place edits on the default stream; run() uses STREAM
    return m


def int8(mf, Xc, calib):
    q = collect(mf, Xc, "max") if calib == "max" else set_activation_range(collect(mf, Xc, "histogram"), "percentile", percentile=99.99)
    torch.cuda.synchronize()                                    # amax copies on the default stream; run() uses STREAM
    return q


def engine(onnx_path, tag, b, k, flags):
    d = f"{ROOT}/models/trt/{GPU}/smoothquant"; os.makedirs(d, exist_ok=True)
    return TRTModel(build_engine(onnx_path, f"{d}/blur_{b}_member_{k:02d}_{tag}.engine", flags=flags)[0])


def export_both(q, x1, sub, b, k):
    d = f"{ROOT}/models/onnx_int8_qdq/{sub}/blur_{b}"; os.makedirs(d, exist_ok=True)
    p = f"{d}/member_{k:02d}.onnx"; export_onnx(q, x1, p)
    pe = f"{d}/member_{k:02d}_edit.onnx"; rewrite(p, pe, share_skip=True, int8_resize=True)
    return p, pe


out = f"{ROOT}/results/smoothquant_{GPU}.json"
res = json.load(open(out)) if os.path.exists(out) else dict(gpu=GPU, tensorrt=trt.__version__, alphas=ALPHAS, members={}, bench={})
for b in a.blurs.split(","):
    for k in [int(x) for x in a.members.split(",")]:
        key = f"{b}/member_{k:02d}"; ck = torch.load(f"{ROOT}/models/fp32/blur_{b}/member_{k:02d}.pth", weights_only=False)
        m = UNet(); m.load_state_dict(ck["state_dict"]); m = m.eval().cuda()
        ci, ti = calib_and_test(b, int(ck["seed"]), a.n_calib)
        Xc, _ = load_samples(b, ci, with_masks=False); X, Y = load_samples(b, ti)
        pr = expit(run(m, X, STREAM)); prc = expit(run(m, Xc, STREAM))
        R = dict(n_eval=len(X), n_calib=len(Xc), fp32=seg(pr, Y), sweep={})
        mf = fold_bn(m)

        # SmoothQuant sweep (fake-quant), selection on calibration windows only
        best = None
        for al in ALPHAS:
            ms = smooth(mf, Xc, al)
            dlog = float(np.abs(run(ms, X[:16], STREAM) - run(mf, X[:16], STREAM)).max())
            for cal in ("max", "pct99.99"):
                q = int8(ms, Xc, cal)
                iou_c = vs_ref(expit(run(q, Xc, STREAM)), prc)["mask_iou_vs_fp32"]
                p = expit(run(q, X, STREAM))
                R["sweep"][f"a{al}_{cal}"] = dict(fold_max_abs_dlogit=dlog, calib_iou_vs_fp32=iou_c, eval=dict(seg=seg(p, Y), **vs_ref(p, pr)))
                print(f"{key} SQ a={al} {cal:8s} fold |dlogit| {dlog:.1e}  calib IoU {iou_c:.4f}  eval dice {seg(p, Y)['dice']:.4f}"
                      f"  eval IoU {vs_ref(p, pr)['mask_iou_vs_fp32']:.4f}", flush=True)
                if best is None or iou_c > best[0]:
                    best = (iou_c, al, cal)
        for cal in ("max", "pct99.99"):                          # unsmoothed fake-quant, same selection metric
            q = int8(mf, Xc, cal)
            R["sweep"][f"none_{cal}"] = dict(calib_iou_vs_fp32=vs_ref(expit(run(q, Xc, STREAM)), prc)["mask_iou_vs_fp32"])
        R["selected"] = dict(alpha=best[1], calib=best[2], calib_iou_vs_fp32=best[0])
        print(f"{key} selected alpha={best[1]} {best[2]} (calib IoU {best[0]:.4f}; unsmoothed pct99.99 "
              f"{R['sweep']['none_pct99.99']['calib_iou_vs_fp32']:.4f})", flush=True)

        # TensorRT engines
        x1 = torch.from_numpy(Xc[:1])
        p0, p0e = export_both(int8(mf, Xc, "pct99.99"), x1, "int8_pct99.99_sqtest", b, k)
        p1, p1e = export_both(int8(smooth(mf, Xc, best[1]), Xc, best[2]), x1, "sq_int8", b, k)
        E = {"fp16": engine(f"{ROOT}/models/onnx/blur_{b}/member_{k:02d}.onnx", "fp16", b, k, ("fp16",)),
             "int8": engine(p0, "int8", b, k, ("fp16", "int8")), "int8+edit": engine(p0e, "int8_edit", b, k, ("fp16", "int8")),
             "sq-int8": engine(p1, "sq_int8", b, k, ("fp16", "int8")), "sq-int8+edit": engine(p1e, "sq_int8_edit", b, k, ("fp16", "int8"))}
        for n, f in E.items():
            p = expit(run(f, X, STREAM)); s = seg(p, Y); v = vs_ref(p, pr)
            R[n] = dict(seg=s, d_dice=s["dice"] - R["fp32"]["dice"], **v)
            print(f"{key} TRT {n:13s} dice {s['dice']:.4f} ({s['dice'] - R['fp32']['dice']:+.4f})  IoU-vs-fp32 "
                  f"{v['mask_iou_vs_fp32']:.4f}  prob MAE {v['prob_mae']:.1e}", flush=True)
        if k == int(a.members.split(",")[0]):
            T = {n: {1: [], 32: []} for n in E}
            for _ in range(3):
                for n, f in E.items():
                    for bs in (1, 32):
                        T[n][bs].append(bench(f, bs, STREAM, n=50)["ms_per_batch"])
            res["bench"][b] = {n: {bs: float(np.median(v)) for bs, v in d.items()} for n, d in T.items()}
            for n, d in res["bench"][b].items():
                print(f"   bench {b} {n:13s} b1 {d[1]:.3f} ms   b32 {d[32]:.2f} ms ({32000 / d[32]:.0f} win/s)", flush=True)
        res["members"][key] = R
        json.dump(res, open(out, "w"), indent=1)
        del E; torch.cuda.empty_cache()
print("done")
