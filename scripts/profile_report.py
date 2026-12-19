"""Turn the raw GPU profiles into tables: results/profile_gpu.md (+ results/profile_nsys_<GPU>.json).

Inputs: results/profile_gpu_<GPU>.json  (scripts/profile_gpu.py --mode full)
        logs/prof/nsys_*.sqlite          (optional, Nsight Systems trace of --mode trace; newest file is used)
Per TensorRT layer: time (IProfiler), precision/layout (engine inspector), FLOPs and minimum bytes moved (from shapes,
including channel padding of vectorised layouts), achieved TFLOP/s and GB/s, arithmetic intensity vs the roofline ridge.
Nsight Compute: logs/prof/ncu_*.ncu-rep (newest), read with the ncu_report module from $NCU_REPORT_PY.
usage: python scripts/profile_report.py [--gpu NVIDIA_H100_80GB_HBM3] [--nsys logs/prof/nsys_<job>.sqlite] [--ncu logs/prof/ncu_<job>.ncu-rep]
"""
import os, re, glob, json, sqlite3, argparse
from collections import defaultdict
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# H100 SXM5 80 GB datasheet, dense (no sparsity)
PEAK = dict(tflops={"FP32": 66.9, "TF32": 494.7, "FP16": 989.4, "INT8": 1978.9}, hbm_GBs=3350.0, l2_MB=50)

ap = argparse.ArgumentParser(); ap.add_argument("--gpu", default="NVIDIA_H100_80GB_HBM3"); ap.add_argument("--nsys", default=None); ap.add_argument("--ncu", default=None)
a = ap.parse_args()
g = json.load(open(f"{ROOT}/results/profile_gpu_{a.gpu}.json"))
BATCHES = sorted({int(k.rsplit("_b", 1)[1]) for k in g["layer_times"]})
L = []


def dtype(fmt):
    return "INT8" if "Int8" in fmt else "FP16" if "FP16" in fmt else "FP32"


def layout(fmt):
    if "Thirty-two wide" in fmt: return "NC/32HW32"
    if "% 8" in fmt: return "NHWC8"
    if "Channel major" in fmt: return "NHWC"
    if "Row major linear" in fmt: return "NCHW"
    return fmt[:20]


def nbytes(t, batch):
    n, c, h, w = t["Dimensions"]; n = batch
    pad = 32 if "Thirty-two wide" in t["Format/Datatype"] else 8 if "% 8" in t["Format/Datatype"] else 1
    c = -(-c // pad) * pad
    return n * c * h * w * {"INT8": 1, "FP16": 2, "FP32": 4}[dtype(t["Format/Datatype"])]


def short(l):
    n, t = l["Name"], l["LayerType"]
    m = re.search(r"/(dconv_\w+?|conv_last)/(?:net/net\.(\d)/)?(Conv|input_quantizer)", n)
    if t == "CaskConvolution" and m:
        return m.group(1) if m.group(1) == "conv_last" else f"{m.group(1)}.conv{1 if m.group(2) == '0' else 2}"
    if t == "CaskPooling": return "maxpool" + ("_2" if "maxpool_1" in n else "_1")
    if t == "Resize": return "upsample" + ("_2" if "Resize_1" in n else "_1")
    if t == "Reformat":
        io = f"{dtype(l['Inputs'][0]['Format/Datatype'])}/{layout(l['Inputs'][0]['Format/Datatype'])}→{dtype(l['Outputs'][0]['Format/Datatype'])}/{layout(l['Outputs'][0]['Format/Datatype'])}"
        if "QuantizeLinear" in n:
            tgt = re.search(r"/(dconv_\w+?|maxpool(?:_1)?|conv_last)/", n)
            return f"quantize→{tgt.group(1) if tgt else '?'} ({io})"
        tgt = re.search(r"to (/\w+)", n)
        return f"reformat{(' →' + tgt.group(1)) if tgt else ' (output)' if 'Output' in n or l is LAST else ''} ({io})"
    return f"{t}"


def category(l):
    t = l["LayerType"]
    return {"CaskConvolution": "conv", "CaskPooling": "maxpool", "Resize": "upsample"}.get(t, "quantize/reformat" if t == "Reformat" else t)


def flops(l, b):
    if l["LayerType"] != "CaskConvolution": return 0.0
    o = l["Outputs"][0]["Dimensions"]; return 2.0 * b * o[2] * o[3] * l["Weights"]["Count"]


def moved(l, b):
    w = (l.get("Weights", {}).get("Count", 0) * (1 if dtype(l["Inputs"][0]["Format/Datatype"]) == "INT8" else 2))
    return sum(nbytes(t, b) for t in l["Inputs"]) + sum(nbytes(t, b) for t in l["Outputs"]) + w


def compute_dtype(l, prec):
    d = dtype(l["Inputs"][0]["Format/Datatype"])
    return "TF32" if (d == "FP32" and prec == "tf32") else d


def ms_of(times, name):
    if name in times: return times[name]
    k = [v for kk, v in times.items() if kk.startswith(name) or name.startswith(kk)]
    return k[0] if k else float("nan")


ENG = g["engines"]; PRECS = [p for p in ("tf32", "fp16", "int8") if p in ENG]
rows = {}
for p in PRECS:
    for b in BATCHES:
        T = g["layer_times"][f"{p}_b{b}"]; R = []
        for l in ENG[p]["Layers"]:
            LAST = ENG[p]["Layers"][-1]
            ms = ms_of(T, l["Name"]); F = flops(l, b); B = moved(l, b); cd = compute_dtype(l, p)
            R.append(dict(layer=short(l), type=category(l), io=f"{dtype(l['Inputs'][0]['Format/Datatype'])}→{dtype(l['Outputs'][0]['Format/Datatype'])}",
                          ms=ms, gflop=F / 1e9, mb=B / 1e6, tflops=F / ms / 1e9 if F else 0.0, gbs=B / ms / 1e6,
                          ai=F / B if F else 0.0, compute=cd, tactic=l.get("TacticName", "")))
        rows[(p, b)] = R
e2e = g["e2e"]
json.dump({f"{p}_b{b}": R for (p, b), R in rows.items()}, open(f"{ROOT}/results/profile_layers_{a.gpu}.json", "w"), indent=1)

# ---------------- 1. where the time goes, by class ----------------
L += [f"# GPU profile: {g['gpu'].replace('_', ' ')}, TensorRT {g['tensorrt']}, torch {g['torch']} (blur {g['blur']}, member {g['member']})", "",
      "Per-layer times from TensorRT's IProfiler, which synchronises after every layer, so the layer sum exceeds the end-to-end time; "
      "shares are of the layer sum. Peaks used: H100 SXM5 dense, "
      f"FP16 {PEAK['tflops']['FP16']:.0f} / INT8 {PEAK['tflops']['INT8']:.0f} / TF32 {PEAK['tflops']['TF32']:.0f} TFLOP/s, HBM {PEAK['hbm_GBs'] / 1000:.2f} TB/s, L2 {PEAK['l2_MB']} MB.", "",
      "## 1. Where the time goes (TensorRT engines)", "",
      "| engine | batch | layers | end-to-end ms | CUDA Graph ms | layer sum ms | conv | quantize/reformat | upsample | maxpool |", "|---|---|---|---|---|---|---|---|---|---|"]
for b in BATCHES:
    for p in PRECS:
        R = rows[(p, b)]; tot = sum(r["ms"] for r in R); cat = defaultdict(float)
        for r in R: cat[r["type"]] += r["ms"]
        e = e2e[f"trt_{p}_b{b}"]
        L.append(f"| {p.upper()} | {b} | {len(R)} | {e['ms']:.3f} | {e.get('ms_cuda_graph', float('nan')):.3f} | {tot:.3f} | " + " | ".join(
            f"{cat[c]:.3f} ({100 * cat[c] / tot:.0f} %)" for c in ("conv", "quantize/reformat", "upsample", "maxpool")) + " |")

# ---------------- 2. per-layer tables ----------------
for p in PRECS:
    for b in BATCHES[-1:]:
        R = rows[(p, b)]; tot = sum(r["ms"] for r in R)
        L += ["", f"## 2. {p.upper()} engine, batch {b}: every layer", "",
              "| # | layer | in→out | ms | % | GFLOP | MB moved | TFLOP/s (% of peak) | GB/s (% of HBM) | FLOP/byte (ridge) |", "|---|---|---|---|---|---|---|---|---|---|"]
        for i, r in enumerate(R):
            ridge = PEAK["tflops"][r["compute"]] * 1e3 / PEAK["hbm_GBs"]
            tf = f"{r['tflops']:.0f} ({100 * r['tflops'] / PEAK['tflops'][r['compute']]:.0f} %)" if r["gflop"] else "–"
            ai = f"{r['ai']:.0f} ({ridge:.0f})" if r["gflop"] else "–"
            L.append(f"| {i} | {r['layer']} | {r['io']} | {r['ms']:.3f} | {100 * r['ms'] / tot:.1f} | {r['gflop']:.1f} | {r['mb']:.0f} | {tf} | "
                     f"{r['gbs']:.0f} ({100 * r['gbs'] / PEAK['hbm_GBs']:.0f} %) | {ai} |")

# ---------------- 3. INT8 vs FP16, conv by conv ----------------
if "int8" in PRECS and "fp16" in PRECS:
    for b in BATCHES:
        c16 = {r["layer"]: r for r in rows[("fp16", b)] if r["type"] == "conv"}; c8 = {r["layer"]: r for r in rows[("int8", b)] if r["type"] == "conv"}
        L += ["", f"## 3. INT8 vs FP16 conv by conv, batch {b}", "",
              "| conv | GFLOP | FP16 ms | FP16 TFLOP/s | INT8 ms | INT8 TOP/s | INT8 speed-up |", "|---|---|---|---|---|---|---|"]
        for k in c16:
            if k in c8:
                L.append(f"| {k} | {c16[k]['gflop']:.1f} | {c16[k]['ms']:.3f} | {c16[k]['tflops']:.0f} | {c8[k]['ms']:.3f} | {c8[k]['tflops']:.0f} | {c16[k]['ms'] / c8[k]['ms']:.2f}× |")
        s16 = {t: sum(r["ms"] for r in rows[("fp16", b)] if r["type"] == t) for t in ("conv", "quantize/reformat", "upsample", "maxpool")}
        s8 = {t: sum(r["ms"] for r in rows[("int8", b)] if r["type"] == t) for t in s16}
        L += ["", "| class | FP16 ms | INT8 ms | Δ ms |", "|---|---|---|---|"] + [f"| {t} | {s16[t]:.3f} | {s8[t]:.3f} | {s8[t] - s16[t]:+.3f} |" for t in s16]

# ---------------- 4. end-to-end incl. PyTorch, CUDA Graphs ----------------
L += ["", "## 4. End-to-end latency, plain vs CUDA Graph replay (ms per batch)", "", "| backend | " + " | ".join(f"b{b} plain | b{b} graph" for b in BATCHES) + " |",
      "|---" * (1 + 2 * len(BATCHES)) + "|"]
for n in dict.fromkeys(k.rsplit("_b", 1)[0] for k in e2e):
    L.append(f"| {n} | " + " | ".join(f"{e2e[f'{n}_b{b}']['ms']:.3f} | {e2e[f'{n}_b{b}'].get('ms_cuda_graph', float('nan')):.3f}" for b in BATCHES) + " |")

# ---------------- 5. PyTorch kernels by class ----------------
def kclass(k):
    s = k.lower()
    if "upsample" in s: return "upsample"
    if "max_pool" in s: return "maxpool"
    if "catarray" in s or "cat_" in s: return "concat"
    if "bn_fw" in s or "batch_norm" in s or "batchnorm" in s: return "batchnorm"
    if "fft" in s or "cf32" in s or "complex" in s: return "conv (FFT algorithm)"
    if any(x in s for x in ("conv", "fprop", "sgemm", "xmma", "gemm", "winograd", "cutlass", "dgrad")): return "conv"
    if "elementwise" in s or "relu" in s or "clamp" in s or "add" in s: return "elementwise (ReLU/add)"
    if "copy" in s or "cast" in s or "nchwtonhwc" in s or "nhwctonchw" in s: return "copy/layout"
    return "other"


PK = g["pytorch_kernels"]
L += ["", "## 5. PyTorch: GPU kernel time by class (ms per forward; torch.profiler)", ""]
cls = ["conv", "conv (FFT algorithm)", "batchnorm", "elementwise (ReLU/add)", "upsample", "maxpool", "concat", "copy/layout", "other"]
L += ["| backend | kernels/forward | total ms | " + " | ".join(cls) + " |", "|---" * (3 + len(cls)) + "|"]
for k, rws in PK.items():
    c = defaultdict(float); tot = sum(r["ms_per_forward"] for r in rws)
    for r in rws: c[kclass(r["kernel"])] += r["ms_per_forward"]
    L.append(f"| {k} | {sum(r['calls_per_forward'] for r in rws):.0f} | {tot:.2f} | " + " | ".join(f"{c[x]:.2f} ({100 * c[x] / tot:.0f} %)" if c[x] else "–" for x in cls) + " |")

# ---------------- 6. Nsight Systems ----------------
db_path = a.nsys or (sorted(glob.glob(f"{ROOT}/logs/prof/nsys_*.sqlite"), key=os.path.getmtime) or [None])[-1]
if db_path and os.path.exists(db_path):
    db = sqlite3.connect(db_path); S = dict(db.execute("select id, value from StringIds"))
    ranges = [(s, e, t) for s, e, t in db.execute("select start, end, text from NVTX_EVENTS where text is not null and end is not null")
              if re.fullmatch(r"(pytorch|trt)_\w+_b\d+", t)]
    K = np.array(db.execute("select start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall(), dtype=np.int64)
    it = 20; NS = {}
    L += ["", f"## 6. Nsight Systems timeline ({os.path.basename(db_path)}; {it} iterations per range)", "",
          "| range | wall ms / iter | GPU busy ms / iter | GPU busy % | kernels / iter | mean kernel µs | top kernel (share) |", "|---|---|---|---|---|---|---|"]
    for s, e, t in ranges:
        k = K[(K[:, 0] >= s) & (K[:, 1] <= e)]
        busy, cur_s, cur_e = 0, None, None                          # union of kernel intervals
        for ks, ke, _ in k:
            if cur_e is None or ks > cur_e:
                if cur_e is not None: busy += cur_e - cur_s
                cur_s, cur_e = ks, ke
            else: cur_e = max(cur_e, ke)
        if cur_e is not None: busy += cur_e - cur_s
        dur = defaultdict(int)
        for ks, ke, nm in k: dur[S[int(nm)]] += ke - ks
        top = max(dur, key=dur.get) if dur else ""
        NS[t] = dict(wall_ms=(e - s) / it / 1e6, busy_ms=busy / it / 1e6, kernels=len(k) / it, mean_kernel_us=(k[:, 1] - k[:, 0]).mean() / 1e3 if len(k) else 0,
                     top_kernels={n: v / it / 1e6 for n, v in sorted(dur.items(), key=lambda x: -x[1])[:8]})
        r = NS[t]
        L.append(f"| {t} | {r['wall_ms']:.3f} | {r['busy_ms']:.3f} | {100 * r['busy_ms'] / r['wall_ms']:.0f} % | {r['kernels']:.0f} | {r['mean_kernel_us']:.1f} | "
                 f"{top[:45]} ({100 * dur[top] / max(sum(dur.values()), 1):.0f} %) |")
    json.dump(NS, open(f"{ROOT}/results/profile_nsys_{a.gpu}.json", "w"), indent=1)

# ---------------- 7. Nsight Compute ----------------
rep = a.ncu or (sorted(glob.glob(f"{ROOT}/logs/prof/ncu_*.ncu-rep"), key=os.path.getmtime) or [None])[-1]
if rep and os.path.exists(rep) and os.environ.get("NCU_REPORT_PY"):
    import sys; sys.path.insert(0, os.environ["NCU_REPORT_PY"]); import ncu_report
    MET = dict(us="gpu__time_duration.sum", sm="sm__throughput.avg.pct_of_peak_sustained_elapsed",
               tensor="sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
               mem="gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed", dram="dram__throughput.avg.pct_of_peak_sustained_elapsed",
               l2="lts__throughput.avg.pct_of_peak_sustained_elapsed", rd="dram__bytes_read.sum", wr="dram__bytes_write.sum")
    ctx = ncu_report.load_report(rep); K = defaultdict(list)
    for ri in range(ctx.num_ranges()):
        rg = ctx.range_by_idx(ri)
        for ai in range(rg.num_actions()):
            act = rg.action_by_idx(ai); nv = act.nvtx_state(); tag = None
            for d in nv.domains():
                for r in nv.domain_by_id(d).push_pop_ranges():
                    if re.fullmatch(r"(pytorch|trt)_\w+_b\d+", r): tag = r
            if tag is None: continue
            v = {}
            for k, mname in MET.items():
                mm = act.metric_by_name(mname); v[k] = mm.as_double() if mm is not None else float("nan")
            v["us"] /= 1e3; v["dram_MB"] = (v.pop("rd") + v.pop("wr")) / 1e6
            if not v["dram"] == v["dram"]:                       # metric absent (Hopper names it differently): from bytes / time
                v["dram"] = 100 * v["dram_MB"] * 1e6 / (v["us"] * 1e-6) / (PEAK["hbm_GBs"] * 1e9)
            v["kernel"] = act.name(); K[tag].append(v)

    def bound(v):
        if max(v["sm"], v["mem"]) < 60: return "latency/occupancy"
        return "compute" if v["sm"] >= v["mem"] else "memory"
    NC = {}
    L += ["", f"## 7. Nsight Compute hardware counters ({os.path.basename(rep)}; one forward per range)", "",
          "Throughput as % of the H100 peak, per kernel. Bound: compute if SM ≥ memory throughput, memory otherwise; "
          "latency/occupancy if neither reaches 60 % (the kernel cannot fill the GPU). 'memory %' is the busiest memory unit "
          "(L1/shared, L2 or DRAM); DRAM % = measured DRAM bytes / kernel time / 3.35 TB/s. Nsight Compute locks the clocks to base "
          "frequency, so its kernel times are a little longer than in the timing runs.", "",
          "| range | kernels | GPU µs (sum) | time-weighted SM % | tensor-pipe % | memory % | DRAM % | compute-bound | memory-bound | latency-bound |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for tag, ks in K.items():
        tot = sum(k["us"] for k in ks); w = lambda f: sum(k[f] * k["us"] for k in ks) / tot
        sh = defaultdict(float)
        for k in ks: sh[bound(k)] += k["us"] / tot
        NC[tag] = dict(kernels=ks, total_us=tot)
        L.append(f"| {tag} | {len(ks)} | {tot:.0f} | {w('sm'):.0f} | {w('tensor'):.0f} | {w('mem'):.0f} | {w('dram'):.0f} | "
                 f"{100 * sh['compute']:.0f} % | {100 * sh['memory']:.0f} % | {100 * sh['latency/occupancy']:.0f} % |")
    for tag, ks in K.items():
        p, b = re.fullmatch(r"trt_(\w+)_b(\d+)", tag).groups() if tag.startswith("trt") else (None, None)
        lay = [r["layer"] for r in rows[(p, int(b))]] if p and (p, int(b)) in rows and len(rows[(p, int(b))]) == len(ks) else None
        if not tag.endswith("b32"): continue
        L += ["", f"### {tag}: per kernel", "", "| # | " + ("layer" if lay else "kernel") + " | µs | SM % | tensor % | memory % | DRAM % | L2 % | DRAM MB | bound |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for i, k in enumerate(ks):
            nm = lay[i] if lay else k["kernel"][:60]
            L.append(f"| {i} | {nm} | {k['us']:.1f} | {k['sm']:.0f} | {k['tensor']:.0f} | {k['mem']:.0f} | {k['dram']:.0f} | {k['l2']:.0f} | {k['dram_MB']:.0f} | {bound(k)} |")
    json.dump(NC, open(f"{ROOT}/results/profile_ncu_{a.gpu}.json", "w"), indent=1)

open(f"{ROOT}/results/profile_gpu.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
