"""SHA-1265 sweep: per (recipe, shape, M), b12x with tiles along M (default) and along N (FI3170_RASTER_N=1), and
cuDNN, each the median of its two interleaved runs (cold L2). Then the "picked / fastest" geomean of the auto
policies with and without N-major.
  python3 sweep_1265.py results"""
import glob, json, math, statistics, sys
from collections import defaultdict
R = sys.argv[1]
t = defaultdict(list)
for mode in (0, 1):
    for f in glob.glob(f"{R}/sweep-r*-rn{mode}/results.json"):
        for r in json.load(open(f))["results"]:
            if "cold_us" in r:
                be = r["backend"] if r["backend"] != "b12x" else f"b12x-{'N' if mode else 'M'}"
                if be == "cudnn": be = f"cudnn-{mode}"
                t[(r["recipe"], r["shape"], r["M"], be)].append(r["cold_us"])
med = {k: statistics.median(v) for k, v in t.items()}
cases = sorted({k[:3] for k in med})
print("| recipe | shape | M | b12x along M | b12x along N | N / M | cuDNN | best |")
print("|---|---|---|---|---|---|---|---|")
worse = []
for rec, sh, m in cases:
    bm, bn = med.get((rec, sh, m, "b12x-M")), med.get((rec, sh, m, "b12x-N"))
    cd = statistics.median([x for mode in (0, 1) for x in t.get((rec, sh, m, f"cudnn-{mode}"), [])]) if any((rec, sh, m, f"cudnn-{mode}") in t for mode in (0, 1)) else None
    if bm is None or bn is None: continue
    best = min((v, k) for k, v in (("b12x-M", bm), ("b12x-N", bn), ("cudnn", cd)) if v)
    if bn / bm > 1.03: worse.append((rec, sh, m, bn / bm))
    print(f"| {rec} | {sh} | {m} | {bm:.1f} | {bn:.1f} | {bn/bm:.2f} | {cd:.1f} | {best[1]} |" if cd else f"| {rec} | {sh} | {m} | {bm:.1f} | {bn:.1f} | {bn/bm:.2f} | – | {best[1]} |")
print("\nN-major more than 3% slower than M-major:", worse or "none")
def geo(rec, b12x_key, policy):
    rs = []
    for r2, sh, m in cases:
        if r2 != rec: continue
        b = med.get((rec, sh, m, b12x_key))
        cds = [x for mode in (0, 1) for x in t.get((rec, sh, m, f"cudnn-{mode}"), [])]
        if b is None or not cds: continue
        c = statistics.median(cds); best = min(b, c, med.get((rec, sh, m, "b12x-M"), 1e9), med.get((rec, sh, m, "b12x-N"), 1e9))
        pick = policy(m, b, c)
        rs.append(pick / best)
    return math.exp(sum(map(math.log, rs)) / len(rs)), max(rs), len(rs)
print("\npicked / fastest (fastest = min of b12x-M, b12x-N, cuDNN), geomean (worst):")
for rec in ("nvfp4", "mxfp8"):
    for key in ("b12x-M", "b12x-N"):
        for name, pol in (("b12x always", lambda m, b, c: b), ("b12x M<=1024 else cuDNN", lambda m, b, c: b if m <= 1024 else c), ("cuDNN always", lambda m, b, c: c)):
            g, w, n = geo(rec, key, pol)
            print(f"  {rec} {key:7} {name:26} {g:.3f} ({w:.2f})  n={n}")

# Rule: walk tiles along N only when M > N (re-read the smaller operand), otherwise along M.
NS = {"qkvz": 16384, "ba": 96, "out": 2560, "gu": 1280, "down": 2560}
for rec, sh, m in cases:
    bm, bn = med.get((rec, sh, m, "b12x-M")), med.get((rec, sh, m, "b12x-N"))
    if bm is not None and bn is not None:
        med[(rec, sh, m, "b12x-rule")] = bn if m > NS[sh] else bm
print("\nrule 'N-major iff M > N':")
for rec in ("nvfp4", "mxfp8"):
    rs_vs_M = [med[(rec, sh, m, "b12x-rule")] / med[(rec, sh, m, "b12x-M")] for r2, sh, m in cases if r2 == rec and (rec, sh, m, "b12x-rule") in med]
    worst = max(rs_vs_M); best = min(rs_vs_M)
    print(f"  {rec}: rule / M-major per case: best {best:.2f}, worst {worst:.2f}, geomean {math.exp(sum(map(math.log, rs_vs_M))/len(rs_vs_M)):.3f}")
    for name, pol in (("b12x always", lambda m, b, c: b), ("b12x M<=1024 else cuDNN", lambda m, b, c: b if m <= 1024 else c)):
        g, w, n = geo(rec, "b12x-rule", pol)
        print(f"  {rec} b12x-rule {name:26} {g:.3f} ({w:.2f})  n={n}")
