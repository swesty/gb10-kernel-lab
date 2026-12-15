"""What would each mm_fp4 / mm_mxfp8 auto policy cost on this GPU? Cold-L2 median, per (shape, M):
time of the backend the policy picks / time of the fastest backend. Geomean and worst over all cases.

  python3 policy.py results/fi-077/results.json [--metric hot_us]
"""
import json, math, sys
from collections import defaultdict
metric = "hot_us" if "--metric" in sys.argv else "cold_us"
d = json.load(open(sys.argv[1]))
t = defaultdict(dict)
for r in d["results"]:
    if "backend" in r and "error" not in r and r.get(metric) and r["backend"] != "auto":
        t[(r["recipe"], r["shape"], r["M"])][r["backend"]] = r[metric]
    if r.get("backend") == "auto" and r.get(metric):
        t[(r["recipe"], r["shape"], r["M"])]["auto"] = r[metric]

def first(order):
    return lambda key, ts: next((b for b in order if b in ts), None)

POLICIES = {
    "nvfp4": {
        "current auto (measured)": lambda k, ts: "auto",
        "cudnn, cutlass (current SM121 list)": first(("cudnn", "cutlass")),
        "b12x, cutlass, cudnn (#9457 / SM120 list)": first(("b12x", "cutlass", "cudnn")),
        "b12x if M<=1024 else cudnn": lambda k, ts: first(("b12x",) if k[2] <= 1024 else ("cudnn",))(k, ts) or first(("cudnn", "cutlass"))(k, ts),
        "cute-dsl if M<=8, b12x if M<=1024, else cudnn": lambda k, ts: (first(("cute-dsl",))(k, ts) if k[2] <= 8 else None) or (first(("b12x",))(k, ts) if k[2] <= 1024 else None) or first(("cudnn", "cutlass"))(k, ts),
        "oracle (fastest)": lambda k, ts: min((b for b in ts if b != "auto"), key=ts.get),
    },
    "mxfp8": {
        "current auto (measured)": lambda k, ts: "auto",
        "b12x, cutlass, cudnn (current list)": first(("b12x", "cutlass", "cudnn")),
        "cudnn first": first(("cudnn", "b12x", "cutlass")),
        "b12x if M<=128 else cudnn": lambda k, ts: (first(("b12x",))(k, ts) if k[2] <= 128 else None) or first(("cudnn", "b12x"))(k, ts),
        "b12x if M<=512 else cudnn": lambda k, ts: (first(("b12x",))(k, ts) if k[2] <= 512 else None) or first(("cudnn", "b12x"))(k, ts),
        "b12x if M<=1024 else cudnn": lambda k, ts: (first(("b12x",))(k, ts) if k[2] <= 1024 else None) or first(("cudnn", "b12x"))(k, ts),
        "oracle (fastest)": lambda k, ts: min((b for b in ts if b != "auto"), key=ts.get),
    },
}
print(f"{d['environment']['flashinfer']} on {d['environment']['gpu']}, metric {metric}; ratio = picked / fastest\n")
for recipe, pols in POLICIES.items():
    keys = [k for k in sorted(t) if k[0] == recipe and len([b for b in t[k] if b != "auto"]) >= 2]
    print(f"{recipe}: {len(keys)} cases (shape x M)")
    for name, pol in pols.items():
        rs = []
        for k in keys:
            ts = t[k]; best = min(v for b, v in ts.items() if b != "auto")
            b = pol(k, ts)
            if b and b in ts: rs.append((ts[b] / best, k))
        g = math.exp(sum(math.log(r) for r, _ in rs) / len(rs))
        w = max(rs)
        print(f"  {name:48} geomean {g:.3f}  worst {w[0]:.2f} ({w[1][1]} M={w[1][2]})  n={len(rs)}")
    print()
