"""Summarise run-9457.sh: per build and (M, N, K), what untuned auto ran (heuristic list, kernel-name match),
its cold-L2 median (median over repeats of each run's median), the spread over repeats, and its difference
against the cutlass output; explicit backends for reference.
  python3 summarize_9457.py results"""
import glob, json, statistics, sys
from collections import defaultdict
NAMES = {"395df1e2b7": "base 395df1e2", "2bfec9d93d": "branch 2bfec9d9", "5a7d5b16d9": "PR head 5a7d5b16"}
runs = defaultdict(list)  # (build, shape, M, backend) -> rows
env = {}
for f in sorted(glob.glob(f"{sys.argv[1]}/r[123]-*/results.json")):
    build = f.split("/")[-2].split("-", 1)[1]
    d = json.load(open(f)); env[build] = d["environment"]
    for r in d["results"]:
        if "backend" in r:
            runs[(build, r["shape"], r["M"], r["backend"])].append(r)
def match(auto, rows_by_backend):
    ks = set(auto.get("kernels", []))
    return [b for b, rs in rows_by_backend.items() if rs and "error" not in rs[0] and set(rs[0].get("kernels", [])) == ks]
print("| build | (M, N, K) | auto list | auto ran (kernels match) | auto cold median µs [min..max of 3] | diff vs cutlass | b12x | cudnn | cutlass |")
print("|---|---|---|---|---|---|---|---|---|")
for shape, M in (("ba", 8), ("ba", 4096), ("out", 8), ("out", 4096)):
    for build in NAMES:
        a = runs.get((build, shape, M, "auto"), [])
        if not a: continue
        N, K = a[0]["N"], a[0]["K"]
        med = lambda rs: statistics.median(r["cold_us"] for r in rs) if rs and all("cold_us" in r for r in rs) else None
        spread = lambda rs: f"[{min(r['cold_us'] for r in rs):.1f}..{max(r['cold_us'] for r in rs):.1f}]" if rs else ""
        lists = {tuple(r.get("auto_list") or []) for r in a}
        bb = {b: runs.get((build, shape, M, b), []) for b in ("b12x", "cudnn", "cutlass", "cute-dsl")}
        m = sorted({x for r in a for x in match(r, {b: [rr for rr in bb[b] if rr.get('kernels')] for b in bb})})
        diffs = [r.get("diff_vs_cutlass") for r in a if r.get("diff_vs_cutlass") is not None]
        f = lambda b: f"{med(bb[b]):.1f}" if med(bb[b]) else "–"
        print(f"| {NAMES[build]} | ({M}, {N}, {K}) | {' / '.join(','.join(l) for l in lists)} | {','.join(m) or '?'} | {med(a):.1f} {spread(a)} | {max(diffs):.1e} | {f('b12x')} | {f('cudnn')} | {f('cutlass')} |")
e = next(iter(env.values()))
print(f"\nflashinfer versions: { {NAMES[k]: v['flashinfer'] for k, v in env.items()} }; torch {e['torch']}, cutlass-dsl {e.get('dist:nvidia-cutlass-dsl')}, cuDNN {e['cudnn']} (frontend {e.get('dist:nvidia-cudnn-frontend')}), driver {e['driver'].split(',')[0]}, GPU {e['gpu']} cc {e['cc']}")
