"""Summarise fi_gemm_backends.py output: per (recipe, shape, M), each backend's cold/hot time, the backend
`auto` ran, and how far auto is from the fastest backend. Optional second file = control (other FlashInfer).

  python3 summarize.py fi-077/results.json [ctl-071/results.json] [--metric cold_us|hot_us] > summary.md
"""
import json
import sys
from collections import defaultdict

ORDER = ("b12x", "cutlass", "cudnn", "cute-dsl")


def load(path):
    d = json.load(open(path))
    rows = defaultdict(dict)
    for r in d["results"]:
        if "backend" in r:
            rows[(r["recipe"], r["shape"], r["M"])][r["backend"]] = r
    return d["environment"], rows


def auto_ran(auto_row, rows):
    """The backend the untuned auto call ran: entry 0 of the heuristic's list, checked against kernel names."""
    lst = auto_row.get("auto_list") or []
    first = lst[0] if lst else None
    ks = set(auto_row.get("kernels", []))
    match = [b for b in ORDER if b in rows and "error" not in rows[b] and set(rows[b].get("kernels", [])) == ks]
    return first, match


def fmt(v):
    return "–" if v is None else f"{v:.1f}"


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    metric = "hot_us" if "--metric" in sys.argv and sys.argv[sys.argv.index("--metric") + 1] == "hot_us" else "cold_us"
    env, rows = load(args[0])
    ctl = load(args[1])[1] if len(args) > 1 else None
    print(f"FlashInfer {env['flashinfer']}, {env['gpu']} (cc {env['cc']}, {env['sm_count']} SMs), "
          f"torch {env['torch']}, cutlass-dsl {env.get('dist:nvidia-cutlass-dsl')}, cuDNN {env.get('cudnn')}; "
          f"metric: {metric} (median, µs)\n")
    hdr = "| recipe | shape | M | " + " | ".join(ORDER) + " | auto runs | auto / best |" + (" auto ctl | b12x ctl |" if ctl else "")
    print(hdr)
    print("|" + "---|" * (hdr.count("|") - 1))
    worst = []
    for key in sorted(rows, key=lambda k: (k[0], k[1], k[2])):
        r = rows[key]
        t = {b: r[b].get(metric) for b in ORDER if b in r and "error" not in r[b]}
        best_b = min((b for b in t if t[b]), key=lambda b: t[b], default=None)
        cells = []
        for b in ORDER:
            v = t.get(b)
            s = fmt(v)
            cells.append(f"**{s}**" if b == best_b else s)
        a = r.get("auto", {})
        first, match = auto_ran(a, r) if a else (None, [])
        ratio = (a.get(metric) / t[best_b]) if a.get(metric) and best_b else None
        mism = "" if not match or first in match else f" (kernels match {','.join(match)})"
        line = f"| {key[0]} | {key[1]} | {key[2]} | " + " | ".join(cells) + f" | {first}{mism} | {fmt(ratio) if ratio is None else f'{ratio:.2f}×'} |"
        if ctl is not None:
            c = ctl.get(key, {})
            ca, cb = c.get("auto", {}).get(metric), c.get("b12x", {}).get(metric)
            line += f" {fmt(ca)} | {fmt(cb)} |"
        print(line)
        if ratio and ratio > 1.15:
            worst.append((ratio, key, first, best_b))
    print("\nauto more than 15% slower than the fastest backend:")
    for ratio, key, first, best_b in sorted(worst, reverse=True):
        print(f"- {key[0]} {key[1]} M={key[2]}: auto ran {first}, {ratio:.2f}× the fastest ({best_b})")
    errs = defaultdict(list)
    for key, r in rows.items():
        for b, x in r.items():
            if "error" in x:
                errs[(key[0], b, x["error"][:90])].append(f"{key[1]}@{key[2]}")
            elif x.get("diff_vs_cutlass", 0) > 1e-2:
                errs[(key[0], b, f"diff vs cutlass {x['diff_vs_cutlass']:.3g}")].append(f"{key[1]}@{key[2]}")
    print("\nerrors / disagreements:")
    for (rec, b, e), where in sorted(errs.items()):
        print(f"- {rec} {b}: {e} ({len(where)}: {', '.join(where[:6])}{'…' if len(where) > 6 else ''})")


if __name__ == "__main__":
    main()
