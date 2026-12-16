"""YaoleWu's request on flashinfer#3170 (comment 7756737576) for #9457 commit 302ca896d73: at (M, N, K) = (8, 96, 2560),
with both packed NVFP4 operands viewed as torch.float4_e2m1fn_x2, does untuned auto launch b12x and match the
original byte-input CUTLASS result? No timing. Run against 302ca896 and, to show the bug it fixes, 5a7d5b16.

  1. reference: backend="cutlass", uint8 operands
  2. backend="auto", native float4_e2m1fn_x2 operands: heuristic list, kernels launched (torch.profiler), equality
  3. backend="b12x", native operands
  4. backend="auto", uint8 operands (sanity)

  python3 native_fp4_check.py --json out.json
"""
import argparse, json, os, sys, traceback
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fi_gemm_backends import Problem, environment, auto_choice, kernel_names  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--shape", default="ba")
    ap.add_argument("--m", type=int, default=8)
    a = ap.parse_args()
    from flashinfer import mm_fp4
    p = Problem("nvfp4", a.shape, a.m)
    nat = torch.float4_e2m1fn_x2
    res = dict(environment=environment(), case=dict(M=p.m, N=p.n, K=p.k), rows=[])

    def run(label, a_op, b_op, backend):
        out = torch.empty_like(p.out)
        row = dict(label=label, backend=backend, a_dtype=str(a_op.dtype), b_dtype=str(b_op.dtype))
        try:
            mm_fp4(a_op, b_op.T, p.a_sf, p.b_sf.T, p.alpha, torch.bfloat16, out, block_size=16,
                   use_8x4_sf_layout=False, backend=backend)
            torch.cuda.synchronize()
            if backend == "auto":
                row["auto_list"] = auto_choice(mm_fp4)
            row["kernels"] = kernel_names(lambda: mm_fp4(a_op, b_op.T, p.a_sf, p.b_sf.T, p.alpha, torch.bfloat16,
                                                         out, block_size=16, use_8x4_sf_layout=False, backend=backend))
            row["ok"] = True
            return row, out.clone()
        except Exception as exc:  # noqa: BLE001
            row["ok"] = False
            row["error"] = f"{type(exc).__name__}: {str(exc)[:400]}"
            row["trace_tail"] = traceback.format_exc().splitlines()[-4:]
            return row, None

    ref_row, ref = run("1 reference cutlass, uint8", p.a, p.b, "cutlass")
    res["rows"].append(ref_row)
    for label, a_op, b_op, be in (("2 auto, native fp4", p.a.view(nat), p.b.view(nat), "auto"),
                                  ("3 b12x, native fp4", p.a.view(nat), p.b.view(nat), "b12x"),
                                  ("4 auto, uint8", p.a, p.b, "auto")):
        row, out = run(label, a_op, b_op, be)
        if out is not None and ref is not None:
            row["bit_identical_to_cutlass_uint8"] = bool(torch.equal(out, ref))
            row["max_abs_diff"] = float((out.float() - ref.float()).abs().max())
        res["rows"].append(row)
    for r in res["rows"]:
        print(json.dumps({k: v for k, v in r.items() if k not in ("trace_tail",)}), flush=True)
    json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
