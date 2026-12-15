"""Is b12x's spread at (4096, 2560, 6144) NVFP4 placement or heat? One process, one quantization, N copies of the
operands at different addresses (random spacer allocations between them), b12x and cuDNN alternated on each copy.

  timing mode (default): per round, per copy, per backend, bench_gpu_time cold-L2 median (CUPTI). If b12x varies
    copy to copy within a round while cuDNN doesn't, it's placement; if every copy drifts together round to round,
    it's time / heat.
  --ncu: no benchmarking; for each copy and backend, L launches, each after a read-based L2 flush, inside an NVTX
    range named <backend>_c<copy>_l<k>. Run under `ncu --print-nvtx-rename kernel` so each profiled kernel carries
    that name, with --cache-control none --clock-control none and the metrics: gpu__time_duration.sum,
    sm__cycles_elapsed.avg.per_second (the clock the kernel ran at), lts__d_sectors_fill_sysmem.sum (DRAM sectors
    read, x 32 B), lts__t_sectors_aperture_sysmem_op_write.sum, lts__t_sector_hit_rate.pct.

  python3 placement_probe.py --json out.json [--copies 10] [--rounds 3] [--iters 30] [--ncu --launches 3]
"""
import argparse
import json
import os
import random
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fi_gemm_backends import Problem, environment  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--recipe", default="nvfp4", choices=("nvfp4", "mxfp8"))
    ap.add_argument("--shape", default="out")
    ap.add_argument("--m", type=int, default=4096)
    ap.add_argument("--copies", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--backends", default="b12x,cudnn")
    ap.add_argument("--ncu", action="store_true")
    ap.add_argument("--launches", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1268)
    args = ap.parse_args()
    from flashinfer import mm_fp4, mm_mxfp8
    from flashinfer.testing import bench_gpu_time
    from flashinfer.utils import make_l2_flush

    rng = random.Random(args.seed)
    dev = torch.device("cuda", 0)
    p = Problem(args.recipe, args.shape, args.m)
    copies, spacers = [], []
    for i in range(args.copies):
        spacers.append(torch.empty(rng.randint(1, 64) * (1 << 20) + rng.randint(0, 255) * 4096, dtype=torch.uint8, device=dev))
        c = dict(a=p.a.clone(), b=p.b.clone(), a_sf=p.a_sf.clone(), b_sf=p.b_sf.clone(),
                 out=torch.empty_like(p.out))
        c["addr"] = {k: c[k].data_ptr() for k in ("a", "b", "a_sf", "b_sf", "out")}
        copies.append(c)
    backends = args.backends.split(",")

    def fn(c, be):
        if args.recipe == "mxfp8":
            return lambda: mm_mxfp8(c["a"], c["b"].T, c["a_sf"], c["b_sf"], c["out"], torch.bfloat16,
                                    use_8x4_sf_layout=False, backend=be)
        return lambda: mm_fp4(c["a"], c["b"].T, c["a_sf"], c["b_sf"].T, p.alpha, torch.bfloat16, c["out"],
                              block_size=16, use_8x4_sf_layout=False, backend=be)

    # warm up (JIT) and check every copy gives the same output per backend
    ref = {}
    for be in backends:
        for i, c in enumerate(copies):
            fn(c, be)()
            torch.cuda.synchronize()
            o = c["out"].clone()
            if be not in ref:
                ref[be] = o
            elif not torch.equal(o, ref[be]):
                print(f"WARNING: copy {i} {be} output differs from copy 0", flush=True)
    env = environment()
    out = dict(environment=env, args=vars(args), addresses=[c["addr"] for c in copies], rows=[])

    if args.ncu:
        l2 = torch.cuda.get_device_properties(dev).L2_cache_size
        flush = make_l2_flush(4 * l2, dev)
        for k in range(args.launches):
            for i, c in enumerate(copies):
                for be in (backends if (i + k) % 2 == 0 else backends[::-1]):
                    f = fn(c, be)
                    flush()
                    torch.cuda.synchronize()
                    torch.cuda.nvtx.range_push(f"{be}_c{i}_l{k}")
                    f()
                    torch.cuda.nvtx.range_pop()
                    torch.cuda.synchronize()
        print("ncu launches done", flush=True)
    else:
        t0 = time.time()
        for r in range(args.rounds):
            for i, c in enumerate(copies):
                for be in (backends if (i + r) % 2 == 0 else backends[::-1]):
                    times = [t * 1e3 for t in bench_gpu_time(fn(c, be), dry_run_iters=5, repeat_iters=args.iters,
                                                              enable_cupti=True, cold_l2_cache=True)]
                    row = dict(round=r, copy=i, backend=be, t=round(time.time() - t0, 1),
                               cold_us=statistics.median(times), min_us=min(times), max_us=max(times))
                    out["rows"].append(row)
                    print(json.dumps(row), flush=True)
    with open(args.json, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
