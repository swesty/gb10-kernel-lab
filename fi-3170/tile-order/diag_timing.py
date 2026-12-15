"""Why are the RTX PRO 6000 sweep's cold-L2 times ~4x its hot times (nvfp4 out M=4096: 425 us cold, 110 hot), while
placement_probe.py's cold time on the same GPU is 115 us? Time the same kernel five ways in one process:

  A  bench_gpu_time(cold_l2_cache=True, enable_cupti=True)     (what fi_gemm_backends.py and placement_probe.py call)
  B  bench_gpu_time(cold_l2_cache=True, enable_cupti=False)    (CUDA-event path)
  C  bench_gpu_time(cold_l2_cache=False, enable_cupti=True)    (hot)
  D  by hand: make_l2_flush(2 x L2); synchronize; event; fn; event; synchronize
  E  as D with a 1 ms host sleep between the synchronize and the first event (idle clock / power state)

for b12x and cuDNN, NVFP4 and MXFP8, out (2560 x 6144) at M = 1 and 4096, using fi_gemm_backends.Problem.
  python3 diag_timing.py --json out.json
"""
import argparse, json, os, statistics, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fi_gemm_backends import Problem, environment  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--iters", type=int, default=30)
    a = ap.parse_args()
    from flashinfer.testing import bench_gpu_time
    from flashinfer.utils import make_l2_flush
    dev = torch.device("cuda", 0)
    flush = make_l2_flush(2 * torch.cuda.get_device_properties(dev).L2_cache_size, dev)

    def by_hand(fn, sleep):
        ts = []
        for _ in range(a.iters):
            flush(); torch.cuda.synchronize()
            if sleep: time.sleep(0.001)
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(); fn(); e1.record(); torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1) * 1e3)
        return statistics.median(ts)

    rows = []
    for recipe in ("nvfp4", "mxfp8"):
        for m in (1, 4096):
            p = Problem(recipe, "out", m)
            for be in ("b12x", "cudnn"):
                fn = p.call(be); fn(); torch.cuda.synchronize()
                med = lambda ts: statistics.median(ts) * 1e3
                r = dict(recipe=recipe, M=m, backend=be,
                         A_cold_cupti=med(bench_gpu_time(fn, dry_run_iters=5, repeat_iters=a.iters, enable_cupti=True, cold_l2_cache=True)),
                         B_cold_events=med(bench_gpu_time(fn, dry_run_iters=5, repeat_iters=a.iters, enable_cupti=False, cold_l2_cache=True)),
                         C_hot_cupti=med(bench_gpu_time(fn, dry_run_iters=5, repeat_iters=a.iters, enable_cupti=True, cold_l2_cache=False)),
                         D_by_hand=by_hand(fn, False), E_by_hand_sleep=by_hand(fn, True))
                rows.append(r); print(json.dumps({k: (round(v, 1) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
            del p; torch.cuda.empty_cache()
    json.dump(dict(environment=environment(), rows=rows), open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
