"""FlashInfer mm_fp4 / mm_mxfp8 backend comparison on one GPU (written for GB10, sm_121).

Evidence for flashinfer-ai/flashinfer#3170 action item 3 (b12x in the SM12x auto heuristic) and
for the mm_mxfp8 auto choice on SM121. Successor of gb10-kernel-lab
scripts/dense_gemm_harness.py `vendor` mode (FlashInfer 0.7.1, M = 4096 only); this one needs only
torch + flashinfer, sweeps M, and records which backend `auto` ran.

For every (recipe, shape, M):
  - quantises a random BF16 activation and weight with FlashInfer's own quantisers
    (nvfp4_quantize, 128x4 scales; mxfp8_quantize, 128x4 scales), as tests/gemm does;
  - runs each backend explicitly plus backend="auto";
  - records the list the auto heuristic returned (the untuned call runs its first entry) and the
    kernel names each call launched, so the auto row can be matched to an explicit backend;
  - correctness: relative Frobenius error and cosine against the BF16 product, and the relative
    difference against the cutlass output (all backends consume the same quantised operands);
  - timing: flashinfer.testing.bench_gpu_time (CUPTI), cold L2 (FlashInfer's flush before each
    iteration) and hot L2, median and min over the measured iterations.

Usage:
  python3 fi_gemm_backends.py --json out.json [--recipes nvfp4,mxfp8] [--ms 1,8,32,128,1024,4096]
         [--shapes qkvz,ba,out,gu,down] [--backends ...]
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import traceback

import torch

# Qwen3.8 Flash Next dense projections (N, K); same names as the lab harness.
SHAPES = {
    "qkvz": (16384, 2560),   # GDN in_proj_qkvz
    "ba": (96, 2560),        # GDN in_proj_ba
    "out": (2560, 6144),     # GDN out_proj
    "gu": (1280, 2560),      # shared expert gate+up
    "down": (2560, 640),     # shared expert down
    "attn_qkv": (13312, 2560),
}
BACKENDS = {
    "nvfp4": ("auto", "b12x", "cutlass", "cudnn", "cute-dsl"),
    "mxfp8": ("auto", "b12x", "cutlass", "cudnn", "cute-dsl"),
}
DEV = torch.device("cuda", 0)
MIN_AVAIL_GIB = 6.0
PENDING_NAMES = []  # (record, recipe, shape, M, backend): kernel names, collected after all timing (--kernel-names)


def mem_available_gib():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024 / 1024
    except OSError:
        pass
    return -1.0


def guard_memory():
    avail = mem_available_gib()
    if 0 <= avail < MIN_AVAIL_GIB:
        print(f"ABORT: MemAvailable {avail:.1f} GiB < {MIN_AVAIL_GIB} GiB", flush=True)
        sys.exit(3)
    return avail


def environment():
    import flashinfer
    env = dict(
        flashinfer=flashinfer.__version__,
        torch=torch.__version__,
        torch_cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        python=platform.python_version(),
        host=platform.node(),
        gpu=torch.cuda.get_device_name(DEV),
        cc=".".join(map(str, torch.cuda.get_device_capability(DEV))),
        sm_count=torch.cuda.get_device_properties(DEV).multi_processor_count,
        l2_bytes=getattr(torch.cuda.get_device_properties(DEV), "L2_cache_size", None),
        mem_available_gib=round(mem_available_gib(), 1),
        env={k: v for k, v in os.environ.items() if k.startswith(("FLASHINFER_", "CUTE_DSL_", "CUDA_"))},
    )
    for mod in ("cudnn", "cutlass", "tvm_ffi"):
        try:
            m = __import__(mod)
            env[f"{mod}_py"] = getattr(m, "__version__", getattr(m, "backend_version", lambda: "?")())
        except Exception as exc:  # noqa: BLE001
            env[f"{mod}_py"] = f"unavailable: {type(exc).__name__}"
    try:
        from importlib.metadata import version
        for dist in ("nvidia-cutlass-dsl", "nvidia-cudnn-frontend", "nvidia-cudnn-cu13", "apache-tvm-ffi",
                     "flashinfer-python", "flashinfer-cubin", "flashinfer-jit-cache"):
            try:
                env[f"dist:{dist}"] = version(dist)
            except Exception:  # noqa: BLE001
                pass
    except ImportError:
        pass
    try:
        env["driver"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version,clocks.max.sm,clocks.sm", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as exc:  # noqa: BLE001
        env["driver"] = f"unavailable: {exc}"
    return env


def auto_choice(api):
    """The list the auto heuristic returned on the last call (the untuned call runs entry 0).

    backend_requirement stores it on its own wrapper; outer decorators (functools.wraps) copied the
    wrapper's __dict__ before the first call, so only the real wrapper has the attribute."""
    f, found = api, None
    while f is not None:
        if "suitable_auto_backends" in getattr(f, "__dict__", {}):
            found = f.__dict__["suitable_auto_backends"]
        f = getattr(f, "__wrapped__", None)
    return list(found) if found is not None else None


def kernel_names(fn):
    from torch.profiler import ProfilerActivity, profile
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    names = []
    for ev in prof.events():
        if ev.device_type == torch.autograd.DeviceType.CUDA and ev.name not in names:
            names.append(ev.name)
    return names


def bench(fn, cold, iters):
    from flashinfer.testing import bench_gpu_time
    times = bench_gpu_time(fn, dry_run_iters=max(3, iters // 4), repeat_iters=iters,
                           enable_cupti=True, cold_l2_cache=cold, use_cuda_graph=False)
    times_us = [t * 1e3 for t in times]  # bench_gpu_time returns ms
    return statistics.median(times_us), min(times_us)


def rel(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def cosine(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    return torch.nn.functional.cosine_similarity(a, b, dim=0).item()


class Problem:
    def __init__(self, recipe, shape, m, seed=0):
        from flashinfer import SfLayout, mxfp8_quantize, nvfp4_quantize
        self.recipe, self.shape, self.m = recipe, shape, m
        self.n, self.k = SHAPES[shape]
        g = torch.Generator(device=DEV).manual_seed(seed)
        x = torch.randn((m, self.k), device=DEV, generator=g, dtype=torch.float32).to(torch.bfloat16)
        w = (torch.randn((self.n, self.k), device=DEV, generator=g, dtype=torch.float32) * 0.02).to(torch.bfloat16)
        self.ref = x.float() @ w.float().t()
        if recipe == "nvfp4":
            gx = (448 * 6) / x.float().abs().max()
            gw = (448 * 6) / w.float().abs().max()
            self.a, self.a_sf = nvfp4_quantize(x, gx, sfLayout=SfLayout.layout_128x4, do_shuffle=False)
            self.b, self.b_sf = nvfp4_quantize(w, gw, sfLayout=SfLayout.layout_128x4, do_shuffle=False)
            self.alpha = (1.0 / (gx * gw)).reshape(1).float()
        else:
            self.a, self.a_sf = mxfp8_quantize(x, sf_swizzle_layout=SfLayout.layout_128x4)
            self.b, self.b_sf = mxfp8_quantize(w, sf_swizzle_layout=SfLayout.layout_128x4)
            self.alpha = None
        self.out = torch.empty((m, self.n), device=DEV, dtype=torch.bfloat16)
        del x, w

    @property
    def flops(self):
        return 2.0 * self.m * self.n * self.k

    def bytes_min(self):
        ebits = 4 if self.recipe == "nvfp4" else 8
        blk = 16 if self.recipe == "nvfp4" else 32
        a = self.m * self.k * ebits // 8 + self.m * self.k // blk
        w = self.n * self.k * ebits // 8 + self.n * self.k // blk
        return a + w + self.m * self.n * 2

    def call(self, backend):
        from flashinfer import mm_fp4, mm_mxfp8
        if self.recipe == "nvfp4":
            return lambda: mm_fp4(self.a, self.b.T, self.a_sf, self.b_sf.T, self.alpha, torch.bfloat16,
                                  self.out, block_size=16, use_8x4_sf_layout=False, backend=backend)
        return lambda: mm_mxfp8(self.a, self.b.T, self.a_sf, self.b_sf, self.out, torch.bfloat16,
                                use_8x4_sf_layout=False, backend=backend)

    def api(self):
        from flashinfer import mm_fp4, mm_mxfp8
        return mm_fp4 if self.recipe == "nvfp4" else mm_mxfp8


def run_one(p: Problem, backend, iters, cutlass_out, results, fh):
    guard_memory()
    rec = dict(recipe=p.recipe, shape=p.shape, M=p.m, N=p.n, K=p.k, backend=backend)
    fn = p.call(backend)
    t0 = time.time()
    try:
        fn()
        torch.cuda.synchronize()
    except Exception as exc:  # noqa: BLE001
        rec["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        results.append(rec); fh.write(json.dumps(rec) + "\n"); fh.flush()
        print(json.dumps(rec), flush=True)
        return None
    rec["first_call_s"] = round(time.time() - t0, 2)
    if backend == "auto":
        rec["auto_list"] = auto_choice(p.api())
    out = p.out.clone()
    rec["err_vs_bf16"] = rel(out, p.ref)
    rec["cos_vs_bf16"] = cosine(out, p.ref)
    if cutlass_out is not None:
        rec["diff_vs_cutlass"] = rel(out, cutlass_out)
    # No torch.profiler session before or between timings: on the RTX PRO 6000 (x86, driver 595) any earlier
    # torch.profiler session in the process inflated every later cold-L2 CUPTI time 4x or more, while hot times and
    # GB10 were unaffected (SHA-1265: the first row of each sweep was sane, every row after the first kernel_names()
    # call was not). Kernel names are collected in main() after all timing.
    try:
        rec["cold_us"], rec["cold_min_us"] = bench(fn, True, iters)
        rec["hot_us"], rec["hot_min_us"] = bench(fn, False, iters)
        rec["tflops_cold"] = p.flops / (rec["cold_us"] * 1e6)
        rec["gbs_cold"] = p.bytes_min() / (rec["cold_us"] * 1e3)
    except Exception as exc:  # noqa: BLE001
        rec["bench_error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    PENDING_NAMES.append((rec, p.recipe, p.shape, p.m, backend))
    results.append(rec); fh.write(json.dumps(rec) + "\n"); fh.flush()
    print(json.dumps({k: v for k, v in rec.items() if k != "kernels"}), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True, help="output: JSON lines go to <json>l as they finish")
    ap.add_argument("--recipes", default="nvfp4,mxfp8")
    ap.add_argument("--shapes", default="qkvz,ba,out,gu,down")
    ap.add_argument("--ms", default="1,8,32,128,1024,4096")
    ap.add_argument("--backends", default="", help="override the per-recipe backend list")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--kernel-names", action="store_true", help="record kernel names in a final pass after all timing")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    env = environment()
    print(json.dumps(env), flush=True)
    results = []
    with open(args.json + "l", "w") as fh:
        fh.write(json.dumps(dict(environment=env)) + "\n")
        for recipe in args.recipes.split(","):
            backends = args.backends.split(",") if args.backends else BACKENDS[recipe]
            # cutlass first so every other backend can be diffed against it
            order = ["cutlass"] + [b for b in backends if b != "cutlass"] if "cutlass" in backends else list(backends)
            for shape in args.shapes.split(","):
                for m in (int(v) for v in args.ms.split(",")):
                    try:
                        p = Problem(recipe, shape, m)
                    except Exception as exc:  # noqa: BLE001
                        rec = dict(recipe=recipe, shape=shape, M=m, error=f"quantise: {type(exc).__name__}: {exc}"[:300])
                        results.append(rec); fh.write(json.dumps(rec) + "\n"); print(json.dumps(rec), flush=True)
                        traceback.print_exc()
                        continue
                    cutlass_out = None
                    for backend in order:
                        out = run_one(p, backend, args.iters, cutlass_out, results, fh)
                        if backend == "cutlass":
                            cutlass_out = out
                    del p
                    torch.cuda.empty_cache()
    # kernel names, only now that no more timing follows (see run_one); each problem is rebuilt
    if args.kernel_names:
        for rec, recipe, shape, m, backend in PENDING_NAMES:
            try:
                p = Problem(recipe, shape, m)
                rec["kernels"] = kernel_names(p.call(backend))
                del p
            except Exception as exc:  # noqa: BLE001
                rec["kernels"] = [f"error: {type(exc).__name__}"]
            torch.cuda.empty_cache()
    with open(args.json, "w") as f:
        json.dump(dict(environment=env, results=results), f, indent=1)
    print(f"wrote {args.json} ({len(results)} rows)", flush=True)


if __name__ == "__main__":
    main()
