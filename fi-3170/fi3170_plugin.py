"""pytest plugin for the #3170 follow-ups (load with `-p fi3170_plugin`, /work on PYTHONPATH).

FI3170_TRACE_W4A16=1: wrap b12x's `_w4a16_fused_persistent_grid_x` and record, for every fused W4A16 MoE launch,
  the grid it returns, the cap (sms * blocks_per_sm), the planner's inputs, and the register counts its
  occupancy model assumed (`_w4a16_num_regs`, i.e. the `_W4A16_REGS_SM121` table) for the FC1 and FC2 halves.
  One JSON line per launch to $FI3170_LOG (default /out/w4a16-trace.jsonl).
FI3170_SMEM_PAD=<bytes>: add <bytes> to b12x's W4A16 `_shared_memory_footprint` estimate for CSF scales (the fix check
  for the cooperative-launch failure: the model is 2,048 B below the compiled kernel for the 17-token shape).
FI3170_DUMP_PTRS=1: log the address and size of every tensor passed to b12x's `run_w4a16_moe` (including the tensors
  inside the prepared-weights object) to /out/ptrs.jsonl, to name the buffer compute-sanitizer reports overrunning.
FI3170_STOP_ON_IMA=1: stop the session at the first test whose report mentions "illegal memory access", so a
  bisection step ends as soon as the fault shows. Writes the test id to /out/first-ima.txt.
"""
import json
import os

import pytest

LOG = os.environ.get("FI3170_LOG", "/out/w4a16-trace.jsonl")


def _num(v):
    try:
        return int(v)
    except Exception:  # noqa: BLE001
        return repr(v)


def _model(K, fused):
    """The register-table lookups the occupancy model made for FC1 and FC2 (see _determine_blocks_per_sm)."""
    out = {}
    blk = _num(getattr(fused, "moe_block_size", 0))
    for half in ("fc1", "fc2"):
        tn, tk = _num(getattr(fused, f"{half}_tile_n", 0)), _num(getattr(fused, f"{half}_tile_k", 0))
        key = dict(cta_threads=_num(getattr(fused, "cta_threads", 0)), cta_m_blocks=max(1, blk // 16),
                   cta_n_blocks=tn // 16, cta_k_blocks=tk // 16, uses_m_block_8=(blk == 8))
        try:
            regs = K._w4a16_num_regs(weight_layout=str(getattr(fused, "weight_layout", "packed")), **key)
        except Exception as exc:  # noqa: BLE001
            regs = f"error: {exc}"
        out[half] = dict(tile_n=tn, tile_k=tk, key=list(key.values()), model_regs=regs)
    return out


_SEEN = set()


def _new_cubin_regs():
    """REG of every W4A16 fused cubin dumped since the previous call (CUTE_DSL_KEEP=cubin)."""
    import glob, re, subprocess
    d = os.environ.get("CUTE_DSL_DUMP_DIR")
    if not d:
        return None
    out = []
    for c in sorted(glob.glob(f"{d}/*.cubin")):
        if c in _SEEN:
            continue
        _SEEN.add(c)
        if "W4A16FusedMoe" not in c:
            continue
        txt = subprocess.run(["cuobjdump", "-res-usage", c], capture_output=True, text=True).stdout
        out.append(dict(cubin=os.path.basename(c)[-120:], regs=[int(x) for x in re.findall(r"REG:(\d+)", txt)],
                        shared=[int(x) for x in re.findall(r"SHARED:(\d+)", txt)]))
    return out


def pytest_configure(config):
    pad = int(os.environ.get("FI3170_SMEM_PAD", "0") or 0)
    if pad:
        from flashinfer.experimental.b12x.moe._shared.kernels.w4a16 import kernel as K
        orig_fp = K._shared_memory_footprint

        def padded(**kw):
            v = orig_fp(**kw)
            return v + pad if kw.get("scale_format") == K._CSF_SCALE_FORMAT else v

        K._shared_memory_footprint = padded
    if os.environ.get("FI3170_DUMP_PTRS") == "1":
        import torch
        import b12x.moe._shared.kernels.w4a16.kernel as BK
        orig_run = BK.run_w4a16_moe

        def describe(name, t):
            return dict(name=name, ptr=t.data_ptr(), end=t.data_ptr() + t.numel() * t.element_size(),
                        nbytes=t.numel() * t.element_size(), shape=list(t.shape), dtype=str(t.dtype))

        def logged(*args, **kwargs):
            ts = []
            for i, a in enumerate(args):
                if isinstance(a, torch.Tensor):
                    ts.append(describe(f"arg{i}", a))
                elif hasattr(a, "__dict__"):
                    ts += [describe(f"arg{i}.{k}", v) for k, v in vars(a).items() if isinstance(v, torch.Tensor)]
            ts += [describe(k, v) for k, v in kwargs.items() if isinstance(v, torch.Tensor)]
            with open("/out/ptrs.jsonl", "a") as f:
                f.write(json.dumps(dict(test=os.environ.get("PYTEST_CURRENT_TEST", "").split(" ")[0],
                                        tensors=ts)) + "\n")
            return orig_run(*args, **kwargs)

        BK.run_w4a16_moe = logged
    if os.environ.get("FI3170_TRACE_W4A16") != "1":
        return
    from flashinfer.experimental.b12x.moe._shared.kernels.w4a16 import kernel as K
    orig = K._w4a16_fused_persistent_grid_x

    def traced(*, fused, m, topk, intermediate_size, activation, direct_topk_routes, sms):
        g = orig(fused=fused, m=m, topk=topk, intermediate_size=intermediate_size, activation=activation,
                 direct_topk_routes=direct_topk_routes, sms=sms)
        rec = dict(
            test=os.environ.get("PYTEST_CURRENT_TEST", "").split(" ")[0],
            m=_num(m), topk=_num(topk), intermediate_size=_num(intermediate_size), activation=str(activation),
            direct_topk_routes=bool(direct_topk_routes), sms=_num(sms), grid_x=_num(g),
            blocks_per_sm=_num(getattr(fused, "blocks_per_sm", None)),
            cap=_num(sms) * _num(getattr(fused, "blocks_per_sm", 0)) if isinstance(_num(sms), int) else None,
            cta_threads=_num(getattr(fused, "cta_threads", None)),
            moe_block_size=_num(getattr(fused, "moe_block_size", None)),
            weight_layout=str(getattr(fused, "weight_layout", None)),
            schedule_whole_tiles=bool(getattr(fused, "schedule_whole_tiles", False)),
            size_m=_num(getattr(fused, "size_m", None)), hidden_size=_num(getattr(fused, "hidden_size", None)),
            model=_model(K, fused), new_cubins=_new_cubin_regs(),
        )
        with open(LOG, "a") as f:
            f.write(json.dumps(rec) + "\n")
        return g

    K._w4a16_fused_persistent_grid_x = traced


def pytest_runtest_logreport(report):
    if os.environ.get("FI3170_STOP_ON_IMA") != "1" or report.passed:
        return
    if "illegal memory access" in str(report.longrepr):
        with open("/out/first-ima.txt", "a") as f:
            f.write(f"{report.nodeid} ({report.when})\n")
        pytest.exit(f"illegal memory access at {report.nodeid}", returncode=17)
