"""Experiment switch for SHA-1265: make b12x's dense block-scaled GEMM (Sm120B12xBlockScaledDenseGemmKernel, used by
mm_fp4 and mm_mxfp8 backend="b12x") walk its persistent tiles along N instead of M when FI3170_RASTER_N=1.
Split-K launches are left alone. FI3170_RASTER_N_LOG=1 prints the choice at trace time.

  python3 raster_patch.py <flashinfer source tree>
"""
import pathlib, sys
p = pathlib.Path(sys.argv[1]) / "flashinfer/gemm/kernels/dense_blockscaled_gemm_sm120_b12x.py"
s = p.read_text()
old = """        tile_sched_params = utils.PersistentTileSchedulerParams(
            num_ctas_mnl, cluster_shape_mnl
        )
        if cutlass.const_expr(split_k_slices > 1):"""
new = """        # SHA-1265 experiment switch (not for upstream as is): walk tiles along N.
        _raster_n = __import__("os").environ.get("FI3170_RASTER_N", "0") == "1" and not (
            isinstance(split_k_slices, int) and split_k_slices > 1
        )
        if __import__("os").environ.get("FI3170_RASTER_N_LOG", "0") == "1":
            print(f"[FI3170 raster] tile={tile_shape_mnk} ctas={num_ctas_mnl} raster_along_n={_raster_n}", flush=True)
        tile_sched_params = utils.PersistentTileSchedulerParams(
            num_ctas_mnl, cluster_shape_mnl, raster_along_m=not _raster_n
        )
        if cutlass.const_expr(split_k_slices > 1):"""
assert s.count(old) == 1, "anchor not found exactly once"
p.write_text(s.replace(old, new))
print("patched", p)
