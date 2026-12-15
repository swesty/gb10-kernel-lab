"""Ask the CUDA driver how many CTAs of a dumped kernel fit on one SM.

  python3 occupancy_probe.py <kernel.cubin> <threads_per_cta> <dyn_smem_bytes>[,<more>...] [carveout_pct]

Prints the device's per-SM limits, the function's registers and static shared memory, and
cuOccupancyMaxActiveBlocksPerMultiprocessor for each dynamic shared-memory size (with the carveout preference
set if given). A cooperative launch succeeds only if grid <= this * SM count.
"""
import re
import subprocess
import sys

from cuda.bindings import driver as cu


def ck(r):
    err, *rest = r if isinstance(r, tuple) else (r,)
    if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"{err}")
    return rest[0] if len(rest) == 1 else rest


def main():
    cubin, threads = sys.argv[1], int(sys.argv[2])
    smems = [int(x) for x in sys.argv[3].split(",")]
    carveout = int(sys.argv[4]) if len(sys.argv) > 4 else None
    name = re.search(r"Function (\S+):", subprocess.run(["cuobjdump", "-res-usage", cubin],
                                                          capture_output=True, text=True).stdout).group(1)
    ck(cu.cuInit(0))
    dev = ck(cu.cuDeviceGet(0))
    ctx = ck(cu.cuDevicePrimaryCtxRetain(dev))
    ck(cu.cuCtxSetCurrent(ctx))
    A = cu.CUdevice_attribute
    attrs = {k: ck(cu.cuDeviceGetAttribute(getattr(A, k), dev)) for k in (
        "CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT", "CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR",
        "CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN", "CU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK",
        "CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR", "CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR",
        "CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR")}
    for k, v in attrs.items():
        print(f"{k.replace('CU_DEVICE_ATTRIBUTE_', ''):40} {v}")
    mod = ck(cu.cuModuleLoad(cubin.encode()))
    fn = ck(cu.cuModuleGetFunction(mod, name.encode()))
    F = cu.CUfunction_attribute
    for k in ("CU_FUNC_ATTRIBUTE_NUM_REGS", "CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES", "CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK"):
        print(f"{k.replace('CU_FUNC_ATTRIBUTE_', ''):40} {ck(cu.cuFuncGetAttribute(getattr(F, k), fn))}")
    if carveout is not None:
        ck(cu.cuFuncSetAttribute(fn, F.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, carveout))
    for s in smems:
        ck(cu.cuFuncSetAttribute(fn, F.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, max(s, 0)))
        n = ck(cu.cuOccupancyMaxActiveBlocksPerMultiprocessor(fn, threads, s))
        print(f"dyn_smem={s:6}  carveout={carveout}  max CTAs/SM={n}  -> cooperative grid limit {n * attrs['CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT']}")


if __name__ == "__main__":
    main()
