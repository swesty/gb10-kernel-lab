# B1 proxy fence on sm_120 (jarvis, 2026-11-24)

These files cover the same check as `../gb10-spark5/`, run on jarvis (RTX PRO 6000 Blackwell Workstation, sm_120a, 188 SMs, 128 MB L2). Container image `vllm/vllm-openai:v0.34.0` with FlashInfer 0.7.3, nvidia-cutlass-dsl 4.8.0 and `cutlass.CUDA_VERSION` 13.4 (`versions.txt`). The PR file was mounted over `flashinfer/experimental/b12x/sequence/mtp_feedback/_cute_prefill.py`.

Three variants (`md5.txt`):

- `patched`: the B1 PR file without the fence (`d067bbbd…`, the same file as on spark-5);
- `fenced`: the B1 PR file with the gated fence (`3fe9d34b…`, the same file as on spark-5). On DSL 13.4 the gate takes the `fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster` branch, which spark-5 (13.3) could not test;
- `fallback`: `fenced` with the gate changed to `>= (99, 0)`, which forces the `fence_proxy("async.shared", space="cta")` branch that CUDA < 13.4 gets.

## Results

| Tokens | patched (µs) | fenced, 13.4 branch (µs) | fallback (µs) |
|---|---|---|---|
| 16 | 39, 39 | 39, 39 | 39, 39 |
| 64 | 51, 51 | 51, 51 | 51, 51 |
| 256 | 61, 61 | 61, 61 | 61, 61 |
| 1,024 | 207, 205 | 207, 205 | 207, 207 |
| 4,096 | 688, 690 | 688, 688 | 692, 692 |

Median of 20 launches, each after a 512 MB L2 flush, two alternating rounds (`mtp.txt`). Every run matched the BF16 reference identically across variants.

- Registers 220 at 16 tokens and 164 at 4,096 tokens, dynamic shared memory 50,176 and 66,560 B, local loads/stores 0, for all three (`regcheck.csv`).
- `test_mtp_feedback_plus.py`: 12 passed, 8 failed, 1 skipped for both `fenced` and `fallback` (`pytest_*.txt`). The same 8 tests fail on jarvis without the fence (`../../pr-validation-20261119/sm120-jarvis/pytest_mtp_patched_with_new_test.txt`).
- SASS, every MTP GEMM kernel in each compile cache (`drain_check.txt`, `sass_check_*.txt`):
  - `patched`: 0 of 40 releases ordered in each of 5 kernels;
  - `fallback`: `MEMBAR.ALL.CTA` + `FENCE.VIEW.ASYNC.S` after the last `LDSM` and before the arrive, 40 of 40 in each of 12 kernels (same as GB10);
  - `fenced` (13.4 branch): no `MEMBAR` or `FENCE` at all. The only opcode difference from `patched` is one extra `NOP` per release (24 → 64 `NOP`s). It sits right after the last `LDSM`, just before the arrive, and its wait mask covers all six scoreboards. 40 of 40 releases in each of 12 kernels drain the scoreboards set by that k-block's `LDSM`s.
- `ctl_decode.txt` shows the first release of one kernel per variant with decoded control bits. In `patched`, the arrive has an empty wait mask, so it can issue while the last `LDSM` (scoreboard 0) is still in flight.

Caveats:

- The control-bit layout (write scoreboard, read scoreboard, wait mask, stall) is the publicly reverse-engineered Volta-through-Hopper encoding. NVIDIA does not document it, and it is assumed, not confirmed, to hold for sm_120. The `NOP`-only opcode diff does not depend on that assumption.
- The image's own `cuobjdump` (CUDA 13.0) prints no instructions for these cubins, so disassembly used the host's CUDA 13.2 toolkit mounted into the container (`sass_tool.txt`).

## Run

`prep.sh` ran beside the production engine: it built the fallback variant, warmed the compile caches, ran the SASS check and ran pytest. `outage.sh` stopped production `qwen3.8-27b` through llamactl, ran the timing and ncu steps, and restarted production on exit. Production was down from 11:42:53 to 11:48:14 UTC (`outage_start`, `outage_end`, `driver.log`). Afterwards `/v1/models` returned 200 and a chat completion returned `ok`. `common.sh` holds the shared settings; `sass_fence120.py`, `drain_check.py` and `ctl.py` are the SASS tools.
