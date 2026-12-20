#!/bin/bash
# prep.sh: runs BESIDE production (no outage). Builds the fallback variant, warms every compile cache,
# checks the SASS of each variant, and runs the test file on both fence forms.
cd ~/fi-pr; source ./common.sh; mkdir -p $O fallback
sed 's/>= (13, 4)/>= (99, 0)/' fenced/_cute_prefill.py > fallback/_cute_prefill.py   # force the < 13.4 branch
grep -c ">= (99, 0)" fallback/_cute_prefill.py >> $O/driver.log
md5sum patched/_cute_prefill.py fenced/_cute_prefill.py fallback/_cute_prefill.py > $O/md5.txt
run fenced python3 -c "import cutlass,flashinfer;print('CUDA_VERSION',cutlass.CUDA_VERSION,'flashinfer',flashinfer.__version__)" > $O/versions.txt
log "prep: warm caches"
for V in patched fenced fallback; do for T in 16 64 256 1024 4096; do
  run $V python3 mtp_gemm_harness.py --tokens $T --iters 2 --flush-mb $FLUSH | grep -E "stock:" | sed "s/^/warm T=$T $V /" >> $O/warm.txt
done; done
log "prep: sass"
for V in patched fenced fallback; do
  run $V python3 /w/sass_fence120.py /root/.cache/b12x /w/out/fence120/sass_$V > $O/sass_check_$V.txt 2>&1
done
log "prep: pytest"
for V in fenced fallback; do
  echo "== $V pytest test_mtp_feedback_plus.py ($(date -u +%FT%TZ))" > $O/pytest_$V.txt
  run $V timeout 1800 python3 -m pytest -q -p no:cacheprovider tests/experimental/b12x/sequence/test_mtp_feedback_plus.py >> $O/pytest_$V.txt 2>&1
done
log "prep: done"; echo done > $O/PREP_DONE
