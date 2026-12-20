# common.sh: shared settings for the sm_120 fence check on jarvis (sourced).
IMG=vllm/vllm-openai:v0.34.0; B=/usr/local/lib/python3.12/dist-packages/flashinfer/experimental/b12x
NCU=/opt/nvidia/nsight-compute/2026.1.1; FLUSH=512; O=$HOME/fi-pr/out/fence120
M=launch__registers_per_thread,launch__occupancy_limit_registers,launch__shared_mem_per_block_dynamic,launch__grid_size,smsp__sass_inst_executed_op_local_ld.sum,smsp__sass_inst_executed_op_local_st.sum,gpu__time_duration.sum
run() { V=$1; E=$2; shift 2   # run <patched|fenced|fallback> <entry> args...
  mkdir -p $HOME/fi-pr/cache-f120-$V
  docker run --rm --name fi-pr-f120-$V --gpus all --ipc=host --cap-add SYS_ADMIN -e B12X_COMPILE_WORKERS=1 \
    -e PYTHONDONTWRITEBYTECODE=1 -e HARNESS_FLUSH_MB=$FLUSH -v $HOME/fi-pr/$V/_cute_prefill.py:$B/sequence/mtp_feedback/_cute_prefill.py:ro \
    -v $NCU:/ncu:ro -v $HOME/fi-pr:/w -v $HOME/fi-pr/cache-f120-$V:/root/.cache -w /w --entrypoint $E $IMG "$@" 2>&1 | grep -vE "UserWarning|warnings.warn|use_fast"
}
log() { echo "[$(date -u +%H:%M:%S)] $* | gpu_mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)MiB prod_ctr=$(docker ps -q --filter ancestor=vllm-openai:v0.30.0-pr55601 | wc -l)" | tee -a $O/driver.log; }
