#!/bin/bash
# Run stage-2 complete evals one after another on one GPU.
#   bash scripts/run_complete_jobs.sh <gpu> <jobs_file>
# Each non-empty line of jobs_file: <test_dir> <output_tag> <weight>
# Waits before each job until the GPU has less than GPU_MAX_USED_MIB in use (another user shares the 4090s).

main() {
  local gpu="$1" jobs="$2"
  cd "$(dirname "$0")/.." || exit 1
  export PATH=/data/phd23_weiguang_zhang/conda/CONDA35/envs/omni_test/bin:$PATH
  export CUDA_DEVICE_ORDER=PCI_BUS_ID
  local max_used="${GPU_MAX_USED_MIB:-12000}" test_dir tag weight used logf
  while read -r test_dir tag weight; do
    [ -n "$test_dir" ] || continue
    while :; do
      used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits | tr -dc '0-9')
      [ "$used" -lt "$max_used" ] && break
      sleep 60
    done
    logf="logs/eval_complete_${tag}_$(basename "$(dirname "$weight")")_$(basename "$(dirname "$(dirname "$weight")")").log"
    echo "[$(date '+%F %T')] GPU $gpu start $tag $weight -> $logf"
    CUDA_VISIBLE_DEVICES="$gpu" CONDA_ENV="" TASKS=complete STAGE=all \
      TEST_DIR_COMPLETE="$test_dir" OUTPUT_TAG="$tag" WEIGHT_MODEL="$weight" \
      bash scripts/eval_run.sh > "$logf" 2>&1
    echo "[$(date '+%F %T')] GPU $gpu end $tag rc=$?"
  done < "$jobs"
}

main "$@"
exit
