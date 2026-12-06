#!/bin/bash
# After a queue finishes, run eval_img2svg_strategy.sh on every step_* checkpoint of a run, in parallel on free 4090s.
#   RUN_DIR=output/<run> WAIT_LOG=logs/stage1/r9_queue.log bash scripts/strategy_eval_run.sh
set -u
cd /data/phd23_weiguang_zhang/works/OmniSVG-train
RUN_DIR="${RUN_DIR:?}"
WAIT_LOG="${WAIT_LOG:-}"
SET="${SET:-real31_bin_synthlike}"
GPUS=(${GPUS:-0 1 3 4})

if [ -n "$WAIT_LOG" ]; then
  until grep -q ALL_NIGHT_DONE "$WAIT_LOG" 2>/dev/null; do sleep 120; done
fi
gpu_free() { [ "$(nvidia-smi -i "$1" --query-gpu=memory.used --format=csv,noheader,nounits | tr -dc '0-9')" -lt 1000 ]; }

run=$(basename "$RUN_DIR")
for ck in $(ls -d "$RUN_DIR"/step_* | sort -t_ -k2 -n); do
  step=$(basename "$ck")
  [ -f "eval_results/${SET}_samp8_t0.5_${run}_${step}/strategy_final/metrics_cand1/img2svg_summary.json" ] && continue
  gpu=""
  while [ -z "$gpu" ]; do
    for g in "${GPUS[@]}"; do
      [ -e "/tmp/strategy_gpu$g.lock" ] && continue
      gpu_free "$g" && { gpu=$g; break; }
    done
    [ -z "$gpu" ] && sleep 60
  done
  touch "/tmp/strategy_gpu$gpu.lock"
  echo "[$(date '+%m-%d %H:%M')] strategy eval $run/$step on GPU $gpu"
  ( GPU=$gpu SET=$SET WEIGHT="$ck/model.safetensors" bash scripts/eval_img2svg_strategy.sh \
      > "logs/stage1/strategy_${run}_${step}.log" 2>&1; rm -f "/tmp/strategy_gpu$gpu.lock" ) &
  sleep 90
done
wait
/data/phd23_weiguang_zhang/conda/CONDA35/envs/omni_test/bin/python scripts/overnight_summary.py > logs/stage1/night_summary_stdout.log 2>&1
echo "[$(date '+%m-%d %H:%M')] STRATEGY_RUN_DONE"
