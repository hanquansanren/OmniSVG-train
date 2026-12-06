#!/bin/bash
# Overnight queue: serial training runs on the A6000 + parallel checkpoint evals on free 4090s.
#   screen -dmS night bash --norc -c "bash scripts/overnight_queue.sh > logs/stage1/night_queue.log 2>&1"
# Run registry: logs/stage1/night_runs.tsv (name, output dir, status). Never edit run_single.sh while this runs.
set -u
cd /data/phd23_weiguang_zhang/works/OmniSVG-train
REPO=$PWD
ENV_BIN=/data/phd23_weiguang_zhang/conda/CONDA35/envs/omni_test/bin
export PATH=$ENV_BIN:$PATH
unset CONDA_PREFIX CUDA_VISIBLE_DEVICES
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1

REGISTRY=logs/stage1/night_runs.tsv
STATE=logs/stage1/night_state
mkdir -p "$STATE"
EVAL_SET=real31_bin_synthlike
EVAL_GPUS=(0 1 3 4)
MIN_FREE_GB=80
R3_BEST=$REPO/output/omnisvg_4b_a6000_20261108_055818/best_model/model.safetensors
PRETRAIN=/data/phd23_weiguang_zhang/works/svg/step_15000/model.safetensors

# name | config | init weights
QUEUE=(
  "R5_aug_nomix|train_config_zhuan_a6000_aug_nomix.yaml|$R3_BEST"
  "R6_aug_strong_mix2880|train_config_zhuan_a6000_aug_strong.yaml|$R3_BEST"
  "R7_from15k_aug_mix1440|train_config_zhuan_a6000_aug_from15k.yaml|$PRETRAIN"
  "R8_from15k_aug_mix1440_lr6e5|train_config_zhuan_a6000_aug_from15k_lr6e5.yaml|$PRETRAIN"
)
# QUEUE_SPEC="name|config|init;name|config|init" replaces the queue above; SKIP_R4=1 skips waiting for R4.
if [ -n "${QUEUE_SPEC:-}" ]; then
  IFS=';' read -r -a QUEUE <<< "$QUEUE_SPEC"
fi
SAMPLE_TEMP="${SAMPLE_TEMP:-0.5}"
TRAIN_GPU=2

log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
free_gb() { df -BG --output=avail /data | tail -1 | tr -dc '0-9'; }
training_running() { pgrep -u "$USER" -f "python.*train\.py" >/dev/null; }
gpu_free() { [ "$(nvidia-smi -i "$1" --query-gpu=memory.used --format=csv,noheader,nounits | tr -dc '0-9')" -lt 1000 ]; }
older_than() { [ $(( $(date +%s) - $(stat -c %Y "$1") )) -ge "$2" ]; }

# ---------------------------------------------------------------- maintenance
# Drop optimizer.bin from finished checkpoints (we only ever reload weights) and
# start evals of new step_* checkpoints on idle 4090s.
maintain() {
  local run_dir ckpt f busy gpu key
  for run_dir in $(cut -f2 "$REGISTRY" 2>/dev/null); do
    [ -d "$run_dir" ] || continue
    for ckpt in "$run_dir"/step_* "$run_dir"/best_model; do
      [ -f "$ckpt/model.safetensors" ] || continue
      busy=0
      for f in "$ckpt"/*; do older_than "$f" 180 || busy=1; done
      [ $busy = 1 ] && continue
      if [ -f "$ckpt/optimizer.bin" ]; then
        rm -f "$ckpt/optimizer.bin" && log "pruned $ckpt/optimizer.bin"
      fi
      [ "$(basename "$ckpt")" = best_model ] && continue
      key="$(basename "$run_dir")_$(basename "$ckpt")"
      [ -e "$STATE/eval_$key" ] && continue
      for gpu in "${EVAL_GPUS[@]}"; do
        [ -e "$STATE/gpu$gpu.lock" ] && continue
        gpu_free "$gpu" || continue
        echo "$key" > "$STATE/gpu$gpu.lock"
        touch "$STATE/eval_$key"
        log "eval $key on GPU $gpu"
        (
          CUDA_VISIBLE_DEVICES=$gpu OUTPUT_TAG=$EVAL_SET TEST_DIR_IMG2SVG=./eval/$EVAL_SET \
            WEIGHT_MODEL="$ckpt/model.safetensors" CONDA_ENV="" \
            bash scripts/eval_run.sh > "logs/stage1/night_eval_${key}.log" 2>&1
          echo "$?" > "$STATE/eval_$key"
          rm -f "$STATE/gpu$gpu.lock"
        ) &
        break
      done
    done
  done
}

wait_with_maintenance() {  # poll until training is no longer running
  while training_running; do maintain; sleep 60; done
}

# ---------------------------------------------------------------- R4 (already running)
R4_DIR=output/omnisvg_4b_a6000_20261108_102032
if [ "${SKIP_R4:-0}" != 1 ]; then
  grep -q "^R4_aug_mix1440" "$REGISTRY" 2>/dev/null || printf "R4_aug_mix1440\t%s\trunning\n" "$R4_DIR" >> "$REGISTRY"
  log "waiting for R4 ($R4_DIR)"
  wait_with_maintenance
  sleep 200; maintain
  sed -i "s|^\(R4_aug_mix1440\t[^\t]*\)\trunning$|\1\tdone|" "$REGISTRY"
  log "R4 finished"
fi

# ---------------------------------------------------------------- training queue
for entry in "${QUEUE[@]}"; do
  IFS='|' read -r name cfg init <<< "$entry"
  if [ "$(free_gb)" -lt "$MIN_FREE_GB" ]; then
    log "STOP: only $(free_gb)G free on /data, skipping $name and the rest"
    break
  fi
  until gpu_free "$TRAIN_GPU"; do maintain; log "A6000 busy, waiting to start $name"; sleep 300; done
  before=$(ls -d output/omnisvg_4b_a6000_* 2>/dev/null | sort | tail -1)
  log "start $name ($cfg, init $init)"
  env TRAIN_CONFIG_FILE="$cfg" RESUME_CHECKPOINT="$init" \
    bash run_single.sh > "logs/stage1/night_train_${name}.log" 2>&1 &
  pid=$!
  run_dir=""
  for _ in $(seq 60); do
    sleep 10
    run_dir=$(ls -d output/omnisvg_4b_a6000_* 2>/dev/null | sort | tail -1)
    [ "$run_dir" != "$before" ] && break
    run_dir=""
  done
  printf "%s\t%s\trunning\n" "$name" "${run_dir:-unknown}" >> "$REGISTRY"
  while kill -0 "$pid" 2>/dev/null; do maintain; sleep 60; done
  wait "$pid"; rc=$?
  sleep 200; maintain
  status=done; grep -qaE "Traceback|CUDA out of memory" "logs/stage1/night_train_${name}.log" && status="failed(rc=$rc)"
  sed -i "s|^\($name\t[^\t]*\)\trunning$|\1\t$status|" "$REGISTRY"
  log "$name finished: $status"
done

# ---------------------------------------------------------------- drain evals
log "training queue done, draining evals"
while :; do
  maintain
  pending=$(ls "$STATE"/gpu*.lock 2>/dev/null | wc -l)
  [ "$pending" = 0 ] && break
  sleep 60
done
maintain; sleep 5
while [ -n "$(ls "$STATE"/gpu*.lock 2>/dev/null)" ]; do sleep 60; done

python scripts/overnight_summary.py > logs/stage1/night_summary_stdout.log 2>&1
log "summary written"

# ---------------------------------------------------------------- sampling + IoU on the best new checkpoint
queue_names=()
for entry in "${QUEUE[@]}"; do queue_names+=("${entry%%|*}"); done
best=$(python scripts/overnight_summary.py --print_best --only "${queue_names[@]}" 2>/dev/null)
if [ -n "$best" ] && [ -f "$best" ]; then
  tag="$(basename "$(dirname "$(dirname "$best")")")_$(basename "$(dirname "$best")")"
  gpu=""
  while [ -z "$gpu" ]; do
    for g in "${EVAL_GPUS[@]}"; do gpu_free "$g" && { gpu=$g; break; }; done
    [ -z "$gpu" ] && sleep 60
  done
  log "sampling + IoU selection on $best (GPU $gpu)"
  GPU=$gpu WEIGHT="$best" TAG="$tag" TEMP="$SAMPLE_TEMP" \
    GREEDY_PP="eval_results/${EVAL_SET}_${tag}/task1_img2svg_pp" \
    bash scripts/night_sample_select.sh > "logs/stage1/night_samp8_t${SAMPLE_TEMP}_${tag}.log" 2>&1
  python scripts/overnight_summary.py > logs/stage1/night_summary_stdout.log 2>&1
fi
log "ALL_NIGHT_DONE"
