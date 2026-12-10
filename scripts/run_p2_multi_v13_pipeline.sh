#!/usr/bin/env bash
# Phase 2 + Phase 3 pipeline:
#   1) Synthesize 17-font V13 --stage2-only dataset -> /data/phd23_weiguang_zhang/works/svg/noisy_stage_v13_multi17/S_d_label_flat
#   2) Verify dataset completeness & basic QA
#   3) Stop GPU placeholder (aa.py on A6000)
#   4) Launch P2-multi-v13 training on A6000 (same init step_330000 & config as P2-multi)
#      while running 4090 watchers on eval/stage2_v13 (GPU 0,1) and eval/real31_2_vt (GPU 3,4)
#   5) Restore aa.py in screen 'gpu' upon exit
set -uo pipefail

REPO="/data/phd23_weiguang_zhang/works/OmniSVG-train"
SVG_GEN_ROOT="/data/phd23_weiguang_zhang/works/svg_generation/phd23_weiguang_zhang_3"
DATA_DIR="/data/phd23_weiguang_zhang/works/svg/noisy_stage_v13_multi17/S_d_label_flat"
ENV_BIN="/data/phd23_weiguang_zhang/conda/CONDA35/envs/omni_test/bin"
export PATH="${ENV_BIN}:${PATH}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONUNBUFFERED=1

TS="${TS:-$(date +%Y%m%d_%H%M%S)}"
PROJECT_NAME="${PROJECT_NAME:-omnisvg_stage2_p2_multi17_v13_${TS}}"
PIPELINE_LOG="${REPO}/logs/pipeline_p2_multi_v13_${TS}.log"
TRAIN_LOG="${REPO}/logs/train_${PROJECT_NAME}.log"
RUN_DIR="${REPO}/output_stage2/${PROJECT_NAME}"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$PIPELINE_LOG"; }

AA_STOPPED=0
WATCH_PIDS=()

restore_aa() {
  if [ "${AA_STOPPED}" -eq 1 ]; then
    log "Restoring aa.py in screen 'gpu'..."
    screen -S gpu -X stuff $'\003' 2>/dev/null || true
    sleep 1
    screen -S gpu -X stuff "cd /data/phd23_weiguang_zhang/works/gpu_scramble && python aa.py\n" 2>/dev/null || true
    AA_STOPPED=0
  fi
}

cleanup() {
  local rc=$?
  log "Pipeline exiting with rc=${rc}"
  restore_aa
  exit "$rc"
}
trap cleanup EXIT INT TERM

cd "$REPO"
mkdir -p logs

log "===== Step 1: 17-font V13 --stage2-only synthesis ====="
if [ "${SKIP_SYNTH:-0}" -eq 1 ] && [ -f "${DATA_DIR}/train_meta.csv" ]; then
  log "SKIP_SYNTH=1 and ${DATA_DIR}/train_meta.csv exists; skipping synthesis."
else
  bash "${SVG_GEN_ROOT}/chained_multifont_v13.sh" 2>&1 | tee "${SVG_GEN_ROOT}/chained_task_multifont_v13.log"
  synth_rc=${PIPESTATUS[0]}
  if [ "$synth_rc" -ne 0 ]; then
    log "ERROR: chained_multifont_v13.sh failed with rc=${synth_rc}"
    exit "$synth_rc"
  fi
fi

log "===== Step 2: QA sanity check on ${DATA_DIR} ====="
TRAIN_ROWS=$(($(wc -l < "${DATA_DIR}/train_meta.csv") - 1))
VAL_ROWS=$(($(wc -l < "${DATA_DIR}/val_meta.csv") - 1))
JSON_CNT=$(find "${DATA_DIR}/json" -maxdepth 1 -name '*.json' | wc -l)
PNG_CNT=$(find "${DATA_DIR}/png" -maxdepth 1 -name '*.png' | wc -l)
SVG_CNT=$(find "${DATA_DIR}/svg" -maxdepth 1 -name '*.svg' | wc -l)
log "QA counts: train_rows=${TRAIN_ROWS} val_rows=${VAL_ROWS} png=${PNG_CNT} svg=${SVG_CNT} json=${JSON_CNT}"
if [ "$TRAIN_ROWS" -lt 60000 ] || [ "$VAL_ROWS" -lt 6000 ] || [ "$JSON_CNT" -lt 65000 ]; then
  log "ERROR: QA check failed (unexpectedly low sample count); aborting before training."
  exit 1
fi

log "===== Step 3: Stop aa.py on A6000 ====="
screen -S gpu -X stuff $'\003' 2>/dev/null || true
AA_STOPPED=1
for _ in $(seq 1 15); do
  used=$(nvidia-smi -i 2 --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -dc '0-9')
  used="${used:-99999}"
  if [ "$used" -lt 1000 ]; then
    break
  fi
  sleep 2
done
used=$(nvidia-smi -i 2 --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -dc '0-9')
if [ "${used:-99999}" -ge 1000 ]; then
  log "aa.py still holding A6000 (${used} MiB); sending SIGTERM to user's aa.py..."
  pkill -u "$(whoami)" -f "python aa.py" 2>/dev/null || true
  sleep 5
fi
used=$(nvidia-smi -i 2 --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -dc '0-9')
log "A6000 memory used before training: ${used:-unknown} MiB"
if [ "${used:-99999}" -ge 2000 ]; then
  log "ERROR: A6000 is still occupied (${used} MiB); aborting training."
  exit 1
fi

log "===== Step 4: Start P2-multi-v13 training & 4090 watchers ====="
mkdir -p "$RUN_DIR"

# Start 4090 watchers in background after waiting for train.py to start
(
  sleep 60
  RUN_DIR="$RUN_DIR" \
    EVAL_GPUS="0 1" \
    TRAIN_GPU=2 \
    TEST_DIR_COMPLETE=./eval/stage2_v13 \
    OUTPUT_TAG=stage2_v13 \
    STATE_DIR="${REPO}/logs/p2v13_state_v13" \
    GPU_MAX_USED_MIB=12000 \
    PRUNE_OPTIMIZER=0 \
    exec bash "${REPO}/scripts/watch_stage2_local_eval.sh"
) >> "${REPO}/logs/watch_p2v13_stage2_v13.log" 2>&1 &
WATCH_PIDS+=($!)

(
  sleep 60
  RUN_DIR="$RUN_DIR" \
    EVAL_GPUS="3 4" \
    TRAIN_GPU=2 \
    TEST_DIR_COMPLETE=./eval/real31_2_vt \
    OUTPUT_TAG=real31_2_vt \
    STATE_DIR="${REPO}/logs/p2v13_state_vt" \
    GPU_MAX_USED_MIB=12000 \
    PRUNE_OPTIMIZER=0 \
    exec bash "${REPO}/scripts/watch_stage2_local_eval.sh"
) >> "${REPO}/logs/watch_p2v13_real31_2_vt.log" 2>&1 &
WATCH_PIDS+=($!)

log "Launched watchers: pids=${WATCH_PIDS[*]}"
log "Launching run2_single.sh: PROJECT_NAME=${PROJECT_NAME} DATA_DIR=${DATA_DIR}"

DATA_DIR="$DATA_DIR" \
  TRAIN_CONFIG_FILE="train_config_cc_a6000_fzcao_v12.yaml" \
  RESUME_CHECKPOINT="/data/phd23_weiguang_zhang/works/svg/step_330000/model.safetensors" \
  PROJECT_NAME="$PROJECT_NAME" \
  bash "${REPO}/run2_single.sh" 2>&1 | tee "$TRAIN_LOG"
train_rc=${PIPESTATUS[0]}

log "P2-multi-v13 training finished with rc=${train_rc} output=${RUN_DIR}"
restore_aa
log "Waiting for 4090 watchers to finish remaining checkpoints..."
for pid in "${WATCH_PIDS[@]}"; do
  wait "$pid" || true
done
log "===== Pipeline complete (train_rc=${train_rc}) ====="
exit "$train_rc"
