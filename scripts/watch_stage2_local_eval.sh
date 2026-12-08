#!/bin/bash
# 训练在 A6000 上进行时，轮询 output_stage2/<run>/step_*，在空闲 4090 上自动跑 complete 评测。
#
# 用法:
#   RUN_DIR=output_stage2/omnisvg_stage2_4b_a6000_20261109_023516 \
#     screen -dmS s2watch bash --norc -c \
#     "cd /path/OmniSVG-train && bash scripts/watch_stage2_local_eval.sh \
#       >> logs/watch_stage2_local_eval.log 2>&1"
#
# 环境变量:
#   RUN_DIR          训练输出目录（默认：output_stage2 下最新的 omnisvg_stage2_4b_a6000_*）
#   EVAL_GPUS        用于评测的 GPU 列表，默认 0 1 3 4（不含训练卡 TRAIN_GPU）
#   TRAIN_GPU        训练占用 GPU，默认 2
#   TEST_DIR_COMPLETE  默认 ./eval/stage2_real_val
#   OUTPUT_TAG       默认 stage2_real_val
#   POLL_SEC         轮询间隔，默认 45
#   CKPT_SETTLE_SEC  checkpoint 内文件多久未修改才认为写完，默认 120
#   WATCH_UNTIL_TRAIN_END  默认 1：train.py 结束后仍继续扫完待评测项再退出
#   GPU_MAX_USED_MIB 已用显存低于该值才视为空闲，默认 1000
set -u
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"
ENV_BIN=/data/phd23_weiguang_zhang/conda/CONDA35/envs/omni_test/bin
export PATH="$ENV_BIN:$PATH"
unset CONDA_PREFIX
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1

STATE="${STATE_DIR:-$REPO/logs/stage2_eval_state}"
mkdir -p "$STATE" logs

EVAL_GPUS=(${EVAL_GPUS:-0 1 3 4})
TRAIN_GPU="${TRAIN_GPU:-2}"
POLL_SEC="${POLL_SEC:-45}"
CKPT_SETTLE_SEC="${CKPT_SETTLE_SEC:-120}"
TEST_DIR_COMPLETE="${TEST_DIR_COMPLETE:-./eval/stage2_real_val}"
OUTPUT_TAG="${OUTPUT_TAG:-stage2_real_val}"
TASKS="${TASKS:-complete}"
WATCH_UNTIL_TRAIN_END="${WATCH_UNTIL_TRAIN_END:-1}"
PRUNE_OPTIMIZER="${PRUNE_OPTIMIZER:-1}"
# A GPU counts as free below this many MiB in use; another user keeps ~10GB on each 4090.
GPU_MAX_USED_MIB="${GPU_MAX_USED_MIB:-1000}"

_resolve_run_dir() {
  if [ -n "${RUN_DIR:-}" ] && [ -d "$RUN_DIR" ]; then
    echo "$RUN_DIR"
    return
  fi
  local d
  d=$(ls -dt "$REPO"/output_stage2/omnisvg_stage2_4b_a6000_* 2>/dev/null | head -1)
  [ -n "$d" ] && echo "$d"
}

RUN_DIR="$(_resolve_run_dir)"
if [ -z "$RUN_DIR" ] || [ ! -d "$RUN_DIR" ]; then
  echo "Error: 未找到 RUN_DIR（设置 RUN_DIR 或先启动 stage2 训练）" >&2
  exit 1
fi

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

gpu_free() {
  local gpu="$1"
  local used
  used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -dc '0-9')
  [ -n "$used" ] && [ "$used" -lt "$GPU_MAX_USED_MIB" ]
}

ckpt_settled() {
  local ckpt="$1"
  local f busy=0 now age
  [ -f "$ckpt/model.safetensors" ] || return 1
  now=$(date +%s)
  for f in "$ckpt"/*; do
    [ -e "$f" ] || continue
    age=$((now - $(stat -c %Y "$f" 2>/dev/null || echo 0)))
    [ "$age" -lt "$CKPT_SETTLE_SEC" ] && busy=1
  done
  [ "$busy" = 0 ]
}

_weight_eval_root() {
  local ckpt="$1"
  local run_name step_name tag
  run_name="$(basename "$(dirname "$ckpt")")"
  step_name="$(basename "$ckpt")"
  tag="${run_name}_${step_name}"
  echo "$REPO/eval_results/${OUTPUT_TAG}_${tag}"
}

eval_done() {
  local ckpt="$1"
  local root
  root="$(_weight_eval_root "$ckpt")"
  # best_model is overwritten during training; its result only counts if newer than the weights
  [ -f "$root/logs/summary_cand1.txt" ] && [ "$root/logs/summary_cand1.txt" -nt "$ckpt/model.safetensors" ]
}

eval_key() {
  local ckpt="$1"
  echo "$(basename "$RUN_DIR")_$(basename "$ckpt")"
}

training_running() {
  pgrep -u "$USER" -f "accelerate.*train\.py|python.*train\.py" >/dev/null 2>&1
}

prune_optimizer_if_idle() {
  local ckpt="$1"
  [ "$PRUNE_OPTIMIZER" = 1 ] || return 0
  [ -f "$ckpt/optimizer.bin" ] || return 0
  ckpt_settled "$ckpt" || return 0
  rm -f "$ckpt/optimizer.bin" && log "pruned $ckpt/optimizer.bin"
}

launch_eval() {
  local ckpt="$1" gpu="$2" key weight logf out_root
  weight="$ckpt/model.safetensors"
  key="$(eval_key "$ckpt")"
  out_root="$(_weight_eval_root "$ckpt")"
  logf="$REPO/logs/eval_stage2_${OUTPUT_TAG}_${key}.log"
  log "start eval $key on GPU $gpu -> $logf"
  (
    set +e
    CUDA_VISIBLE_DEVICES="$gpu" CONDA_ENV="" TASKS="$TASKS" STAGE=all \
      TEST_DIR_COMPLETE="$TEST_DIR_COMPLETE" OUTPUT_TAG="$OUTPUT_TAG" \
      WEIGHT_MODEL="$weight" bash "$REPO/scripts/eval_run.sh" >"$logf" 2>&1
    rc=$?
  echo "$rc" >"$STATE/eval_${key}.rc"
    rm -f "$STATE/eval_${key}.lock" "$STATE/gpu${gpu}.lock"
    [ "$rc" = 0 ] && touch "$STATE/done_${key}"
  ) &
}

scan_and_submit() {
  local ckpt key gpu launched=0
  for ckpt in "$RUN_DIR"/step_* "$RUN_DIR"/best_model; do
    [ -d "$ckpt" ] || continue
    key="$(eval_key "$ckpt")"
  if eval_done "$ckpt"; then
      [ ! -f "$STATE/done_$key" ] && touch "$STATE/done_$key"
      continue
    fi
    [ -f "$ckpt/model.safetensors" ] || continue
    [ "$(basename "$ckpt")" = best_model ] && training_running && continue
    ckpt_settled "$ckpt" || continue
    prune_optimizer_if_idle "$ckpt"
    [ -e "$STATE/eval_${key}.lock" ] && continue
    if [ "$(basename "$ckpt")" != best_model ] && [ -f "$STATE/eval_${key}.rc" ] \
        && [ "$(cat "$STATE/eval_${key}.rc" 2>/dev/null)" = "0" ]; then
      continue
    fi

    for gpu in "${EVAL_GPUS[@]}"; do
      [ "$gpu" = "$TRAIN_GPU" ] && continue
      [ -e "$STATE/gpu${gpu}.lock" ] && continue
      gpu_free "$gpu" || continue
      touch "$STATE/eval_${key}.lock"
      echo "$key" >"$STATE/gpu${gpu}.lock"
      launch_eval "$ckpt" "$gpu"
      launched=1
      break
    done
    [ "$launched" = 1 ] && break
  done
}

pending_count() {
  local ckpt key n=0
  for ckpt in "$RUN_DIR"/step_* "$RUN_DIR"/best_model; do
    [ -d "$ckpt" ] || continue
    eval_done "$ckpt" && continue
    [ -f "$ckpt/model.safetensors" ] || continue
    [ "$(basename "$ckpt")" = best_model ] && training_running && continue
    key="$(eval_key "$ckpt")"
    [ -e "$STATE/eval_${key}.lock" ] && n=$((n + 1)) && continue
    n=$((n + 1))
  done
  echo "$n"
}

log "watch RUN_DIR=$RUN_DIR EVAL_GPUS=${EVAL_GPUS[*]} TRAIN_GPU=$TRAIN_GPU POLL=${POLL_SEC}s"

while true; do
  scan_and_submit
  train_on=0
  training_running && train_on=1
  pend=$(pending_count)
  if [ "$train_on" = 0 ] && [ "$pend" = 0 ]; then
    log "无待评测 checkpoint，训练已结束，退出"
    break
  fi
  if [ "$train_on" = 0 ] && [ "$WATCH_UNTIL_TRAIN_END" != 1 ] && [ "$pend" = 0 ]; then
    break
  fi
  sleep "$POLL_SEC"
done

log "watch_stage2_local_eval 结束"
