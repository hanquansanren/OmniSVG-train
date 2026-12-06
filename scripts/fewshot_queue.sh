#!/usr/bin/env bash
# few-shot 补全实验排队：在 A6000 上依次训练计划文件里的 run，每个 run 启动两个 4090 评测 watcher
# （real31_2_vt / real31_2），全部训练结束后在 screen gpu 里重新挂上占卡脚本，等评测结束后生成汇总。
#
# 计划文件每行 "名称|数据目录|配置文件名"，每轮重新读取，跳过已完成的名称，因此可在运行中追加/修改。
# 用法: bash scripts/fewshot_queue.sh   （放在 screen 里）
# 环境变量:
#   PLAN_FILE    计划文件，默认 logs/fewshot_queue_plan.txt
#   WAIT_PATTERN 开始前等待结束的训练进程匹配串（pgrep -f），默认空
#   HOLD_GPU_CMD 全部训练结束后发送到 screen gpu 的命令，默认 "python aa.py"；设为空则不发送

set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

PLAN_FILE="${PLAN_FILE:-logs/fewshot_queue_plan.txt}"
WAIT_PATTERN="${WAIT_PATTERN:-}"
HOLD_GPU_CMD="${HOLD_GPU_CMD-python aa.py}"
DONE_FILE="logs/fewshot_queue_done.txt"
RUNS_FILE="logs/fewshot_queue_runs.tsv"
LOG="logs/fewshot_queue.log"
TRAIN_GPU=2
touch "$DONE_FILE" "$RUNS_FILE"

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

next_item() {
  local line name
  while IFS= read -r line; do
    line="${line%%#*}"
    [ -z "${line// /}" ] && continue
    name="${line%%|*}"
    grep -qx "$name" "$DONE_FILE" || { echo "$line"; return 0; }
  done <"$PLAN_FILE"
  return 1
}

start_watchers() {
  local run_dir="$1" name="$2" tag gpus
  for tag in real31_2_vt real31_2; do
    [ "$tag" = real31_2_vt ] && gpus="0 1" || gpus="3 4"
    nohup env RUN_DIR="$run_dir" EVAL_GPUS="$gpus" TRAIN_GPU="$TRAIN_GPU" \
      TEST_DIR_COMPLETE="eval/$tag" OUTPUT_TAG="$tag" STATE_DIR="logs/stage2_eval_state_${name}_${tag}" \
      bash scripts/watch_stage2_local_eval.sh >"logs/watch_stage2_${name}_${tag}.log" 2>&1 &
    echo $! >>logs/fewshot_queue_watchers.pid
  done
}

if [ -n "$WAIT_PATTERN" ]; then
  log "等待已有训练结束: $WAIT_PATTERN"
  while pgrep -u "$USER" -f "$WAIT_PATTERN" >/dev/null; do sleep 60; done
fi

while item="$(next_item)"; do
  IFS='|' read -r name data_dir config <<<"$item"
  ts="$(date +%Y%m%d_%H%M%S)"
  project="omnisvg_stage2${name}_4b_a6000_${ts}"
  run_dir="output_stage2/${project}"
  log "开始训练 $name: data=$data_dir config=$config -> $run_dir"
  (
    sleep 240
    start_watchers "$run_dir" "$name"
  ) &
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$TRAIN_GPU" DATA_DIR="$data_dir" \
    TRAIN_CONFIG_FILE="$config" PROJECT_NAME="$project" \
    bash run2_single.sh >"logs/train_stage2_${name}_a6000_${ts}.log" 2>&1
  rc=$?
  wait
  log "训练结束 $name rc=$rc"
  echo "$name" >>"$DONE_FILE"
  printf '%s\t%s\t%s\t%s\n' "$name" "$run_dir" "$data_dir" "$rc" >>"$RUNS_FILE"
done

log "计划内训练全部结束"
if [ -n "$HOLD_GPU_CMD" ] && screen -ls | grep -q "\.gpu\b"; then
  screen -S gpu -X stuff "${HOLD_GPU_CMD}$(printf '\r')"
  log "已在 screen gpu 中发送: $HOLD_GPU_CMD"
fi

log "等待评测 watcher 结束"
while read -r pid; do
  while kill -0 "$pid" 2>/dev/null; do sleep 60; done
done <logs/fewshot_queue_watchers.pid
log "评测全部结束，生成汇总"
python scripts/fewshot_report.py >>"$LOG" 2>&1
log "汇总: logs/fewshot_summary.md"
