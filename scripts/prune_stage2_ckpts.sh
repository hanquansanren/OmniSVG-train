#!/usr/bin/env bash
# 后台磁盘守护（few-shot 排队期间用）：
#   1. 删除 output_stage2/$RUN_GLOB/* 下写完超过 5 分钟的 optimizer.bin（这些 run 不会断点续训）；
#   2. /data 剩余空间低于 MIN_FREE_GB 时，删除最早的、real31_2 与 real31_2_vt 都已评测完的 step_* 目录
#      （保留 best_model、v10_4shot 的 step_600/800、预训练 run 的全部 checkpoint）。
# 用法: bash scripts/prune_stage2_ckpts.sh   （放在 screen 里）

set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
MIN_FREE_GB="${MIN_FREE_GB:-50}"
RUN_GLOB="${RUN_GLOB:-omnisvg_stage2v1[01]*}"
LOG="logs/prune_stage2_ckpts.log"
log() { echo "[$(date '+%F %T')] $*" >>"$LOG"; }

evaluated() {
  local ckpt="$1" run key tag
  run="$(basename "$(dirname "$ckpt")")"
  key="$(basename "$ckpt")"
  for tag in real31_2 real31_2_vt; do
    ls eval_results/"${tag}_${run}_${key}"/task2_complete/metrics_cand1_overlay/complete_summary.json >/dev/null 2>&1 || return 1
  done
}

while true; do
  find output_stage2 -path "output_stage2/$RUN_GLOB" -name optimizer.bin -mmin +5 2>/dev/null | while read -r f; do
    rm -f "$f" && log "rm $f"
  done
  free_gb=$(df -BG --output=avail /data | tail -1 | tr -dc '0-9')
  if [ "$free_gb" -lt "$MIN_FREE_GB" ]; then
    for ckpt in $(ls -dtr output_stage2/$RUN_GLOB/step_* 2>/dev/null); do
      case "$ckpt" in
        *v10_4shot*/step_600|*v10_4shot*/step_800|*v10font_pre*) continue ;;
      esac
      evaluated "$ckpt" || continue
      rm -rf "$ckpt" && log "free=${free_gb}G rm $ckpt"
      break
    done
  fi
  sleep 180
done
