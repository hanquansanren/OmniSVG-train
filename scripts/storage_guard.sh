#!/bin/bash
# When free space on /data drops below MIN_FREE_GB, delete optimizer states (never model weights)
# from the runs in PRIORITY order, one checkpoint at a time, until free space is back above MIN_FREE_GB.
#   screen -dmS storage_guard bash scripts/storage_guard.sh
# Deletions are appended to logs/storage_cleanup.log.

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO" || exit 1
MIN_FREE_GB="${MIN_FREE_GB:-100}"
POLL_SEC="${POLL_SEC:-600}"
LOG="$REPO/logs/storage_cleanup.log"

# The last entry keeps its newest step (step_30000) so that run can still be resumed exactly.
PRIORITY=(
  "output_stage2/omnisvg_stage2_p2_multi17_v12_20261209_185054"
  "output/omnisvg_p1_fzcao_v12_20261210_101805"
  "output_stage2/omnisvg_stage2_p2a_fzcao_v12_20261208_021013"
  "output/omnisvg_p1_multi17_v12_20261209_021710"
  "output_stage2/omnisvg_4b_20260707_063451"
  "output_stage2/omnisvg_stage2_4b_20260925_221047"
  "output_stage2/omnisvg_4b_20260708_091120"
  "output/omnisvg_4b_a6000_20261123_004036"
)
KEEP=("output/omnisvg_4b_a6000_20261123_004036/step_30000")

free_gb() { df -BG --output=avail /data | tail -1 | tr -dc '0-9'; }

next_target() {
  local run ckpt opt k skip
  for run in "${PRIORITY[@]}"; do
    for ckpt in "$run"/step_* "$run"/best_model; do
      [ -d "$ckpt" ] || continue
      skip=0
      for k in "${KEEP[@]}"; do [ "$ckpt" = "$k" ] && skip=1; done
      [ "$skip" = 1 ] && continue
      for opt in "$ckpt"/optimizer.bin "$ckpt"/optimizer_0; do
        [ -e "$opt" ] && { echo "$opt"; return 0; }
      done
    done
  done
  return 1
}

while true; do
  while [ "$(free_gb)" -lt "$MIN_FREE_GB" ]; do
    target="$(next_target)" || { echo "$(date '+%F %T') free $(free_gb)G < ${MIN_FREE_GB}G but nothing left to prune" >> "$LOG"; break; }
    size="$(du -sb "$target" | cut -f1)"
    rm -rf -- "$target"
    echo "$(date '+%F %T') guard rm $size $target (free now $(free_gb)G)" >> "$LOG"
  done
  sleep "$POLL_SEC"
done
