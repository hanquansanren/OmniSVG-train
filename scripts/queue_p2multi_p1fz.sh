#!/bin/bash
# Replaces the tail of queue_p1.sh: after P1-multi, train P2-multi, then P1-fz, then restart aa.py.
#   WAIT_PID=<run_single.sh pid of P1-multi> OLD_QUEUE_PID=<SIGSTOPped queue_p1.sh bash pid> \
#     screen -dmS p2m_queue bash scripts/queue_p2multi_p1fz.sh
# The old queue is kept stopped so it cannot start P1-fz; it is killed once P1-multi has exited.

main() {
  local repo
  repo="$(cd "$(dirname "$0")/.." && pwd)"
  cd "$repo" || exit 1
  export PATH=/data/phd23_weiguang_zhang/conda/CONDA35/envs/omni_test/bin:$PATH
  local svg=/data/phd23_weiguang_zhang/works/svg
  local qlog="$repo/logs/queue_p2multi_p1fz.log" project rc
  log() { echo "[$(date '+%F %T')] $*" | tee -a "$qlog"; }

  log "waiting for P1-multi (pid $WAIT_PID) to exit"
  while kill -0 "$WAIT_PID" 2>/dev/null; do
    kill -STOP "$OLD_QUEUE_PID" 2>/dev/null
    sleep 120
  done
  log "P1-multi exited; killing stopped old queue $OLD_QUEUE_PID"
  kill -9 "$OLD_QUEUE_PID" 2>/dev/null
  sleep 60

  project="omnisvg_stage2_p2_multi17_v12_$(date +%Y%m%d_%H%M%S)"
  log "start $project"
  DATA_DIR="$svg/noisy_stage_v12_multi17/S_d_label_flat" TRAIN_CONFIG_FILE=train_config_cc_a6000_fzcao_v12.yaml \
    PROJECT_NAME="$project" bash run2_single.sh > "logs/train_${project}.log" 2>&1
  rc=$?
  log "end $project rc=$rc output=output_stage2/$project"
  sleep 60

  project="omnisvg_p1_fzcao_v12_$(date +%Y%m%d_%H%M%S)"
  log "start $project"
  DATA_DIR="$svg/noisy_stage_v12_FZCaoQBLSJW/stage1_old2new" TRAIN_CONFIG_FILE=train_config_zhuan_a6000_p1_1ep.yaml \
    PROJECT_NAME="$project" bash run_single.sh > "logs/train_${project}.log" 2>&1
  rc=$?
  log "end $project rc=$rc output=output/$project"

  screen -S gpu -X stuff 'python aa.py\n'
  log "queue done; aa.py restarted in screen gpu"
}

main "$@"
exit
