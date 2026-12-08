#!/bin/bash
# Round 2 P1 queue on the A6000: wait for the P2a screen to exit (it restarts aa.py in screen `gpu`),
# stop aa.py, train P1-multi then P1-fz from the run_single.sh default start (OmniSVG1.1_4B),
# then restart aa.py.
#   screen -dmS p1_queue bash scripts/queue_p1.sh
# Progress goes to logs/queue_p1.log; each run logs to logs/train_<project>.log.

main() {
  local repo
  repo="$(cd "$(dirname "$0")/.." && pwd)"
  cd "$repo" || exit 1
  export PATH=/data/phd23_weiguang_zhang/conda/CONDA35/envs/omni_test/bin:$PATH

  local wait_screen="${WAIT_SCREEN:-p2a}"
  local config="${TRAIN_CONFIG_FILE:-train_config_zhuan_a6000_p1_1ep.yaml}"
  local svg=/data/phd23_weiguang_zhang/works/svg
  local -a names=(p1_multi17_v12 p1_fzcao_v12)
  local -a dirs=("$svg/noisy_stage_v12_multi17/stage1_old2new"
                 "$svg/noisy_stage_v12_FZCaoQBLSJW/stage1_old2new")
  local qlog="$repo/logs/queue_p1.log"
  log() { echo "[$(date '+%F %T')] $*" | tee -a "$qlog"; }

  a6000_used_mib() {
    nvidia-smi --query-gpu=name,memory.used --format=csv,noheader,nounits \
      | awk -F', ' 'index($1, "RTX A6000") {print $2; exit}'
  }

  log "queue start; waiting for screen '$wait_screen' to exit"
  while screen -ls | grep -qE "[0-9]+\.${wait_screen}[[:space:]]"; do sleep 120; done
  log "screen '$wait_screen' gone"

  # The P2a screen sends `python aa.py` to screen gpu on exit; give it time to start before stopping it.
  sleep 180
  local i
  for i in $(seq 1 10); do
    screen -S gpu -X stuff $'\003'
    sleep 30
    [ "$(a6000_used_mib)" -lt 2000 ] && break
  done
  if [ "$(a6000_used_mib)" -ge 2000 ]; then
    log "A6000 still has $(a6000_used_mib) MiB in use after stopping aa.py; abort"
    exit 1
  fi
  log "aa.py stopped, A6000 used $(a6000_used_mib) MiB"

  local k project rc
  for k in "${!names[@]}"; do
    if [ ! -f "${dirs[$k]}/train_meta.csv" ]; then
      log "skip ${names[$k]}: ${dirs[$k]}/train_meta.csv missing"
      continue
    fi
    project="omnisvg_${names[$k]}_$(date +%Y%m%d_%H%M%S)"
    log "start $project DATA_DIR=${dirs[$k]} config=$config"
    DATA_DIR="${dirs[$k]}" TRAIN_CONFIG_FILE="$config" PROJECT_NAME="$project" \
      bash run_single.sh > "logs/train_${project}.log" 2>&1
    rc=$?
    log "end $project rc=$rc output=output/$project"
    sleep 60
  done

  screen -S gpu -X stuff 'python aa.py\n'
  log "queue done; aa.py restarted in screen gpu"
}

main "$@"
exit
