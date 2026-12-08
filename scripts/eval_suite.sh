#!/bin/bash
# Run stage-1 img2svg eval on multiple test sets (parallel GPUs), aux metrics, append JSONL.
#
# Usage (repo root):
#   WEIGHT=output/.../step_14000/model.safetensors bash scripts/eval_suite.sh
#   WEIGHT=... GPUS="0 3" SETS="real31" bash scripts/eval_suite.sh
#
# Each line in logs/eval_suite_results.jsonl:
#   weight, set, num_ok, mse, ssim, lpips (from img2svg_summary.json) + aux fields

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$REPO_ROOT"

export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export PATH="/data/phd23_weiguang_zhang/conda/CONDA35/envs/omni_test/bin:$PATH"

WEIGHT="${WEIGHT:?Set WEIGHT to stage-1 model.safetensors path}"
GPUS="${GPUS:-0 1 3}"
SETS="${SETS:-real31 stage1_old2new_v12 stage1_o2n_fzcao_v12val}"
CONDA_ENV="${CONDA_ENV:-}"
JSONL="${JSONL:-logs/eval_suite_results.jsonl}"
PYTHON="${PYTHON:-/data/phd23_weiguang_zhang/conda/CONDA35/envs/omni_test/bin/python}"

_weight_tag() {
  local p="${1%/}"
  case "$p" in
    *.bin|*.safetensors|*.pt|*.pth) p="$(dirname "$p")" ;;
  esac
  echo "$(basename "$(dirname "$p")")_$(basename "$p")"
}

WT="$(_weight_tag "$WEIGHT")"
mkdir -p logs

read -r -a GPU_ARR <<< "$GPUS"
read -r -a SET_ARR <<< "$SETS"

echo "eval_suite: weight_tag=$WT sets=${SET_ARR[*]} gpus=${GPU_ARR[*]}"

run_one() {
  local set="$1" gpu="$2"
  local out_root="./eval_results/${set}_${WT}"
  local pp_dir="${out_root}/task1_img2svg_pp"
  echo "[GPU $gpu] SET=$set -> $out_root"
  CUDA_VISIBLE_DEVICES="$gpu" \
    TASKS=img2svg TEST_DIR_IMG2SVG="./eval/${set}" OUTPUT_TAG="$set" \
    WEIGHT_MODEL="$WEIGHT" CONDA_ENV="$CONDA_ENV" \
    bash scripts/eval_run.sh

  "$PYTHON" scripts/img2svg_aux_metrics.py \
    --test_dir "./eval/${set}" \
    --pred_dir "$pp_dir"

  SUM="$pp_dir/metrics_cand1/img2svg_summary.json"
  AUX="$pp_dir/metrics_cand1/aux_summary.json"
  if [ ! -f "$SUM" ]; then
    echo "Warning: missing $SUM" >&2
    return 1
  fi
  export _ESUM="$SUM" _EAUX="$AUX" _EWT="$WEIGHT" _EWTAG="$WT" _ESET="$set" _EJSONL="$JSONL"
  "$PYTHON" <<'PY'
import json, os
summ = json.load(open(os.environ["_ESUM"]))
aux = {}
ap = os.environ["_EAUX"]
if os.path.isfile(ap):
    aux = json.load(open(ap))
line = {
    "weight": os.environ["_EWT"],
    "set": os.environ["_ESET"],
    "weight_tag": os.environ["_EWTAG"],
    "num_ok": summ.get("num_ok"),
    "num_samples": summ.get("num_samples"),
    "mse": summ.get("mse"),
    "ssim": summ.get("ssim"),
    "lpips": summ.get("lpips"),
    "avg_output_tokens": summ.get("avg_output_tokens"),
    "mean_ink_iou": aux.get("mean_ink_iou"),
    "num_ink_iou_below_0.7": aux.get("num_ink_iou_below_0.7"),
    "num_truncated": aux.get("num_truncated"),
    "mean_token_ratio": aux.get("mean_token_ratio"),
    "pred_dir": summ.get("pred_dir"),
}
with open(os.environ["_EJSONL"], "a", encoding="utf-8") as f:
    f.write(json.dumps(line, ensure_ascii=False) + "\n")
print("Appended:", line)
PY
}

# At most one of our eval processes per GPU (another user shares the 4090s): sets assigned to
# the same GPU run one after another.
pids=()
for g in "${!GPU_ARR[@]}"; do
  (
    rc=0
    for s in "${!SET_ARR[@]}"; do
      [ $((s % ${#GPU_ARR[@]})) -eq "$g" ] || continue
      run_one "${SET_ARR[$s]}" "${GPU_ARR[$g]}" || rc=1
    done
    exit "$rc"
  ) &
  pids+=($!)
done

fail=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    fail=1
  fi
done

if [ "$fail" -ne 0 ]; then
  echo "eval_suite: one or more jobs failed" >&2
  exit 1
fi
echo "Done. Results: $JSONL"