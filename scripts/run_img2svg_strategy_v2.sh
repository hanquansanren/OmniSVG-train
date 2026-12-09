#!/bin/bash
# Enhanced img2svg inference strategy runner (Round 2 Section 4):
#   greedy + N sampled candidates (TEMP, TOP_P, TOP_K, RP)
#   -> geometric post-process (postprocess_svg.py)
#   -> IoU selection with optional truncation-exclusion rule (select_by_input_iou.py)
#   -> input-guided clean-up (postprocess_iou.py)
#   -> full metrics (MSE/SSIM/LPIPS + ink IoU vs gt200 + chosen truncation count).
#
# Usage:
#   GPU=0 WEIGHT=output/.../step_14000/model.safetensors SET=real31 \
#     N=8 TEMP=0.5 TOP_P=0.88 TOP_K=50 RP=1.05 TAG_SUFFIX=b1_t0.5 \
#     REF_DIR=eval/real31_bin/png bash scripts/run_img2svg_strategy_v2.sh
set -euo pipefail

cd /data/phd23_weiguang_zhang/works/OmniSVG-train
export PATH=/data/phd23_weiguang_zhang/conda/CONDA35/envs/omni_test/bin:$PATH
export CONDA_ENV="" CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1

GPU="${GPU:-0}"
WEIGHT="${WEIGHT:?set WEIGHT=<model.safetensors>}"
SET="${SET:-real31}"
N="${N:-8}"
TEMP="${TEMP:-0.5}"
TOP_P="${TOP_P:-0.88}"
TOP_K="${TOP_K:-50}"
RP="${RP:-1.05}"
TAG_SUFFIX="${TAG_SUFFIX:-samp${N}_t${TEMP}_p${TOP_P}_k${TOP_K}_rp${RP}}"
REF_DIR="${REF_DIR:-eval/real31_bin/png}"
TRUNC_THRESHOLD="${TRUNC_THRESHOLD:-2040}"

p="$(dirname "$WEIGHT")"
WTAG="$(basename "$(dirname "$p")")_$(basename "$p")"
GREEDY="eval_results/${SET}_${WTAG}"
SAMP="eval_results/${SET}_${TAG_SUFFIX}_${WTAG}"

echo "=== STRATEGY v2: SET=$SET TAG_SUFFIX=$TAG_SUFFIX WTAG=$WTAG GPU=$GPU ==="
echo "    N=$N TEMP=$TEMP TOP_P=$TOP_P TOP_K=$TOP_K RP=$RP REF_DIR=$REF_DIR TRUNC=$TRUNC_THRESHOLD"

if [ ! -f "$GREEDY/task1_img2svg_pp/metrics_cand1/img2svg_summary.json" ]; then
  echo "== [1/4] greedy ($GREEDY)"
  CUDA_VISIBLE_DEVICES="$GPU" OUTPUT_TAG="$SET" TEST_DIR_IMG2SVG="./eval/$SET" WEIGHT_MODEL="$WEIGHT" \
    bash scripts/eval_run.sh
fi
if [ ! -f "$GREEDY/task1_img2svg_pp/metrics_cand1/aux_summary.json" ]; then
  python scripts/img2svg_aux_metrics.py --test_dir "./eval/$SET" --pred_dir "$GREEDY/task1_img2svg_pp"
fi

if [ ! -f "$SAMP/task1_img2svg/inference_stats.json" ] || [ ! -d "$SAMP/task1_img2svg_pp" ]; then
  echo "== [2/4] sampling N=$N ($SAMP)"
  CUDA_VISIBLE_DEVICES="$GPU" OUTPUT_TAG="${SET}_${TAG_SUFFIX}" TEST_DIR_IMG2SVG="./eval/$SET" \
    WEIGHT_MODEL="$WEIGHT" GREEDY_IMG2SVG=false NUM_CANDIDATES="$N" \
    REPETITION_PENALTY_IMG2SVG="$RP" \
    EXTRA_INFER_ARGS="--temperature $TEMP --top-p $TOP_P --top-k $TOP_K" \
    bash scripts/eval_run.sh
fi
[ -d "$SAMP/task1_img2svg_pp" ] || { echo "missing $SAMP/task1_img2svg_pp"; exit 1; }

echo "== [3/4] selection & input-guided clean-up (ref=$REF_DIR)"
rm -rf "$SAMP/strategy_sel_notrunc" "$SAMP/strategy_sel" "$SAMP/strategy_final_notrunc" "$SAMP/strategy_final"

python scripts/select_by_input_iou.py \
  --pred_dir "$SAMP/task1_img2svg_pp" \
  --extra_dir "$GREEDY/task1_img2svg_pp" \
  --stats_json "$SAMP/task1_img2svg/inference_stats.json" \
  --extra_stats_json "$GREEDY/task1_img2svg/inference_stats.json" \
  --trunc_threshold 0 \
  --input_dir "$REF_DIR" \
  --out_dir "$SAMP/strategy_sel_notrunc"

python scripts/select_by_input_iou.py \
  --pred_dir "$SAMP/task1_img2svg_pp" \
  --extra_dir "$GREEDY/task1_img2svg_pp" \
  --stats_json "$SAMP/task1_img2svg/inference_stats.json" \
  --extra_stats_json "$GREEDY/task1_img2svg/inference_stats.json" \
  --trunc_threshold "$TRUNC_THRESHOLD" \
  --input_dir "$REF_DIR" \
  --out_dir "$SAMP/strategy_sel"

python scripts/postprocess_iou.py --pred_dir "$SAMP/strategy_sel_notrunc" --input_dir "$REF_DIR" \
  --out_dir "$SAMP/strategy_final_notrunc" --workers 16
python scripts/postprocess_iou.py --pred_dir "$SAMP/strategy_sel" --input_dir "$REF_DIR" \
  --out_dir "$SAMP/strategy_final" --workers 16

echo "== [4/4] evaluate all variants"
for d in strategy_sel_notrunc strategy_sel strategy_final_notrunc strategy_final; do
  CUDA_VISIBLE_DEVICES="$GPU" python ./metrics/eval_svg_tasks.py img2svg --test_dir "./eval/$SET" \
    --pred_dir "$SAMP/$d" --out_dir "$SAMP/$d/metrics_cand1" --candidate 1 --missing fallback --save_vis \
    > "$SAMP/$d/eval.log" 2>&1
  python scripts/img2svg_aux_metrics.py --test_dir "./eval/$SET" --pred_dir "$SAMP/$d" \
    >> "$SAMP/$d/eval.log" 2>&1
done

printf "ref_dir=%s\ntemp=%s\ntop_p=%s\ntop_k=%s\nrp=%s\ntrunc_threshold=%s\n" \
  "$REF_DIR" "$TEMP" "$TOP_P" "$TOP_K" "$RP" "$TRUNC_THRESHOLD" > "$SAMP/strategy_final/meta.txt"

python - "$GREEDY" "$SAMP" <<'EOF'
import csv, json, sys
from pathlib import Path

g, s = Path(sys.argv[1]), Path(sys.argv[2])
rows = [
    ("greedy", g / "task1_img2svg_pp", None),
    ("sel (no trunc filter)", s / "strategy_sel_notrunc", s / "strategy_sel_notrunc/selection.csv"),
    ("sel (trunc filter)", s / "strategy_sel", s / "strategy_sel/selection.csv"),
    ("final (no trunc filter)", s / "strategy_final_notrunc", s / "strategy_sel_notrunc/selection.csv"),
    ("final (trunc filter)", s / "strategy_final", s / "strategy_sel/selection.csv"),
]
print("-" * 104)
print(f"{'stage':25s} {'ok':>6s} {'MSE':>8s} {'SSIM':>8s} {'LPIPS':>8s} {'IoU':>7s} {'<0.7':>5s} {'trunc':>6s}")
print("-" * 104)
for name, p, sel_csv in rows:
    m = json.loads((p / "metrics_cand1/img2svg_summary.json").read_text())
    a = json.loads((p / "metrics_cand1/aux_summary.json").read_text())
    trunc = a.get("num_truncated")
    if sel_csv and sel_csv.exists():
        srows = list(csv.DictReader(open(sel_csv)))
        trunc = sum(1 for r in srows if r.get("chosen_truncated") == "1")
    print(f"{name:25s} {m['num_ok']:2d}/{m['num_samples']:<3d} {m['mse']:8.5f} {m['ssim']:8.5f} "
          f"{m['lpips']:8.5f} {a['mean_ink_iou']:7.4f} {a['num_ink_iou_below_0.7']:5d} {str(trunc):>6s}")
print("-" * 104)
EOF
echo "STRATEGY_V2_DONE: $SAMP"
