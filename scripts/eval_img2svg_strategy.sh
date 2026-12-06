#!/bin/bash
# Fixed img2svg inference strategy:
#   greedy + N sampled candidates (temperature TEMP) -> geometric post-process (postprocess_svg.py)
#   -> pick the candidate with the highest ink IoU against the reference image
#   -> input-guided clean-up (postprocess_iou.py) -> metrics.
# The reference defaults to the model input itself (<SET>/png), so no GT is used anywhere.
#
#   GPU=0 WEIGHT=output/<run>/step_N/model.safetensors [SET=real31_bin_synthlike] [N=8] [TEMP=0.5] \
#     [REF_DIR=eval/real31_bin/png] bash scripts/eval_img2svg_strategy.sh
#
# Results (weighttag = <run>_<step>, as in eval_run.sh):
#   eval_results/<SET>_<weighttag>/task1_img2svg_pp/metrics_cand1          greedy baseline
#   eval_results/<SET>_samp<N>_t<TEMP>_<weighttag>/strategy_sel/metrics_cand1    + sampling + IoU select
#   eval_results/<SET>_samp<N>_t<TEMP>_<weighttag>/strategy_final/metrics_cand1  + input-guided clean-up (final)
set -u
cd /data/phd23_weiguang_zhang/works/OmniSVG-train
export PATH=/data/phd23_weiguang_zhang/conda/CONDA35/envs/omni_test/bin:$PATH
export CONDA_ENV="" CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1

GPU="${GPU:-0}"
WEIGHT="${WEIGHT:?set WEIGHT=<model.safetensors>}"
SET="${SET:-real31_bin_synthlike}"
N="${N:-8}"
TEMP="${TEMP:-0.5}"
REF_DIR="${REF_DIR:-eval/$SET/png}"

p="$(dirname "$WEIGHT")"
TAG="$(basename "$(dirname "$p")")_$(basename "$p")"
GREEDY="eval_results/${SET}_${TAG}"
SAMP="eval_results/${SET}_samp${N}_t${TEMP}_${TAG}"

if [ ! -f "$GREEDY/task1_img2svg_pp/metrics_cand1/img2svg_summary.json" ]; then
  echo "== greedy ($GREEDY)"
  CUDA_VISIBLE_DEVICES="$GPU" OUTPUT_TAG="$SET" TEST_DIR_IMG2SVG="./eval/$SET" WEIGHT_MODEL="$WEIGHT" \
    bash scripts/eval_run.sh
fi

if [ ! -d "$SAMP/task1_img2svg_pp" ]; then
  echo "== sampling N=$N T=$TEMP ($SAMP)"
  CUDA_VISIBLE_DEVICES="$GPU" OUTPUT_TAG="${SET}_samp${N}_t${TEMP}" TEST_DIR_IMG2SVG="./eval/$SET" \
    WEIGHT_MODEL="$WEIGHT" GREEDY_IMG2SVG=false NUM_CANDIDATES="$N" EXTRA_INFER_ARGS="--temperature $TEMP" \
    bash scripts/eval_run.sh
fi
[ -d "$SAMP/task1_img2svg_pp" ] || { echo "missing $SAMP/task1_img2svg_pp"; exit 1; }

echo "== IoU selection (ref $REF_DIR)"
rm -rf "$SAMP/strategy_sel" "$SAMP/strategy_final"
python scripts/select_by_input_iou.py --pred_dir "$SAMP/task1_img2svg_pp" --extra_dir "$GREEDY/task1_img2svg_pp" \
  --input_dir "$REF_DIR" --out_dir "$SAMP/strategy_sel"
python scripts/postprocess_iou.py --pred_dir "$SAMP/strategy_sel" --input_dir "$REF_DIR" \
  --out_dir "$SAMP/strategy_final"

for d in strategy_sel strategy_final; do
  python ./metrics/eval_svg_tasks.py img2svg --test_dir "./eval/$SET" --pred_dir "$SAMP/$d" \
    --out_dir "$SAMP/$d/metrics_cand1" --candidate 1 --missing fallback --save_vis > "$SAMP/$d/eval.log" 2>&1
done
echo "ref_dir=$REF_DIR" > "$SAMP/strategy_final/ref_dir.txt"
python - "$GREEDY" "$SAMP" <<'EOF'
import json, sys
g, s = sys.argv[1:]
for name, p in [("greedy", f"{g}/task1_img2svg_pp"), ("+ sample & IoU select", f"{s}/strategy_sel"),
                ("+ input-guided clean-up", f"{s}/strategy_final")]:
    m = json.load(open(f"{p}/metrics_cand1/img2svg_summary.json"))
    print(f"{name:26s} MSE {m['mse']:.4f}  SSIM {m['ssim']:.4f}  LPIPS {m['lpips']:.4f}  ok {m['num_ok']}/{m['num_samples']}")
EOF
echo STRATEGY_DONE
