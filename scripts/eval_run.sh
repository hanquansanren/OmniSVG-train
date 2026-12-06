#!/bin/bash
#SBATCH --job-name=svg_eval
#SBATCH --partition=gpu40901t
#SBATCH -N 1
#SBATCH --qos=16gpus
#SBATCH -G 1
#SBATCH --output=logs/eval_%j.out
# OmniSVG 测试集推理 + 指标评测（SSIM / LPIPS / MSE）
#   任务1 img2svg：        eval_task1_1 / eval_task1_2（configs/config_zhuan.yaml；1_1→8192 tok，1_2→2048）
#   任务2 code-complement：./eval/eval_task2   (configs/config_code_complement.yaml)
#
# 用法（在仓库根目录下）:
#   sbatch scripts/eval_run.sh                                  # 集群提交
#   bash   scripts/eval_run.sh                                  # 本地直接运行
#   WEIGHT_MODEL=output_grpo/xxx/step_800/pytorch_model.bin sbatch scripts/eval_run.sh
#   TASKS="complete" STAGE=eval CANDIDATE=best bash scripts/eval_run.sh   # 只重新评测任务2
#   OUTPUT_TAG=real31 TEST_DIR_IMG2SVG=./eval/real31 ...                 # 结果写到 eval_results/<tag>_<weight_tag>/
#   POSTPROCESS=true ...                                                 # 额外评测后处理结果（<pred_dir>_pp/）
#   TASKS=img2svg STAGE=eval POSTPROCESS=true TEST_DIR_IMG2SVG=./eval/real31 \
#     OUTPUT_ROOT=./eval_results/<已有结果目录> bash scripts/eval_run.sh  # 对已推理结果补做后处理+评测
#
# 注意: sbatch 的 --output 目录需事先存在（mkdir -p logs）。
# 测试集生成: bash scripts/prepare_eval_sets.sh [--overwrite]  （扩样本: NUM=600 ...）
# img2svg/complete 若无 test_meta.csv，会退化为使用 png/*.png 文件名作为样本 id（与 eval_svg_tasks.read_ids 一致）。

set -euo pipefail

# ==============================================================================
# 配置（均可通过同名环境变量覆盖）
# ==============================================================================

# 仓库根目录：sbatch 会把脚本拷到 spool 目录，因此优先用提交目录
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}}"
cd "$REPO_ROOT"
if [ ! -f ./inference.py ] || [ ! -f ./metrics/eval_svg_tasks.py ]; then
  echo "Error: $REPO_ROOT 不是 OmniSVG-train 仓库根目录，请在根目录提交或设置 REPO_ROOT" >&2
  exit 1
fi

# 激活 conda 环境：集群上用 module + svg；本机无 module，默认用 omni_test（CONDA_ENV="" 则使用当前环境）
if command -v module >/dev/null 2>&1; then
  module load anaconda3
  source activate "${CONDA_ENV:-svg}"
else
  CONDA_ENV="${CONDA_ENV-omni_test}"
  if [ -n "$CONDA_ENV" ]; then
    set +u
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$CONDA_ENV"
    set -u
  fi
fi

PYTHON="${PYTHON:-python}"
# 评测需要 cairosvg / scikit-image / lpips；若与推理环境不同可单独指定
EVAL_PYTHON="${EVAL_PYTHON:-$PYTHON}"

# 要运行的任务：img2svg / complete，空格分隔
TASKS="${TASKS:-img2svg}"
# all = 推理 + 评测；infer = 只推理；eval = 只评测（复用已有推理结果）
STAGE="${STAGE:-all}"

TEST_DIR_IMG2SVG="${TEST_DIR_IMG2SVG:-./eval/stage1_old2new_real_val}"
TEST_DIR_COMPLETE="${TEST_DIR_COMPLETE:-./eval/eval_task2}"

INFER_CONFIG_IMG2SVG="${INFER_CONFIG_IMG2SVG:-./configs/config_zhuan.yaml}"
INFER_CONFIG_COMPLETE="${INFER_CONFIG_COMPLETE:-./configs/config_code_complement.yaml}"

WEIGHT_MODEL="${WEIGHT_MODEL:-output/omnisvg_4b_20261014_065727/step_15000/model.safetensors}"
# output_grpo/20260928_022117_5000/model.safetensors
# output_stage2/omnisvg_stage2_4b_20260926_031414/step_15000/model.safetensors
# output_grpo/grpo_4b_20260930_224442/step_300/pytorch_model.bin
# output_grpo/grpo_4b_20260930_230539/step_300/pytorch_model.bin
# output_grpo/grpo_4b_20260930_232159/step_300/pytorch_model.bin
# output_grpo/grpo_4b_20261001_002150/step_300/pytorch_model.bin
# img2svg 与 complete 使用不同权重时分别指定，默认都用 WEIGHT_MODEL
WEIGHT_IMG2SVG="${WEIGHT_IMG2SVG:-$WEIGHT_MODEL}"
WEIGHT_COMPLETE="${WEIGHT_COMPLETE:-$WEIGHT_MODEL}"

# 结果根目录，默认按权重路径命名，例如 ./eval_results/grpo_4b_20260928_223915_step_800
_weight_tag() {
  local p="${1%/}"
  case "$p" in
    *.bin|*.safetensors|*.pt|*.pth) p="$(dirname "$p")" ;;
  esac
  echo "$(basename "$(dirname "$p")")_$(basename "$p")"
}
# 可选前缀，避免不同测试集共用同一 checkpoint 时覆盖 eval_results（例: OUTPUT_TAG=real31）
OUTPUT_TAG="${OUTPUT_TAG:-}"
_default_out="./eval_results/$(_weight_tag "$WEIGHT_MODEL")"
if [ -n "$OUTPUT_TAG" ]; then
  _default_out="./eval_results/${OUTPUT_TAG}_$(_weight_tag "$WEIGHT_MODEL")"
fi
OUTPUT_ROOT="${OUTPUT_ROOT:-$_default_out}"

# 推理参数
SAVE_PNG="${SAVE_PNG:-true}"
SAVE_ALL_CANDIDATES="${SAVE_ALL_CANDIDATES:-true}"
NUM_CANDIDATES="${NUM_CANDIDATES:-}"          # 为空则用 inference.py 默认值
SKELETON_COT="${SKELETON_COT:-true}"          # 仅对 code-complement 生效
# 仅对 img2svg 生效。训练时只做 alpha 合成到白底，不做背景替换；
# 对灰色/噪声背景输入开启替换会产生大块灰斑，严重偏离训练分布
REPLACE_BACKGROUND="${REPLACE_BACKGROUND:-false}"
# 仅对 img2svg 生效。greedy 时每张图只生成 1 个候选，NUM_CANDIDATES 无效
GREEDY_IMG2SVG="${GREEDY_IMG2SVG:-true}"
REPETITION_PENALTY_IMG2SVG="${REPETITION_PENALTY_IMG2SVG:-1.05}"
# 追加传给 inference.py 的参数，例如: EXTRA_INFER_ARGS="--temperature 0.3 --verbose"
EXTRA_INFER_ARGS="${EXTRA_INFER_ARGS:-}"

# 评测参数
CANDIDATE="${CANDIDATE:-1}"                   # 1 / 2 / ... / best
BEST_BY="${BEST_BY:-lpips}"                   # CANDIDATE=best 时的挑选指标
MISSING="${MISSING:-fallback}"                # fallback / skip
PRED_SOURCE="${PRED_SOURCE:-overlay}"         # 任务2: overlay / combined
# 任务1 GT：auto 优先读 test_dir/gt200/（由 svg1 或 svg2 预渲染）
GT_SOURCE="${GT_SOURCE:-auto}"
SAVE_VIS="${SAVE_VIS:-true}"
NO_LPIPS="${NO_LPIPS:-false}"
EXTRA_EVAL_ARGS="${EXTRA_EVAL_ARGS:-}"
# true 时额外用 scripts/postprocess_svg.py 清理 SVG（去离群小段/重描截断），写到 <pred_dir>_pp/
# 并同时评测原始与后处理结果。complete 任务只清理 *_completion.svg，残缺部分不动
POSTPROCESS="${POSTPROCESS:-true}"
# 追加传给 postprocess_svg.py 的参数，例如: POSTPROCESS_ARGS="--lookahead 12 --jump 20"
POSTPROCESS_ARGS="${POSTPROCESS_ARGS:-}"

# 基底模型目录：按顺序使用第一个在磁盘上存在的路径
BASE_MODEL_CANDIDATES=(
  "/gpfs/work/int/linhuadong23/weights/qwen25vl3b"
  "/data/phd23_weiguang_zhang/works/svg/qwen25vl3b"
  "/home/bingxing2/home/scx7l3f/weiguang_zhang/project/weights/qwen25vl3b"
  "/gpfs/work/int/weiguangzhang21/weights/qwen25vl3b"
)
if [ -z "${BASE_MODEL:-}" ]; then
  BASE_MODEL=""
  for _p in "${BASE_MODEL_CANDIDATES[@]}"; do
    if [ -e "$_p" ]; then
      BASE_MODEL="$_p"
      break
    fi
  done
  if [ -z "$BASE_MODEL" ] && [ "$STAGE" != "eval" ]; then
    echo "Error: 未找到可用的 BASE_MODEL，已尝试：" >&2
    for _p in "${BASE_MODEL_CANDIDATES[@]}"; do echo "  - $_p" >&2; done
    exit 1
  fi
fi

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export TOKENIZERS_PARALLELISM=false
# CUDA 默认按算力排序，与 nvidia-smi 编号不一致（本机 A6000 会被排到最后）
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

LOG_DIR="$OUTPUT_ROOT/logs"
mkdir -p "$LOG_DIR"

echo "============================================================"
echo "OmniSVG Eval"
echo "============================================================"
echo "Repo:         $REPO_ROOT"
echo "Host:         $(hostname)  Job: ${SLURM_JOB_ID:-local}"
echo "Tasks:        $TASKS   Stage: $STAGE"
echo "Base model:   ${BASE_MODEL:-N/A}"
echo "Weight (1):   $WEIGHT_IMG2SVG"
echo "Weight (2):   $WEIGHT_COMPLETE"
echo "Output root:  $OUTPUT_ROOT"
echo "Candidate:    $CANDIDATE   Missing: $MISSING"
echo "============================================================"

# ==============================================================================
# 推理
# ==============================================================================

_img2svg_max_length() {
  local test_dir="$1"
  if [ -n "${IMG2SVG_MAX_LENGTH:-}" ]; then
    echo "$IMG2SVG_MAX_LENGTH"
    return
  fi
  case "$test_dir" in
    *eval_task1_1*) echo 8192 ;;
    *eval_task1_2*) echo 2048 ;;
    *) echo "" ;;
  esac
}

run_infer() {
  local task="$1" test_dir="$2" pred_dir="$3" weight="$4"
  local infer_task input infer_config max_len
  if [ "$task" = "img2svg" ]; then
    infer_task="image-to-svg"
    input="$test_dir/png"
    infer_config="$INFER_CONFIG_IMG2SVG"
    max_len="$(_img2svg_max_length "$test_dir")"
  else
    infer_task="code-complement"
    input="$test_dir"
    infer_config="$INFER_CONFIG_COMPLETE"
  fi

  local cmd=( "$PYTHON" ./inference.py
    --config "$infer_config"
    --task "$infer_task"
    --input "$input"
    --output "$pred_dir"
    --model-path "$BASE_MODEL"
    --weight-path "$weight"
    --save-svg
  )
  if [ "$task" = "img2svg" ] && [ -n "$max_len" ]; then
    cmd+=( --max-length "$max_len" )
  fi
  if [ "$task" = "img2svg" ] && [ "$REPLACE_BACKGROUND" != "true" ]; then
    cmd+=( --no-replace-background )
  fi
  if [ "$task" = "img2svg" ]; then
    [ "$GREEDY_IMG2SVG" = "true" ] && cmd+=( --greedy )
    [ -n "$REPETITION_PENALTY_IMG2SVG" ] && cmd+=( --repetition-penalty "$REPETITION_PENALTY_IMG2SVG" )
  fi
  [ "$SAVE_PNG" = "true" ] && cmd+=( --save-png )
  [ "$SAVE_ALL_CANDIDATES" = "true" ] && cmd+=( --save-all-candidates )
  [ -n "$NUM_CANDIDATES" ] && cmd+=( --num-candidates "$NUM_CANDIDATES" )
  if [ "$task" = "complete" ]; then
    cmd+=( --use-train-tokenizer )
    [ "$SKELETON_COT" = "true" ] && cmd+=( --skeleton-cot )
  fi
  # shellcheck disable=SC2206
  [ -n "$EXTRA_INFER_ARGS" ] && cmd+=( $EXTRA_INFER_ARGS )

  echo ""
  echo "[infer:$task] ${cmd[*]}"
  "${cmd[@]}" 2>&1 | tee "$LOG_DIR/infer_${task}.log"
}

# ==============================================================================
# 评测
# ==============================================================================

run_eval() {
  local task="$1" test_dir="$2" pred_dir="$3"
  local metrics_dir="$pred_dir/metrics_cand${CANDIDATE}"
  [ "$task" = "complete" ] && metrics_dir="${metrics_dir}_${PRED_SOURCE}"

  local cmd=( "$EVAL_PYTHON" ./metrics/eval_svg_tasks.py "$task"
    --test_dir "$test_dir"
    --pred_dir "$pred_dir"
    --out_dir "$metrics_dir"
    --candidate "$CANDIDATE"
    --best_by "$BEST_BY"
    --missing "$MISSING"
  )
  [ "$task" = "complete" ] && cmd+=( --pred_source "$PRED_SOURCE" )
  [ "$task" = "img2svg" ] && cmd+=( --gt_source "$GT_SOURCE" )
  [ "$SAVE_VIS" = "true" ] && cmd+=( --save_vis )
  [ "$NO_LPIPS" = "true" ] && cmd+=( --no_lpips )
  # shellcheck disable=SC2206
  [ -n "$EXTRA_EVAL_ARGS" ] && cmd+=( $EXTRA_EVAL_ARGS )

  echo ""
  echo "[eval:$task] ${cmd[*]}"
  "${cmd[@]}" 2>&1 | tee "$LOG_DIR/eval_${task}_cand${CANDIDATE}${4:-}.log"
  SUMMARIES+=( "$metrics_dir/${task}_summary.json" )
}

run_postprocess() {
  local task="$1" pred_dir="$2" pp_dir="$3"
  local cmd=( "$EVAL_PYTHON" ./scripts/postprocess_svg.py
    --task "$task"
    --pred_dir "$pred_dir"
    --out_dir "$pp_dir"
  )
  # shellcheck disable=SC2206
  [ -n "$POSTPROCESS_ARGS" ] && cmd+=( $POSTPROCESS_ARGS )

  echo ""
  echo "[postprocess] ${cmd[*]}"
  rm -rf "$pp_dir"
  "${cmd[@]}" 2>&1 | tee "$LOG_DIR/postprocess_${task}.log"
}

run_eval_with_pp() {
  local task="$1" test_dir="$2" pred_dir="$3"
  run_eval "$task" "$test_dir" "$pred_dir"
  if [ "$POSTPROCESS" = "true" ]; then
    run_postprocess "$task" "$pred_dir" "${pred_dir}_pp"
    run_eval "$task" "$test_dir" "${pred_dir}_pp" "_pp"
  fi
}

# test_meta.csv 可选：无则要求 png/ 下至少有一张图（与 metrics/eval_svg_tasks.py read_ids 行为一致）
_require_test_sample_ids() {
  local test_dir="$1" task="$2"
  if [ -f "$test_dir/test_meta.csv" ]; then
    return 0
  fi
  if [ "$task" = "img2svg" ] || [ "$task" = "complete" ]; then
    local png_dir="$test_dir/png"
    if [ ! -d "$png_dir" ]; then
      echo "Error: $test_dir 无 test_meta.csv 且无 png/，无法确定评测样本 id" >&2
      exit 1
    fi
    local _any=0
    shopt -s nullglob
    for _f in "$png_dir"/*.png; do
      _any=1
      break
    done
    shopt -u nullglob
    if [ "$_any" -eq 0 ]; then
      echo "Error: $png_dir 下无 .png（或提供 test_meta.csv）" >&2
      exit 1
    fi
    echo "Note: $test_dir 无 test_meta.csv，将使用 png/*.png 的文件名（去扩展名）作为样本 id"
    return 0
  fi
  echo "Error: $test_dir/test_meta.csv 不存在" >&2
  exit 1
}

SUMMARIES=()
for task in $TASKS; do
  case "$task" in
    img2svg)  test_dir="$TEST_DIR_IMG2SVG";  weight="$WEIGHT_IMG2SVG";  pred_dir="$OUTPUT_ROOT/task1_img2svg" ;;
    complete) test_dir="$TEST_DIR_COMPLETE"; weight="$WEIGHT_COMPLETE"; pred_dir="$OUTPUT_ROOT/task2_complete" ;;
    *) echo "Error: 未知任务 '$task'（可选 img2svg / complete）" >&2; exit 1 ;;
  esac
  if [ ! -f "$test_dir/test_meta.csv" ]; then
    if [ -d "$test_dir/png" ] && compgen -G "$test_dir/png"/*.png > /dev/null 2>&1; then
      echo "Warning: $test_dir/test_meta.csv 不存在；由 png/*.png 自动生成（id,len_pix；len_pix=0）" >&2
      "$PYTHON" - "$test_dir" <<'PY'
import os, csv, sys
root = os.getcwd()
td = sys.argv[1].lstrip("./").rstrip("/")
png_dir = os.path.join(root, td, "png")
ids = sorted(os.path.splitext(f)[0] for f in os.listdir(png_dir) if f.lower().endswith(".png"))
out = os.path.join(root, td, "test_meta.csv")
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["id", "len_pix"])
    w.writeheader()
    for i in ids:
        w.writerow({"id": i, "len_pix": "0"})
print(f"Wrote {len(ids)} rows to {out}", file=sys.stderr)
PY
    else
      echo "Error: $test_dir/test_meta.csv 不存在且无 png/*.png，请先运行 metrics/eval_svg_tasks.py split 或补齐 png/" >&2
      exit 1
    fi
  fi

  case "$STAGE" in
    all)   run_infer "$task" "$test_dir" "$pred_dir" "$weight"; run_eval_with_pp "$task" "$test_dir" "$pred_dir" ;;
    infer) run_infer "$task" "$test_dir" "$pred_dir" "$weight" ;;
    eval)  run_eval_with_pp "$task" "$test_dir" "$pred_dir" ;;
    *) echo "Error: 未知 STAGE '$STAGE'（可选 all / infer / eval）" >&2; exit 1 ;;
  esac
done

# ==============================================================================
# 汇总
# ==============================================================================

if [ "${#SUMMARIES[@]}" -gt 0 ]; then
  echo ""
  "$EVAL_PYTHON" - "${SUMMARIES[@]}" <<'EOF' | tee "$LOG_DIR/summary_cand${CANDIDATE:-1}.txt"
import json, sys
fmt = lambda v: "N/A" if v is None else f"{v:.5f}"
fmt_tok = lambda v: "N/A" if v is None else f"{v:.1f}"
fmt_sec = lambda v: "N/A" if v is None else f"{v:.2f}s"
import os
print("=" * 116)
print(f"{'task':<10}{'pred':<20}{'cand':<6}{'ok/total':<10}{'tok':<8}{'sec/s':<8}"
      f"{'MSE↓':<12}{'SSIM↑':<12}{'LPIPS↓':<12}")
print("-" * 116)
for path in sys.argv[1:]:
    s = json.load(open(path))
    pred = os.path.basename(os.path.normpath(s.get('pred_dir', '')))
    print(f"{s['task']:<10}{pred:<20}{str(s['candidate']):<6}{str(s['num_ok']) + '/' + str(s['num_samples']):<10}"
          f"{fmt_tok(s.get('avg_output_tokens')):<8}{fmt_sec(s.get('avg_elapsed_sec')):<8}"
          f"{fmt(s['mse']):<12}{fmt(s['ssim']):<12}{fmt(s['lpips']):<12}")
print("=" * 116)
EOF
fi
