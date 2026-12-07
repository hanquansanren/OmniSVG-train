#!/bin/bash
# run2_single.sh - OmniSVG Stage 2 (code-complement) training script (single A6000)
# Single-GPU counterpart of run2_multi2.sh, adapted the same way as run_single.sh from run_multi2.sh.
# Hyperparameters live in configs/train_config_cc_a6000.yaml.
#
#   bash run2_single.sh
#   TRAIN_CONFIG_FILE=<cfg>.yaml RESUME_CHECKPOINT=<ckpt> DATA_DIR=<dir> bash run2_single.sh

set -e

_RUN_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${_RUN_ROOT}"
# shellcheck source=scripts/lib/resolve_train_config.sh
source "${_RUN_ROOT}/scripts/lib/resolve_train_config.sh"

# ==============================================================================
# Configuration - MODIFY THESE SETTINGS
# ==============================================================================

# Model Configuration
# Options: "4B" (Qwen2.5-VL-3B based) or "8B" (Qwen2.5-VL-7B based)
MODEL_SIZE="4B"

# Enable Flash Attention 2 for faster training (recommended)
USE_FLASH_ATTN="true"

# "true" disables torch.compile (see run2_multi2.sh for details)
DISABLE_TORCH_COMPILE="true"

# Number of GPUs to use
NUM_GPUS=1

# The machine mixes RTX 4090 (24GB) and one RTX A6000 (48GB); only the A6000 fits.
# Pass CUDA_VISIBLE_DEVICES explicitly to override (indices follow nvidia-smi).
# CUDA's default FASTEST_FIRST order lists the A6000 last, unlike nvidia-smi.
export CUDA_DEVICE_ORDER=PCI_BUS_ID
TARGET_GPU_NAME="RTX A6000"
if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
    _gpu_idx="$(nvidia-smi --query-gpu=index,name --format=csv,noheader \
        | awk -F', ' -v n="${TARGET_GPU_NAME}" 'index($2, n) {print $1; exit}')"
    if [ -z "${_gpu_idx}" ]; then
        echo "Error: 未找到 ${TARGET_GPU_NAME}，请手动设置 CUDA_VISIBLE_DEVICES" >&2
        exit 1
    fi
    export CUDA_VISIBLE_DEVICES="${_gpu_idx}"
fi

# Batch size per GPU
BATCH_SIZE=1

# Maximum SVG sequence length (output)
MAX_SEQ_LENGTH=2048

# Stage 2 task switch
CODE_COMPLEMENT_TASK="true"

# Enable skeleton chain-of-thought: predict skeleton path before each replacement
SKELETON_COT="true"

# Data directory (should contain: train_meta.csv, val_meta.csv, svg/, png/, json/)
_LOCAL_DATA_ROOT="/data/phd23_weiguang_zhang/works/svg"
# stage2_real_v12 (without _noeval) contains the 80 samples of eval/stage2_v12; never train on it.
DATA_DIR_CANDIDATES=("${_LOCAL_DATA_ROOT}/noisy_stage_v12_FZCaoQBLSJW/S_d_label_flat"
                     "${_LOCAL_DATA_ROOT}/stage2_real_v12_noeval")

if [ -z "${DATA_DIR:-}" ]; then
  DATA_DIR=""
  for _p in "${DATA_DIR_CANDIDATES[@]}"; do
    if [ -e "$_p" ]; then
      DATA_DIR="$_p"
      break
    fi
  done
  if [ -z "$DATA_DIR" ]; then
    echo "Error: 未找到可用的 DATA_DIR，已尝试：" >&2
    for _p in "${DATA_DIR_CANDIDATES[@]}"; do echo "  - $_p" >&2; done
    exit 1
  fi
fi

# Output directory for checkpoints and logs
OUTPUT_DIR="./output_stage2"

# Project name (leave empty for auto-generated name)
# To continue an interrupted run, export PROJECT_NAME=<old run name> together with RESUME_STATE_DIR.
PROJECT_NAME="${PROJECT_NAME:-omnisvg_stage2_4b_a6000_$(date +%Y%m%d_%H%M%S)}"

# Full-state resume (optimizer/scheduler/RNG/step) from a step_N directory of an interrupted run.
# Only works for step_N saved by a single-GPU run: random_states_<rank>.pkl must match the process count.
# Optional: RESUME_BEST_VAL_LOSS=<best val loss of the old run>
RESUME_STATE_DIR="${RESUME_STATE_DIR:-}"
if [ -n "$RESUME_STATE_DIR" ] && [ -z "${RESUME_CHECKPOINT:-}" ]; then
    RESUME_CHECKPOINT="${RESUME_STATE_DIR}/model.safetensors"
fi

# Resume from checkpoint (weights only)
# Options:
#   - "": Start from scratch
#   - "auto": Download and use official OmniSVG checkpoint
#   - "/path/to/checkpoint": file or step_N directory (model.safetensors / pytorch_model.bin inside)
# Round 2 starts from the official OmniSVG1.1_4B weights (the 4 skeleton-CoT tokens are added by
# load_state_dict_flexible); pass RESUME_CHECKPOINT=/data/phd23_weiguang_zhang/works/svg/step_330000/model.safetensors
# for the old start.
RESUME_CHECKPOINT_CANDIDATES=("/data/phd23_weiguang_zhang/works/svg/models--OmniSVG--OmniSVG1.1_4B/snapshots/e4d03a89aaa28468520b45dc2541098102264d4e/pytorch_model.bin")
if [ -z "${RESUME_CHECKPOINT:-}" ]; then
    RESUME_CHECKPOINT=""
    for _p in "${RESUME_CHECKPOINT_CANDIDATES[@]}"; do
        if [ -e "$_p" ]; then
            RESUME_CHECKPOINT="$_p"
            break
        fi
    done
    if [ -z "$RESUME_CHECKPOINT" ]; then
        echo "Error: 未找到可用的 RESUME_CHECKPOINT，已尝试：" >&2
        for _p in "${RESUME_CHECKPOINT_CANDIDATES[@]}"; do echo "  - $_p" >&2; done
        exit 1
    fi
fi

# Use HuggingFace datasets (set to "true" to auto-download)
USE_HF_DATA="false"

# HuggingFace datasets to use (only if USE_HF_DATA="true")
HF_DATASETS="illustration icon"

# ==============================================================================
# Logging Configuration
# ==============================================================================

USE_WANDB="true"
WANDB_PROJECT="omnisvg-training"

# api.wandb.ai is not reachable directly, so go through a relay.
# Pass WANDB_BASE_URL explicitly to override; if no relay answers, train.py falls back to offline mode.
WANDB_BASE_URL_CANDIDATES=("https://api.bandw.top" "https://api1.bandw.top")

# Without a tty, wandb does not pick up the relay host's key from ~/.netrc, so export it.
# The key lives outside the repo; never hard-code it here.
WANDB_API_KEY_FILE="${HOME}/.config/wandb/api_key"
if [ "$USE_WANDB" = "true" ] && [ -z "${WANDB_API_KEY:-}" ] && [ -r "${WANDB_API_KEY_FILE}" ]; then
    export WANDB_API_KEY="$(tr -d '[:space:]' < "${WANDB_API_KEY_FILE}")"
fi
if [ "$USE_WANDB" = "true" ] && [ -z "${WANDB_BASE_URL:-}" ]; then
    for _u in "${WANDB_BASE_URL_CANDIDATES[@]}"; do
        if [ "$(curl -s -m 10 -o /dev/null -w '%{http_code}' "${_u}/healthz")" = "200" ]; then
            export WANDB_BASE_URL="$_u"
            break
        fi
    done
fi

# ==============================================================================
# Advanced Configuration
# ==============================================================================

CONFIG_DIR="./configs"

# Training config file name (relative to CONFIG_DIR); override with TRAIN_CONFIG_FILE=...
_DEFAULT_TRAIN_CONFIG="train_config_cc_a6000.yaml"
resolve_train_config "${_DEFAULT_TRAIN_CONFIG}"

# Single process: plain accelerate launch, no FSDP/DeepSpeed
ACCELERATE_CONFIG=""

# Mixed precision training
MIXED_PRECISION="bf16"

# ==============================================================================
# Derived Settings (do not modify)
# ==============================================================================

CMD_ARGS=""
CMD_ARGS+=" --model_size ${MODEL_SIZE}"
if [ -n "$DATA_DIR" ]; then
    CMD_ARGS+=" --data_dir ${DATA_DIR}"
fi
CMD_ARGS+=" --output_dir ${OUTPUT_DIR}"
CMD_ARGS+=" --project_name ${PROJECT_NAME}"
CMD_ARGS+=" --batch_size ${BATCH_SIZE}"
if [ -n "$MAX_SEQ_LENGTH" ]; then
    CMD_ARGS+=" --max_seq_length ${MAX_SEQ_LENGTH}"
fi
CMD_ARGS+=" --config_dir ${CONFIG_DIR}"
CMD_ARGS+=" --train_config_file ${TRAIN_CONFIG_FILE}"

if [ "$USE_FLASH_ATTN" = "true" ]; then
    CMD_ARGS+=" --use_flash_attn"
else
    CMD_ARGS+=" --no_flash_attn"
fi

if [ -n "$RESUME_CHECKPOINT" ]; then
    CMD_ARGS+=" --resume_from_checkpoint ${RESUME_CHECKPOINT}"
fi
if [ -n "$RESUME_STATE_DIR" ]; then
    CMD_ARGS+=" --resume_state_dir ${RESUME_STATE_DIR}"
fi
if [ -n "${RESUME_BEST_VAL_LOSS:-}" ]; then
    CMD_ARGS+=" --resume_best_val_loss ${RESUME_BEST_VAL_LOSS}"
fi

if [ "$SKELETON_COT" = "true" ]; then
    CMD_ARGS+=" --skeleton_cot"
fi

if [ "$USE_HF_DATA" = "true" ]; then
    CMD_ARGS+=" --use_hf_data --datasets ${HF_DATASETS}"
fi

if [ "$USE_WANDB" = "true" ]; then
    CMD_ARGS+=" --use_wandb"
    if [ -n "$WANDB_PROJECT" ]; then
        CMD_ARGS+=" --wandb_project ${WANDB_PROJECT}"
    fi
fi

ACCELERATE_CMD="accelerate launch"
ACCELERATE_CMD+=" --num_processes ${NUM_GPUS}"
ACCELERATE_CMD+=" --num_machines 1"
ACCELERATE_CMD+=" --mixed_precision ${MIXED_PRECISION}"
ACCELERATE_CMD+=" --dynamo_backend no"
MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-$((10000 + RANDOM % 50000))}"
ACCELERATE_CMD+=" --main_process_port ${MAIN_PROCESS_PORT}"

if [ -n "$ACCELERATE_CONFIG" ]; then
    ACCELERATE_CMD+=" --config_file ${ACCELERATE_CONFIG}"
fi

# ==============================================================================
# Print Configuration
# ==============================================================================

echo "============================================================"
echo "OmniSVG Stage 2 Training (single GPU)"
echo "============================================================"
echo "Model Size:        ${MODEL_SIZE}"
echo "Flash Attention:   ${USE_FLASH_ATTN}"
echo "Train Config File: ${TRAIN_CONFIG_FILE}"
print_bound_train_config
echo "Code Complement:   ${CODE_COMPLEMENT_TASK}"
echo "Skeleton CoT:      ${SKELETON_COT}"
echo "GPU:               CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "Batch Size:        ${BATCH_SIZE}"
if [ -n "$MAX_SEQ_LENGTH" ]; then
    echo "Max Seq Length:    ${MAX_SEQ_LENGTH}"
fi
echo "Data Directory:    ${DATA_DIR}"
echo "Output Directory:  ${OUTPUT_DIR}/${PROJECT_NAME}"
echo "Use HF Data:       ${USE_HF_DATA}"
if [ "$USE_WANDB" = "true" ] && [ -n "$WANDB_PROJECT" ]; then
    echo "Wandb Project:     ${WANDB_PROJECT}"
    echo "Wandb Base URL:    ${WANDB_BASE_URL:-unreachable, offline fallback}"
fi
if [ -n "$RESUME_CHECKPOINT" ]; then
    echo "Resume From:       ${RESUME_CHECKPOINT}"
fi
if [ -n "$RESUME_STATE_DIR" ]; then
    echo "Resume State:      ${RESUME_STATE_DIR}"
    echo "Resume Best Val:   ${RESUME_BEST_VAL_LOSS:-none}"
fi
echo "============================================================"
echo ""

# ==============================================================================
# Run Training
# ==============================================================================

# Accelerate inspects every GPU via nvidia-smi (ignoring CUDA_VISIBLE_DEVICES) and refuses to
# start when RTX 40xx cards are present unless both are set; harmless for a single process.
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1

if [ "$DISABLE_TORCH_COMPILE" = "true" ]; then
    export DISABLE_TORCH_COMPILE=1
    echo "ℹ️  torch.compile() 已禁用"
else
    unset DISABLE_TORCH_COMPILE
    echo "🔥 torch.compile() enabling（需要 Triton 3.1.0）"
fi
echo ""

# 如果遇到CUDA错误，取消注释下面2行以获取详细错误信息
# export CUDA_LAUNCH_BLOCKING=1
# export TORCH_USE_CUDA_DSA=1

echo "--- GPU Diagnostics ---"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi -i "${CUDA_VISIBLE_DEVICES}" --query-gpu=index,name,memory.used,memory.free,memory.total --format=csv
fi
echo "--- End GPU Diagnostics ---"
echo ""

echo "Starting stage 2 training..."
echo "Command: ${ACCELERATE_CMD} train.py ${CMD_ARGS}"
echo ""

${ACCELERATE_CMD} train.py ${CMD_ARGS}

echo ""
echo "Training completed!"
echo "Checkpoints saved to: ${OUTPUT_DIR}/${PROJECT_NAME}"
