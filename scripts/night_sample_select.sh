#!/bin/bash
# Kept for overnight_queue.sh; the inference strategy now lives in eval_img2svg_strategy.sh.
#   GPU=4 WEIGHT=<model.safetensors> [TEMP=0.5] bash scripts/night_sample_select.sh
exec bash "$(dirname "$0")/eval_img2svg_strategy.sh"
