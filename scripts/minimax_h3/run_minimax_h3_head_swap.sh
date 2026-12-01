#!/bin/bash

# AdaLN cache setup:
# If the inference JSON config enables "use_adaln_cache": true, generate the cache before inference:
# 1. Set --model_cls minimax_h3_edit, lightx2v_path, model_path, --config_json and --model-variant in
#    tools/cache_minimax_h3_adaln/run_cache_minimax_h3_adaln.sh.
# 2. Use --model-variant fl2av for t2av/i2av/l2av/fl2av,
#    or --model-variant ref2av for ref2av.
# 3. From the repository root, run:
#    bash tools/cache_minimax_h3_adaln/run_cache_minimax_h3_adaln.sh
# Cache generation and inference must use the same JSON config and adaln_cache_dir.

# set path firstly
lightx2v_path=/path/to/LightX2V
model_path=/path/to/MiniMax-H3

export CUDA_VISIBLE_DEVICES=0

# set environment variables
source "${lightx2v_path}/scripts/base/base.sh"
export DTYPE=BF16
export SENSITIVE_LAYER_DTYPE=BF16

# Use the portrait as the replacement head and the video for body motion and camera timing.
# The output keeps the source soundtrack for the duration of the edit.
python -m lightx2v.infer \
  --model_cls minimax_h3_edit \
  --model-variant ref2av \
  --task ref2av \
  --model_path "${model_path}" \
  --config_json "${lightx2v_path}/configs/minimax_h3/editing/head_swap.json" \
  --prompt "Keep the driver's gestures and the camera motion while replacing the head with the supplied portrait." \
  --image_path "/path/to/portrait.png" \
  --video_path "/path/to/driving.mp4" \
  --save_result_path "${lightx2v_path}/save_results/output_lightx2v_minimax_h3_head_swap.mp4" \
  --seed 42
