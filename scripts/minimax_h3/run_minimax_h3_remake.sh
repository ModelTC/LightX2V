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

# Use remake_swap.json for character replacement or remake_edit.json for scene and object edits.
# The edited image supplies the first frame. To use an edited last frame too,
# change --task to fl2av and add --last_frame_path "/path/to/edited_last_frame.png".
# To reuse a soundtrack, add --video_path "/path/to/source.mp4" or --audio_path "/path/to/soundtrack.wav".
python -m lightx2v.infer \
  --model_cls minimax_h3_edit \
  --model-variant fl2av \
  --task i2av \
  --model_path "${model_path}" \
  --config_json "${lightx2v_path}/configs/minimax_h3/editing/remake_swap.json" \
  --prompt "The pineapple mascot tosses pizza dough into the air as the camera follows the movement." \
  --image_path "/path/to/edited_first_frame.png" \
  --save_result_path "${lightx2v_path}/save_results/output_lightx2v_minimax_h3_remake.mp4" \
  --seed 42
