#!/bin/bash

# AdaLN cache setup:
# Set lightx2v_path, model_path and --config_json in
# tools/cache_minimax_h3_adaln/run_cache_minimax_h3_image_adaln.sh to match this script.
# Use the same weights, timesteps and adaln_cache_dir as inference.
# If no matching cache exists, run from the repository root on one GPU:
#   bash tools/cache_minimax_h3_adaln/run_cache_minimax_h3_image_adaln.sh

lightx2v_path=/path/to/LightX2V
model_path=/path/to/MiniMax-H3-Image

export CUDA_VISIBLE_DEVICES=0,1,2,3
source "$lightx2v_path/scripts/base/base.sh"

torchrun --standalone --nproc_per_node=4 -m lightx2v.infer \
  --model_cls minimax_h3_image \
  --task i2i \
  --model_path "$model_path" \
  --config_json "$lightx2v_path/configs/minimax_h3_image/online/minimax_h3_image_i2i_5090.json" \
  --image_path "$model_path/examples/reference1.png" \
  --prompt 'Recreate <Picture 1> as a watercolor painting with soft afternoon light.' \
  --size 1024 1024 \
  --seed 42 \
  --save_result_path "$lightx2v_path/save_results/minimax_h3_image_i2i_5090.png"
