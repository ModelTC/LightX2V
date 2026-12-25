#!/bin/bash

# AdaLN cache setup:
# Set lightx2v_path, model_path, --config_json and --model-variant ref2av in
# tools/cache_minimax_h3_adaln/run_cache_minimax_h3_adaln.sh to match this script.
# Use the same LoRA, lora_mode, LORA_DTYPE and adaln_cache_dir as inference.
# If no matching cache exists, run from the repository root on one GPU:
#   LORA_DTYPE=BF16 bash tools/cache_minimax_h3_adaln/run_cache_minimax_h3_adaln.sh

lightx2v_path=/path/to/LightX2V
model_path=/path/to/MiniMax-H3

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

source "${lightx2v_path}/scripts/base/base.sh"
export DTYPE=BF16
export SENSITIVE_LAYER_DTYPE=BF16
export LORA_DTYPE=BF16

torchrun --standalone --nproc_per_node=8 -m lightx2v.infer \
  --model_cls minimax_h3 \
  --model-variant ref2av \
  --task ref2av \
  --model_path "${model_path}" \
  --config_json "${lightx2v_path}/configs/minimax_h3/online/minimax_h3_ref2av_4090d.json" \
  --prompt "Generate an audio-video scene following the references." \
  --image_path "${lightx2v_path}/assets/inputs/imgs/img_0.jpg" \
  --save_result_path "${lightx2v_path}/save_results/output_lightx2v_minimax_h3_ref2av_4090d.mp4" \
  --seed 42
