#!/bin/bash

lightx2v_path=/path/to/LightX2V
model_path=/path/to/Ideogram-4.6-dev

export CUDA_VISIBLE_DEVICES=0,1
export DTYPE=BF16
export SENSITIVE_LAYER_DTYPE=FP32
source "$lightx2v_path/scripts/base/base.sh"

# Ideogram Magic Prompt expanded the following request offline.
# Put a bright red bucket hat on the cat, between its ears. Keep the sunglasses, cat, water and mountains unchanged.
prompt=$(cat "$lightx2v_path/scripts/ideogram46/prompts/i2i.json")

torchrun --standalone --nproc_per_node=2 -m lightx2v.infer \
  --model_cls ideogram \
  --task i2i \
  --model_path "$model_path" \
  --config_json "$lightx2v_path/configs/ideogram46/ideogram46_dev_sp2.json" \
  --prompt "$prompt" \
  --image_path "$lightx2v_path/assets/inputs/imgs/img_0.jpg" \
  --seed 42 \
  --save_result_path "$lightx2v_path/save_results/ideogram46_dev_i2i_sp2.png"
