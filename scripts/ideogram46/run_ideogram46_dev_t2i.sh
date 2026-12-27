#!/bin/bash

lightx2v_path=/path/to/LightX2V
model_path=/path/to/Ideogram-4.6-dev

export CUDA_VISIBLE_DEVICES=0
export DTYPE=BF16
export SENSITIVE_LAYER_DTYPE=FP32
source "$lightx2v_path/scripts/base/base.sh"

# Ideogram Magic Prompt expanded the following request offline.
# A close-up photograph of a cream-colored cat wearing amber sunglasses, riding a yellow kayak on a turquoise mountain lake. Sunlight glints off the water.
prompt=$(cat "$lightx2v_path/scripts/ideogram46/prompts/t2i.json")

python -m lightx2v.infer \
  --model_cls ideogram \
  --task t2i \
  --model_path "$model_path" \
  --config_json "$lightx2v_path/configs/ideogram46/ideogram46_dev.json" \
  --prompt "$prompt" \
  --size 1024 1024 \
  --seed 42 \
  --save_result_path "$lightx2v_path/save_results/ideogram46_dev_t2i.png"
