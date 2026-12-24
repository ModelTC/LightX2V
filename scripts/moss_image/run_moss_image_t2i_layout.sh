#!/bin/bash

lightx2v_path=/path/to/LightX2V
model_path=/path/to/MOSS-Image-SFT

export CUDA_VISIBLE_DEVICES=0
export DTYPE=BF16
export SENSITIVE_LAYER_DTYPE=FP32

cd "$lightx2v_path"
source "$lightx2v_path/scripts/base/base.sh"
prompt=$(cat "$lightx2v_path/scripts/moss_image/layout.json")

python -m lightx2v.infer \
  --model_cls moss_image \
  --task t2i \
  --model_path "$model_path" \
  --config_json "$lightx2v_path/configs/moss_image/moss_image.json" \
  --prompt "$prompt" \
  --size 864 1536 \
  --seed 42 \
  --save_result_path "$lightx2v_path/save_results/moss_image_t2i_layout.png"
