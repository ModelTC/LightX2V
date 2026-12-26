#!/bin/bash

# DiffSynth DMD2 8-step LoRA for MOSS-Image-SFT
# https://modelscope.cn/models/DiffSynth-Studio/MOSS-Image-SFT-TurboLoRA
# Download the adapter from the LightX2V repository root before running this script.
# mkdir -p models/MOSS-Image-SFT-TurboLoRA
# curl -fL https://modelscope.cn/models/DiffSynth-Studio/MOSS-Image-SFT-TurboLoRA/resolve/master/model-8steps-dmd2.safetensors \
#   -o models/MOSS-Image-SFT-TurboLoRA/model-8steps-dmd2.safetensors

lightx2v_path=/path/to/LightX2V
model_path=/path/to/MOSS-Image-SFT

export CUDA_VISIBLE_DEVICES=0
export DTYPE=BF16
export SENSITIVE_LAYER_DTYPE=FP32

cd "$lightx2v_path"
source "$lightx2v_path/scripts/base/base.sh"
prompt='清晨的湖面薄雾弥漫，一艘红色独木舟停靠在岸边。'

python -m lightx2v.infer \
  --model_cls moss_image \
  --task t2i \
  --model_path "$model_path" \
  --config_json "$lightx2v_path/configs/moss_image/moss_image_dmd2.json" \
  --prompt "$prompt" \
  --size 2048 2048 \
  --seed 42 \
  --save_result_path "$lightx2v_path/save_results/moss_image_t2i_dmd2.png"
