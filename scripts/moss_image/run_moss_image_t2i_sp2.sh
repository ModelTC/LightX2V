#!/bin/bash

lightx2v_path=/path/to/LightX2V
model_path=/path/to/MOSS-Image-SFT

export CUDA_VISIBLE_DEVICES=0,1
export DTYPE=BF16
export SENSITIVE_LAYER_DTYPE=FP32

cd "$lightx2v_path"
source "$lightx2v_path/scripts/base/base.sh"
prompt='清晨的湖面薄雾弥漫，一艘红色独木舟停靠在岸边。'

torchrun --standalone --nproc_per_node=2 -m lightx2v.infer \
  --model_cls moss_image \
  --task t2i \
  --model_path "$model_path" \
  --config_json "$lightx2v_path/configs/moss_image/moss_image_sp.json" \
  --prompt "$prompt" \
  --size 1024 1024 \
  --seed 42 \
  --save_result_path "$lightx2v_path/save_results/moss_image_t2i_sp2.png"
