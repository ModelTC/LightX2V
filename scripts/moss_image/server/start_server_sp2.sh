#!/bin/bash

lightx2v_path=/path/to/LightX2V
model_path=/path/to/MOSS-Image-SFT

export CUDA_VISIBLE_DEVICES=0,1
export DTYPE=BF16
export SENSITIVE_LAYER_DTYPE=FP32

cd "$lightx2v_path"
source "$lightx2v_path/scripts/base/base.sh"

export LIGHTX2V_CACHE_DIR="$lightx2v_path/save_results/server_cache"

torchrun --standalone --nproc_per_node=2 -m lightx2v.server \
  --model_cls moss_image \
  --task t2i \
  --model_path "$model_path" \
  --config_json "$lightx2v_path/configs/moss_image/moss_image_sp.json" \
  --host 127.0.0.1 \
  --port 8000
