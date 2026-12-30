#!/bin/bash

lightx2v_path=/path/to/LightX2V
model_path=/path/to/MAGI-2-preview

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
source "$lightx2v_path/scripts/base/base.sh"

torchrun --nproc_per_node=8 -m lightx2v.server \
  --model_cls magi2-preview \
  --model_path "$model_path" \
  --config_json "$lightx2v_path/configs/magi2_preview/magi2_preview_8gpu_cfg2_sp4_ep4.json" \
  --host 0.0.0.0 \
  --port 8000
