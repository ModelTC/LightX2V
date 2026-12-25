#!/bin/bash

lightx2v_path=/path/to/LightX2V
model_path=/path/to/MAGI-2

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
source "$lightx2v_path/scripts/base/base.sh"

torchrun --nproc_per_node=8 -m lightx2v.server \
  --model_cls magi2 \
  --model_path "$model_path" \
  --config_json "$lightx2v_path/configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_offload.json" \
  --host 0.0.0.0 \
  --port 8000
