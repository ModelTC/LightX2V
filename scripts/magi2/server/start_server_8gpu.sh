#!/bin/bash

lightx2v_path=/path/to/LightX2V
model_path=/path/to/MAGI-2

export DTYPE=BF16
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
source "${lightx2v_path}/scripts/base/base.sh"

torchrun --standalone --nproc_per_node=8 -m lightx2v.server \
  --model_cls magi2 \
  --model_path "$model_path" \
  --config_json "${lightx2v_path}/configs/magi2/magi2_8gpu.json" \
  --host 127.0.0.1 \
  --port 8000
