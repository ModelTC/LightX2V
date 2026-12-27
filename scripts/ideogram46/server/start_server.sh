#!/bin/bash

lightx2v_path=/path/to/LightX2V
model_path=/path/to/Ideogram-4.6-dev

export CUDA_VISIBLE_DEVICES=0
export DTYPE=BF16
export SENSITIVE_LAYER_DTYPE=FP32
source "$lightx2v_path/scripts/base/base.sh"

python -m lightx2v.server \
  --model_cls ideogram \
  --model_path "$model_path" \
  --config_json "$lightx2v_path/configs/ideogram46/ideogram46_dev.json" \
  --host 127.0.0.1 \
  --port 8000
