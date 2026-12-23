#!/bin/bash
lightx2v_path="$(cd "$(dirname "$0")/../../.." && pwd)"
model_path="${MODEL_PATH:-$lightx2v_path/weights/hymotion}"

source "$lightx2v_path/scripts/base/base.sh"
export DTYPE=BF16 SENSITIVE_LAYER_DTYPE=FP32
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

python -m lightx2v.server \
    --model_cls hymotion --task t2m --model_path "$model_path" \
    --config_json "${CONFIG_JSON:-$lightx2v_path/configs/hymotion/hymotion.json}" \
    --host 127.0.0.1 --port 8000
