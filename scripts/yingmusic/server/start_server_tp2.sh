#!/bin/bash

lightx2v_path=/path/to/LightX2V
model_path=/path/to/models/YingMusic-SVC
config_json=${1:-${lightx2v_path}/configs/yingmusic/yingmusic_tp2.json}
host=127.0.0.1
port=${2:-8020}

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
export DTYPE=FP16
export SENSITIVE_LAYER_DTYPE=FP32
source "${lightx2v_path}/scripts/base/base.sh"

exec python -m torch.distributed.run --standalone --nproc_per_node=2 -m lightx2v.server \
    --model_cls yingmusic \
    --task a2a \
    --model_path "$model_path" \
    --config_json "$config_json" \
    --host "$host" \
    --port "$port" \
    --metric_port "$((port + 1))"
