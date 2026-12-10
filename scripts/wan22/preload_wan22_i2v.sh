#!/bin/bash
set -e

lightx2v_path=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
model_path=/data/phd/hf_models/Wan2.2-I2V-A14B
config_json="$lightx2v_path/configs/offload/block/wan22_i2v_a14b_store.json"

source "$lightx2v_path/scripts/base/base.sh"
exec python "$lightx2v_path/scripts/offload/preload.py" \
    --model_cls wan2.2_moe --task i2v \
    --model_path "$model_path" --config_json "$config_json"
