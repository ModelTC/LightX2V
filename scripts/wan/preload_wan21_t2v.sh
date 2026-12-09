#!/bin/bash
set -e

lightx2v_path=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
model_path=/data/phd/hf_models/Wan2.1-T2V-1.3B
config_json="$lightx2v_path/configs/offload/block/wan_t2v_1_3b_store.json"
# For 14B, select Wan2.1-T2V-14B and wan_t2v_14b_store.json above.

source "$lightx2v_path/scripts/base/base.sh"
exec python "$lightx2v_path/scripts/offload/preload.py" \
    --model_cls wan2.1 --task t2v \
    --model_path "$model_path" --config_json "$config_json"
