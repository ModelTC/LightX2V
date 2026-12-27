#!/bin/bash
set -e

lightx2v_path=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
model_path=/data/phd/hf_models/MiniMax-H3
config_json="$lightx2v_path/configs/minimax_h3/minimax_h3_block_store.json"
model_variant=fl2av  # fl2av or ref2av

source "$lightx2v_path/scripts/base/base.sh"
exec python "$lightx2v_path/scripts/offload/preload.py" \
    --model_cls minimax_h3 --model-variant "$model_variant" \
    --model_path "$model_path" --config_json "$config_json"
