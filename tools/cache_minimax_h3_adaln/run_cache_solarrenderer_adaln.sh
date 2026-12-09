#!/bin/bash
set -euo pipefail

lightx2v_path=/path/to/LightX2V
model_path=/path/to/MiniMax-H3

export CUDA_VISIBLE_DEVICES=0
export DTYPE=BF16
export SENSITIVE_LAYER_DTYPE=BF16
source "${lightx2v_path}/scripts/base/base.sh"

python "${lightx2v_path}/tools/cache_minimax_h3_adaln/cache_minimax_h3_adaln.py" \
    --model_cls solarrenderer \
    --model_path "${model_path}" \
    --config_json "${lightx2v_path}/configs/solarrenderer/solarrenderer_causal.json"
