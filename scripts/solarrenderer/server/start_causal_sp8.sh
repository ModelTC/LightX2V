#!/bin/bash
set -euo pipefail

lightx2v_path=/path/to/LightX2V
model_path=/path/to/MiniMax-H3
config_json="${lightx2v_path}/configs/solarrenderer/solarrenderer_causal_sp8.json"
cache_path="${lightx2v_path}/save_results/solar_server"
host=0.0.0.0
port=8000

cd "${lightx2v_path}"
export PYTHONPATH="${PYTHONPATH:-}"
export DTYPE=BF16
export SENSITIVE_LAYER_DTYPE=BF16
source "${lightx2v_path}/scripts/base/base.sh"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PROFILING_DEBUG_LEVEL=0
export OMP_NUM_THREADS=8
export LIGHTX2V_CACHE_DIR="${cache_path}"
torchrun --standalone --nproc_per_node=8 -m lightx2v.server \
  --model_cls solarrenderer --model-variant causal --task v2v \
  --model_path "${model_path}" --config_json "${config_json}" \
  --host "${host}" --port "${port}"
