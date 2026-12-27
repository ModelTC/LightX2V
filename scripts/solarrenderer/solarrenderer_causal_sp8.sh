#!/bin/bash
set -euo pipefail

lightx2v_path=/path/to/LightX2V
model_path=/path/to/MiniMax-H3
structure_path=/path/to/structure.mp4
first_frame_path=/path/to/first.png
prompt_path=/path/to/prompt.txt
output_path=/path/to/solarrenderer_causal_sp8.mp4

cd "${lightx2v_path}"
export PYTHONPATH="${PYTHONPATH:-}"
export DTYPE=BF16
export SENSITIVE_LAYER_DTYPE=BF16
source "${lightx2v_path}/scripts/base/base.sh"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PROFILING_DEBUG_LEVEL=0
export OMP_NUM_THREADS=8

torchrun --standalone --nproc_per_node=8 -m lightx2v.infer \
  --model_cls solarrenderer --model-variant causal --task v2v \
  --model_path "${model_path}" \
  --config_json "${lightx2v_path}/configs/solarrenderer/solarrenderer_causal_sp8.json" \
  --video_path "${structure_path}" --image_path "${first_frame_path}" \
  --prompt "$(cat "${prompt_path}")" --save_result_path "${output_path}" --seed 0
