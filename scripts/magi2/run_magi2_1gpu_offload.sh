#!/bin/bash

lightx2v_path=/path/to/LightX2V
model_path=/path/to/MAGI-2-preview

export CUDA_VISIBLE_DEVICES=0
source ${lightx2v_path}/scripts/base/base.sh

python -m lightx2v.infer \
  --model_cls magi2 \
  --task t2av \
  --model_path $model_path \
  --config_json ${lightx2v_path}/configs/magi2/magi2_1gpu_block_offload.json \
  --prompt "A campfire crackling softly under a starry night sky in a quiet pine forest." \
  --seed 42 \
  --save_result_path ${lightx2v_path}/save_results/output_magi2_1gpu_offload.mp4
