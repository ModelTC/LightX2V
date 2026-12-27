#!/bin/bash

lightx2v_path=/path/to/LightX2V
model_path=/path/to/MAGI-2

export DTYPE=BF16
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
source "${lightx2v_path}/scripts/base/base.sh"

mkdir -p "$lightx2v_path/save_results"
torchrun --standalone --nproc_per_node=8 -m lightx2v.infer \
  --model_cls magi2 \
  --task t2av \
  --model_path "$model_path" \
  --config_json "${lightx2v_path}/configs/magi2/magi2_8gpu.json" \
  --prompt "A golden retriever sprints across wet sand along an ocean shoreline at sunset, ocean waves crashing with natural ambient surf sound." \
  --seconds 1 \
  --seed 42 \
  --save_result_path "${lightx2v_path}/save_results/output_magi2_t2av_8gpu.mp4"
