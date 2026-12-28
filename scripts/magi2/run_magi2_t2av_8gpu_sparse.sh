#!/bin/bash

lightx2v_path=/path/to/LightX2V
model_path=/path/to/MAGI-2

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
source "$lightx2v_path/scripts/base/base.sh"

torchrun --nproc_per_node=8 -m lightx2v.infer \
  --model_cls magi2 \
  --task t2av \
  --model_path "$model_path" \
  --config_json "$lightx2v_path/configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_fp8_sage_attn2_sparse.json" \
  --prompt "A golden retriever sprints across wet sand along an ocean shoreline at sunset, ocean waves crashing with natural ambient surf sound." \
  --seconds 10.0 \
  --resolution 720p \
  --aspect_ratio 16:9 \
  --fps 25 \
  --seed 42 \
  --save_result_path "$lightx2v_path/save_results/output_magi2_t2av_8gpu_sage_attn2_sparse.mp4"
