#!/bin/bash

lightx2v_path=/path/to/LightX2V
model_path=/path/to/MAGI-2

source "${lightx2v_path}/scripts/base/base.sh"

mkdir -p "$lightx2v_path/save_results"
torchrun --nnodes=2 --node_rank="$NODE_RANK" --nproc_per_node=8 \
  --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" \
  -m lightx2v.infer --model_cls magi2 --model_path "$model_path" \
  --config_json "$lightx2v_path/configs/magi2/magi2_pp_16gpu.json" \
  --task t2av --prompt "A golden retriever sprints across wet sand along an ocean shoreline at sunset, ocean waves crashing with natural ambient surf sound." \
  --num_samples 2 \
  --save_result_path "$lightx2v_path/save_results/output_magi2_pp.mp4"
