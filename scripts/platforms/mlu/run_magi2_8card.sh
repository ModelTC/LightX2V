#!/bin/bash
set -e

export PLATFORM=cambricon_mlu
export MLU_VISIBLE_DEVICES=${MLU_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}

# Qwen3.5 requires a recent Transformers build (tested with 5.17.0).
lightx2v_path=${LIGHTX2V_PATH:-$(cd "$(dirname "$0")/../../.." && pwd)}
model_path=${MAGI2_MODEL_PATH:-/path/to/MAGI-2}

source "$lightx2v_path/scripts/base/base.sh"

mkdir -p "$lightx2v_path/save_results"
torchrun --standalone --nproc_per_node=8 -m lightx2v.infer \
  --model_cls magi2 --task t2av \
  --model_path "$model_path" \
  --config_json "${MAGI2_CONFIG:-$lightx2v_path/configs/magi2/platforms/mlu590/magi2_8gpu.json}" \
  --prompt "A golden retriever sprints across wet sand along an ocean shoreline at sunset, ocean waves crashing with natural ambient surf sound." \
  --save_result_path "${MAGI2_OUTPUT:-$lightx2v_path/save_results/output_magi2_t2av_mlu.mp4}" "$@"
