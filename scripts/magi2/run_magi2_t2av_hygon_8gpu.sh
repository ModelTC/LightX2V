#!/usr/bin/env bash
set -eo pipefail

lightx2v_path=$(cd "$(dirname "$0")/../.." && pwd)
model_path=${MODEL_PATH:?Set MODEL_PATH to the MAGI-2 checkpoint directory}
output=${OUTPUT:-"$lightx2v_path/save_results/output_magi2_t2av_hygon_8gpu.mp4"}

export PLATFORM=hygon_dcu
export HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export DTYPE=BF16
source "$lightx2v_path/scripts/base/base.sh"
# The DTK allocator does not support the expandable segments used by base.sh.
export PYTORCH_ALLOC_CONF=expandable_segments:False
export PYTORCH_CUDA_ALLOC_CONF="$PYTORCH_ALLOC_CONF"

mkdir -p "$(dirname "$output")"
torchrun --standalone --nproc_per_node=8 -m lightx2v.infer \
  --model_cls magi2 \
  --task t2av \
  --model_path "$model_path" \
  --config_json "$lightx2v_path/configs/magi2/platforms/hygon_bw1000/magi2_bw1000_8gpu_sp8_ep8_bf16.json" \
  --prompt "A golden retriever sprints across wet sand along an ocean shoreline at sunset, ocean waves crashing with natural ambient surf sound." \
  --seconds 5.0 \
  --aspect_ratio 16:9 \
  --seed 42 \
  --save_result_path "$output"
