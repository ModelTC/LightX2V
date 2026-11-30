#!/bin/bash

lightx2v_path=/path/to/LightX2V
model_path=/path/to/models/YingMusic-SVC
data_dir=${lightx2v_path}/../lightx2v_examples/a2a/yingmusic
function_id=${1:-1}

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
export DTYPE=FP16
export SENSITIVE_LAYER_DTYPE=FP32
source "${lightx2v_path}/scripts/base/base.sh"

# Select example 1-3 from the shared data; default: 1.
mapfile -d '' -t sample_args < <(python "${lightx2v_path}/scripts/yingmusic/server/sample_utils.py" "$data_dir" "$function_id")

python -m torch.distributed.run --standalone --nproc_per_node=2 -m lightx2v.infer \
  --model_cls yingmusic \
  --task a2a \
  --model_path "$model_path" \
  --config_json "${lightx2v_path}/configs/yingmusic/yingmusic_tp2.json" \
  "${sample_args[@]}" \
  --save_result_path "${lightx2v_path}/save_results/yingmusic/function_${function_id}_tp2.wav"
