#!/bin/bash

lightx2v_path=${LIGHTX2V_PATH:-$(cd "$(dirname "$0")/../.." && pwd)}
model_path=${MODEL_PATH:-/path/to/models/YingMusic-SVC}
data_dir=${DATA_DIR:-${lightx2v_path}/../lightx2v_examples/a2a/yingmusic}
function_id=${1:-1}

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export DTYPE=FP16
export SENSITIVE_LAYER_DTYPE=FP32
source "${lightx2v_path}/scripts/base/base.sh"

# Select example 1-3 from the shared data; default: 1.
sample_args=()
while IFS= read -r -d '' arg; do
  sample_args+=("$arg")
done < <(python "${lightx2v_path}/scripts/yingmusic/server/sample_utils.py" "$data_dir" "$function_id")
(( ${#sample_args[@]} )) || exit 1

python -m lightx2v.infer \
  --model_cls yingmusic \
  --task a2a \
  --model_path "$model_path" \
  --config_json "${lightx2v_path}/configs/yingmusic/yingmusic.json" \
  "${sample_args[@]}" \
  --save_result_path "${lightx2v_path}/save_results/yingmusic/function_${function_id}.wav"
