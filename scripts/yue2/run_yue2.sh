#!/bin/bash

lightx2v_path=${LIGHTX2V_PATH:-$(cd "$(dirname "$0")/../.." && pwd)}
model_path=${MODEL_PATH:-/path/to/models/YuE2-3B}
data_dir=${DATA_DIR:-${lightx2v_path}/assets/inputs/yue2}
function_id=${1:-1}

export CUDA_VISIBLE_DEVICES=0
source "${lightx2v_path}/scripts/base/base.sh"

# Select function 1-13 from the shared data; default: 1.
sample_args=()
while IFS= read -r -d '' arg; do
  sample_args+=("$arg")
done < <(python "${lightx2v_path}/scripts/yue2/server/sample_utils.py" "$data_dir" "$function_id")
(( ${#sample_args[@]} )) || exit 1

python -m lightx2v.infer \
  --model_cls yue2 \
  --task t2a \
  --model_path "$model_path" \
  --config_json "${lightx2v_path}/configs/yue2/yue2.json" \
  "${sample_args[@]}" \
  --save_result_path "${lightx2v_path}/save_results/yue2/function_${function_id}.flac"
