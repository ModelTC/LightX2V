#!/bin/bash

lightx2v_path=${LIGHTX2V_PATH:-$(cd "$(dirname "$0")/../.." && pwd)}
model_path=${MODEL_PATH:-/path/to/models/Seed-VC}
data_dir=${DATA_DIR:-${lightx2v_path}/../lightx2v_examples/a2a/seedvc}
function_id=${1:-1}

export CUDA_VISIBLE_DEVICES=0
source "${lightx2v_path}/scripts/base/base.sh"

# Select function 1-6 from the shared data; default: 1.
sample_args=()
while IFS= read -r -d '' arg; do
  sample_args+=("$arg")
done < <(python "${lightx2v_path}/scripts/seedvc/server/sample_utils.py" "$model_path" "$data_dir" "$function_id")
(( ${#sample_args[@]} )) || exit 1

python -m lightx2v.infer \
  --model_cls seedvc \
  --task a2a \
  --config_json "${lightx2v_path}/configs/seedvc/seedvc.json" \
  "${sample_args[@]}" \
  --save_result_path "${lightx2v_path}/save_results/seedvc/function_${function_id}.wav"
