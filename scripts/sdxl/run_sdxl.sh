#!/usr/bin/env bash
set -e
lightx2v_path="$(cd "$(dirname "$0")/../.." && pwd)"
model_path="${MODEL_PATH:-$lightx2v_path/weights/sdxl}"
save_result_path="${SAVE_RESULT_PATH:-$lightx2v_path/save_results/sdxl/result.png}"

source "$lightx2v_path/scripts/base/base.sh"
export PLATFORM="${PLATFORM:-cuda}" DTYPE=BF16
if [[ "$PLATFORM" == cuda ]]; then
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
fi

if [[ -n "$CONFIG_JSON" ]]; then
    set -- --config_json "$CONFIG_JSON" "$@"
fi
if [[ -n "$SEED" ]]; then
    set -- --seed "$SEED" "$@"
fi

"${PYTHON_BIN:-python}" -m lightx2v.infer \
    --model_cls sdxl --task t2i --model_path "$model_path" \
    --prompt "${PROMPT-A red apple on a wooden table, studio photograph.}" \
    --save_result_path "$save_result_path" "$@"
