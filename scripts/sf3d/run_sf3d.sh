#!/usr/bin/env bash
set -e
lightx2v_path="$(cd "$(dirname "$0")/../.." && pwd)"
model_path="${MODEL_PATH:-$lightx2v_path/weights/sf3d}"
save_result_path="${SAVE_RESULT_PATH:-$lightx2v_path/save_results/sf3d/result.glb}"

source "$lightx2v_path/scripts/base/base.sh"
export PLATFORM="${PLATFORM:-cuda}" DTYPE=BF16
if [[ "$PLATFORM" == cuda || "$PLATFORM" == metax_cuda ]]; then
    export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
fi

if [[ -n "$CONFIG_JSON" ]]; then
    set -- --config_json "$CONFIG_JSON" "$@"
fi
if [[ -n "$SEED" ]]; then
    set -- --seed "$SEED" "$@"
fi
if [[ -n "$INPUT_PATH" ]]; then
    set -- --image_path "$INPUT_PATH" "$@"
fi

"${PYTHON_BIN:-python}" -m lightx2v.infer \
    --model_cls sf3d --task i23d --model_path "$model_path" \
    --save_result_path "$save_result_path" "$@"
