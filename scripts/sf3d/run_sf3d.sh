#!/usr/bin/env bash
lightx2v_path="$(cd "$(dirname "$0")/../.." && pwd)"
model_path="${MODEL_PATH:-$lightx2v_path/weights/sf3d}"
config_json="${CONFIG_JSON:-$lightx2v_path/configs/sf3d/sf3d.json}"

source "$lightx2v_path/scripts/base/base.sh"
export PLATFORM="${PLATFORM:-cuda}" DTYPE=BF16
if [[ "$PLATFORM" == cuda || "$PLATFORM" == metax_cuda ]]; then
    export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
fi

"${PYTHON_BIN:-python}" -m lightx2v.infer \
    --model_cls sf3d --task i23d \
    --model_path "$model_path" --config_json "$config_json" \
    ${INPUT_PATH:+--image_path "$INPUT_PATH"} \
    --save_result_path "${SAVE_RESULT_PATH:-$lightx2v_path/save_results/sf3d/result.glb}" \
    ${SEED:+--seed "$SEED"} "$@"
