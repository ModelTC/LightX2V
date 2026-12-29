#!/bin/bash
lightx2v_path="$(cd "$(dirname "$0")/../.." && pwd)"
model_path="${MODEL_PATH:-$lightx2v_path/weights/hymotion}"
config_json="${CONFIG_JSON:-$lightx2v_path/configs/hymotion/hymotion.json}"

source "$lightx2v_path/scripts/base/base.sh"
export DTYPE=BF16 SENSITIVE_LAYER_DTYPE=FP32
export PLATFORM="${PLATFORM:-cuda}"
if [[ "$PLATFORM" == cuda ]]; then
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
fi

if [[ -n "$INPUT_TEXT_DIR" ]]; then
    set -- --input_text_dir "$INPUT_TEXT_DIR" "$@"
elif [[ -n "$PROMPT" || $# == 0 ]]; then
    set -- --prompt "${PROMPT:-A person walks forward at a steady pace.}" "$@"
fi
if [[ -n "$SAVE_RESULT_PATH" ]]; then
    set -- --save_result_path "$SAVE_RESULT_PATH" "$@"
elif [[ -n "$OUTPUT_DIR" ]]; then
    set -- --output_dir "$OUTPUT_DIR" "$@"
fi
if [[ -n "$SEED" ]]; then
    set -- --seed "$SEED" "$@"
fi

"${PYTHON_BIN:-python}" -m lightx2v.infer \
    --model_cls hymotion --task t2m --model_path "$model_path" \
    --config_json "$config_json" "$@"
