#!/bin/bash
set -euo pipefail

lightx2v_path="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
model_path="${MODEL_PATH:-${lightx2v_path}/weights/hymotion}"
config_args=()
if [[ -n "${CONFIG_JSON:-}" ]]; then
  config_args=(--config_json "${CONFIG_JSON}")
fi
request_args=()
if [[ -n "${SEED:-}" ]]; then
  request_args=(--seed "${SEED}")
fi
output_dir="${OUTPUT_DIR:-${lightx2v_path}/save_results/hymotion}"

if [[ "${1:-}" == "--help" ]]; then
  echo "Usage: MODEL_PATH=/local/weights PYTHON_BIN=python [PROMPT=...] bash scripts/hymotion/run_hymotion.sh [lightx2v.infer arguments]"
  echo "Runs HY-Motion-1.0 on one NVIDIA, MetaX/Muxi, Cambricon MLU or Ascend NPU device."
  echo "Select PLATFORM=cuda (default), metax_cuda, cambricon_mlu or ascend_npu."
  echo "Defaults come from the model's config.yml; CONFIG_JSON can override sampling settings."
  echo "Text encoders: MODEL_PATH/{Qwen3-8B,clip-vit-large-patch14}, or QWEN_MODEL_PATH and CLIP_MODEL_PATH."
  echo "Required skeleton: MODEL_PATH/assets/dump_wooden, or set HYMOTION_ASSETS_PATH to its parent directory."
  echo "Skeleton files: v_template.bin, j_template.bin, skinWeights.bin, skinIndice.bin, kintree.bin."
  echo "Normalization mean/std are read directly from the HY-Motion checkpoint."
  echo "Outputs: indexed official NPZ files, metadata, returned HTML, and FBX/text when the optional FBX SDK is installed."
  echo "FBX template: MODEL_PATH/assets/wooden_models/boy_Rigging_smplx_tex.fbx, or HYMOTION_FBX_TEMPLATE_PATH."
  echo "Optional source install: pip install '.[hymotion,hymotion-prompt]'; FBX export also needs the Python FBX SDK."
  echo "INPUT_TEXT_DIR=/path/to/user.txt (or JSON/directory) enables native batch input; default is a single PROMPT."
  echo "Batch rewriting needs HYMOTION_PROMPT_MODEL_PATH or HYMOTION_PROMPT_HOST; --disable_rewrite --disable_duration_est bypass it."
  echo "Use --seeds 42 43, --duration 4, --output_filename motion, or --output_format dict as needed."
  exit 0
fi

export PLATFORM="${PLATFORM:-cuda}"
case "${PLATFORM}" in
  cuda) export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" ;;
  metax_cuda)
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${MACA_VISIBLE_DEVICES:-0}}"
    export MACA_VISIBLE_DEVICES="${MACA_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES}}"
    ;;
  cambricon_mlu) export MLU_VISIBLE_DEVICES="${MLU_VISIBLE_DEVICES:-0}" ;;
  ascend_npu) export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0}" ;;
  *) echo "Unsupported HY-Motion PLATFORM=${PLATFORM}" >&2; exit 2 ;;
esac
export PYTHONPATH="${PYTHONPATH:-}"
source "${lightx2v_path}/scripts/base/base.sh"
export DTYPE=BF16
cd -- "${lightx2v_path}"

batch_cli=false
output_cli=false
for argument in "$@"; do
  case "${argument}" in
    --input_text_dir|--input_text_dir=*) batch_cli=true ;;
    --output_dir|--output_dir=*|--save_result_path|--save_result_path=*) output_cli=true ;;
  esac
done
input_args=()
if [[ -n "${INPUT_TEXT_DIR:-}" ]]; then
  input_args+=(--input_text_dir "${INPUT_TEXT_DIR}")
elif [[ "${batch_cli}" == false ]]; then
  input_args=(--prompt "${PROMPT:-A person walks forward at a steady pace.}")
fi
if [[ "${output_cli}" == false ]]; then
  if [[ -n "${SAVE_RESULT_PATH:-}" ]]; then
    input_args+=(--save_result_path "${SAVE_RESULT_PATH}")
  else
    input_args+=(--output_dir "${output_dir}")
  fi
fi

"${PYTHON_BIN:-python}" -m lightx2v.infer \
  --model_cls hymotion \
  --task t2m \
  --model_path "${model_path}" \
  "${config_args[@]}" \
  "${input_args[@]}" \
  "${request_args[@]}" \
  "$@"
