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
save_result_path="${SAVE_RESULT_PATH:-${lightx2v_path}/save_results/hymotion/result.npz}"

if [[ "${1:-}" == "--help" ]]; then
  echo "Usage: MODEL_PATH=/local/weights PYTHON_BIN=python [PROMPT=...] bash scripts/hymotion/run_hymotion.sh [lightx2v.infer arguments]"
  echo "Runs HY-Motion-1.0 inference on a single NVIDIA A100."
  echo "Defaults come from the model's config.yml; CONFIG_JSON can override sampling settings."
  echo "Text encoders: MODEL_PATH/{Qwen3-8B,clip-vit-large-patch14}, or QWEN_MODEL_PATH and CLIP_MODEL_PATH."
  echo "Required skeleton: MODEL_PATH/assets/dump_wooden, or set HYMOTION_ASSETS_PATH to its parent directory."
  echo "Skeleton files: v_template.bin, j_template.bin, skinWeights.bin, skinIndice.bin, kintree.bin."
  echo "Normalization mean/std are read directly from the HY-Motion checkpoint."
  exit 0
fi

export PLATFORM=cuda
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONPATH="${PYTHONPATH:-}"
source "${lightx2v_path}/scripts/base/base.sh"
export DTYPE=BF16
mkdir -p -- "$(dirname -- "${save_result_path}")"
cd -- "${lightx2v_path}"

"${PYTHON_BIN:-python}" -m lightx2v.infer \
  --model_cls hymotion \
  --task t2m \
  --model_path "${model_path}" \
  "${config_args[@]}" \
  --prompt "${PROMPT:-A person walks forward at a steady pace.}" \
  --save_result_path "${save_result_path}" \
  "${request_args[@]}" \
  "$@"
