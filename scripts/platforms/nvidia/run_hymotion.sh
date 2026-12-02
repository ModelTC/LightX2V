#!/bin/bash
set -euo pipefail

lightx2v_path="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
model_path="${MODEL_PATH:-${lightx2v_path}/weights/hymotion}"
config_json="${CONFIG_JSON:-${lightx2v_path}/configs/platforms/nvidia/hymotion_t2m_bf16.json}"
save_result_path="${SAVE_RESULT_PATH:-${lightx2v_path}/save_results/hymotion/result.npz}"

if [[ "${1:-}" == "--help" ]]; then
  echo "Usage: MODEL_PATH=/local/weights PYTHON_BIN=python [PROMPT=...] bash scripts/platforms/nvidia/run_hymotion.sh [lightx2v.infer arguments]"
  echo "Runs HY-Motion-1.0 inference on a single NVIDIA A100."
  echo "Required inputs: MODEL_PATH/assets/{stats,dump_wooden}, or set HYMOTION_ASSETS_PATH."
  echo "stats: Mean.npy, Std.npy; dump_wooden: v_template.bin, j_template.bin, skinWeights.bin, skinIndice.bin, kintree.bin."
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
  --config_json "${config_json}" \
  --prompt "${PROMPT:-A person walks forward at a steady pace.}" \
  --save_result_path "${save_result_path}" \
  --seed "${SEED:-42}" \
  "$@"
