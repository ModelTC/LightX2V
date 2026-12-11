#!/bin/bash
set -euo pipefail

lightx2v_path="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
model_path="${MODEL_PATH:-${lightx2v_path}/weights/sdxl}"
config_args=()
if [[ -n "${CONFIG_JSON:-}" ]]; then
  config_args=(--config_json "${CONFIG_JSON}")
fi
request_args=()
if [[ -n "${SEED:-}" ]]; then
  request_args=(--seed "${SEED}")
fi
save_result_path="${SAVE_RESULT_PATH:-${lightx2v_path}/save_results/sdxl/result.png}"

if [[ "${1:-}" == "--help" ]]; then
  echo "Usage: MODEL_PATH=/local/weights PYTHON_BIN=python [PROMPT=...] bash scripts/sdxl/run_sdxl.sh [lightx2v.infer arguments]"
  echo "Preparation: scripts/sdxl/README.md; status: implemented on A100"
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
  --model_cls sdxl \
  --task t2i \
  --model_path "${model_path}" \
  "${config_args[@]}" \
  --prompt "${PROMPT:-A red apple on a wooden table, studio photograph.}" \
  --save_result_path "${save_result_path}" \
  "${request_args[@]}" \
  "$@"
