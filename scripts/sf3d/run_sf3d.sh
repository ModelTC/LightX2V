#!/bin/bash
set -euo pipefail

lightx2v_path="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
model_path="${MODEL_PATH:-${lightx2v_path}/weights/sf3d}"
config_args=()
if [[ -n "${CONFIG_JSON:-}" ]]; then
  config_args=(--config_json "${CONFIG_JSON}")
fi
request_args=()
if [[ -n "${SEED:-}" ]]; then
  request_args=(--seed "${SEED}")
fi
save_result_path="${SAVE_RESULT_PATH:-${lightx2v_path}/save_results/sf3d/result.glb}"

if [[ "${1:-}" == "--help" ]]; then
  echo "Usage: MODEL_PATH=/local/weights PYTHON_BIN=python [INPUT_PATH=one-image] bash scripts/sf3d/run_sf3d.sh [lightx2v.infer arguments]"
  echo "Preparation: scripts/sf3d/README.md (NVIDIA, MLU, MetaX, Ascend)"
  exit 0
fi

export PLATFORM="${PLATFORM:-cuda}"
if [[ "$PLATFORM" == cuda || "$PLATFORM" == metax_cuda ]]; then
  export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
fi
export PYTHONPATH="${PYTHONPATH:-}"
source "${lightx2v_path}/scripts/base/base.sh"
export DTYPE=BF16
mkdir -p -- "$(dirname -- "${save_result_path}")"
cd -- "${lightx2v_path}"

"${PYTHON_BIN:-python}" -m lightx2v.infer \
  --model_cls sf3d \
  --task i23d \
  --model_path "${model_path}" \
  "${config_args[@]}" \
  --image_path "${INPUT_PATH:?Set INPUT_PATH to one image}" \
  --save_result_path "${save_result_path}" \
  "${request_args[@]}" \
  "$@"
