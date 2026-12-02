#!/bin/bash
set -euo pipefail

lightx2v_path="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
model_path="${MODEL_PATH:-${lightx2v_path}/weights/trellis2}"
if [[ "${1:-}" == "--help" ]]; then
  echo "Usage: MODEL_PATH=/path/to/weights INPUT_PATH=/path/to/image bash scripts/trellis2/run_trellis2.sh [inference arguments]"
  echo "Modes: --pipeline_type 512|1024|1024_cascade|1536_cascade"
  echo "See scripts/trellis2/README.md for weights, environment and outputs."
  exit 0
fi
input_path="${INPUT_PATH:?Set INPUT_PATH to an input image}"
save_result_path="${SAVE_RESULT_PATH:-${lightx2v_path}/save_results/trellis2/result.glb}"

export PLATFORM="${PLATFORM:-cuda}"
export PYTHONPATH="${PYTHONPATH:-}"
source "${lightx2v_path}/scripts/base/base.sh"
export DTYPE=BF16
cd -- "${lightx2v_path}"

python -m lightx2v.infer \
  --model_cls trellis2 --task i23d --model_path "${model_path}" \
  --image_path "${input_path}" --save_result_path "${save_result_path}" \
  --seed "${SEED:-42}" "$@"
