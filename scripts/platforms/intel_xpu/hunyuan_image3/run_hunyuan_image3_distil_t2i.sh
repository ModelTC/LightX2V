#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "${SCRIPT_DIR}/../../../.." && pwd)

lightx2v_path=${LIGHTX2V_PATH:-${REPO_ROOT}}
model_path=${MODEL_PATH:-${MODELS_DIR:-/data/models}/HunyuanImage-3.0-Instruct-Distil}
config_json=${CONFIG_JSON:-${lightx2v_path}/configs/platforms/intel_xpu/hunyuan_image3/hunyuan_image3_distil_t2i.json}
output_path=${OUTPUT_PATH:-${lightx2v_path}/save_results/output_hunyuan_image3_distil_t2i.png}
mkdir -p "$(dirname -- "${output_path}")"

[[ -d "${model_path}" ]] || { echo "Model directory not found: ${model_path}" >&2; exit 1; }
[[ -f "${config_json}" ]] || { echo "Config file not found: ${config_json}" >&2; exit 1; }

export ZE_AFFINITY_MASK=${ZE_AFFINITY_MASK:-0}
export PLATFORM=${PLATFORM:-intel_xpu}
export PYTHONFAULTHANDLER=${PYTHONFAULTHANDLER:-1}
export PYTHONPATH=${PYTHONPATH:-}

source "${lightx2v_path}/scripts/base/base.sh"

python -m lightx2v.infer \
  --model_cls hunyuan_image3 \
  --task t2i \
  --model_path "${model_path}" \
  --config_json "${config_json}" \
  --prompt "${PROMPT:-A cinematic portrait of an astronaut resting in a sunlit greenhouse, orchids in the foreground.}" \
  --seed "${SEED:-1234}" \
  --save_result_path "${output_path}"
