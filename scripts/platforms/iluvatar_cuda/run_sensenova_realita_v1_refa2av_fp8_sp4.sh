#!/usr/bin/env bash
set -euo pipefail

lightx2v_path="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
model_path="${MODEL_PATH:-/data/modelhub-models/SenseNova-Realita-V1.0@v1}"

# Default to four TG300 cards (0-3). Keep a four-card layout when overriding.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export PLATFORM=iluvatar_cuda
export DTYPE=BF16
export SENSITIVE_LAYER_DTYPE=BF16
export PYTHONPATH="${PYTHONPATH:-}"

source "${lightx2v_path}/scripts/base/base.sh"
export PROFILING_DEBUG_LEVEL=0

: "${MODEL_IMAGE_PATH:?Set MODEL_IMAGE_PATH to the reference image path.}"
: "${MODEL_AUDIO_PATH:?Set MODEL_AUDIO_PATH to the reference audio path.}"

if [[ ! -e "${MODEL_IMAGE_PATH}" ]]; then
  echo "Error: MODEL_IMAGE_PATH does not exist: ${MODEL_IMAGE_PATH}" >&2
  exit 1
fi
if [[ ! -e "${MODEL_AUDIO_PATH}" ]]; then
  echo "Error: MODEL_AUDIO_PATH does not exist: ${MODEL_AUDIO_PATH}" >&2
  exit 1
fi

if [[ -n "${MODEL_PROMPT_FILE:-}" ]]; then
  if [[ ! -f "${MODEL_PROMPT_FILE}" ]]; then
    echo "Error: MODEL_PROMPT_FILE does not exist: ${MODEL_PROMPT_FILE}" >&2
    exit 1
  fi
  prompt="$(<"${MODEL_PROMPT_FILE}")"
elif [[ -n "${PROMPT:-}" ]]; then
  prompt="${PROMPT}"
else
  echo "Error: set MODEL_PROMPT_FILE or PROMPT." >&2
  exit 1
fi

config_json="${lightx2v_path}/configs/platforms/iluvatar_cuda/sensenova_realita_v1_refa2av_fp8_sp4.json"
save_result_path="${SAVE_RESULT_PATH:-${lightx2v_path}/save_results/sensenova_realita_v1_refa2av_fp8_sp4.mp4}"
mkdir -p "$(dirname "${save_result_path}")"

extra_args=()
if [[ -n "${MODEL_MOTIONS_FILE:-}" ]]; then
  if [[ ! -f "${MODEL_MOTIONS_FILE}" ]]; then
    echo "Error: MODEL_MOTIONS_FILE does not exist: ${MODEL_MOTIONS_FILE}" >&2
    exit 1
  fi
  motions="$(python -c 'import json, sys, yaml; print(json.dumps(yaml.safe_load(open(sys.argv[1], encoding="utf-8")), ensure_ascii=False))' "${MODEL_MOTIONS_FILE}")"
  extra_args+=(--motions "${motions}")
fi

python -m torch.distributed.run --standalone --nproc_per_node=4 -m lightx2v.infer \
  --model_cls minimax_h3_causal \
  --task refa2av \
  --model_path "${model_path}" \
  --config_json "${config_json}" \
  --prompt "${prompt}" \
  --image_path "${MODEL_IMAGE_PATH}" \
  --audio_path "${MODEL_AUDIO_PATH}" \
  "${extra_args[@]}" \
  --seed "${SEED:-42}" \
  --num_frames 957 \
  --size 1344 768 \
  --save_result_path "${save_result_path}"
