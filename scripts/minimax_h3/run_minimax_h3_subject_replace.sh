#!/usr/bin/env bash
set -eo pipefail

# Replace the corresponding subjects and keep everything else in place.
lightx2v_path="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
model_path="${H3_MODEL_PATH:?Set H3_MODEL_PATH to your prepared H3 checkpoint directory}"
source "$lightx2v_path/scripts/base/base.sh"
export DTYPE=BF16 SENSITIVE_LAYER_DTYPE=BF16

python -m lightx2v.infer \
  --model_cls minimax_h3_subject_replace --model-variant ref2av --task ref2av \
  --model_path "$model_path" \
  --config_json "$lightx2v_path/configs/minimax_h3/minimax_h3_subject_replace.json" \
  "$@"
