#!/bin/bash
set -euo pipefail

lightx2v_path="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
model_path="${MODEL_PATH:-${lightx2v_path}/weights/trellis2}"

export PLATFORM="${PLATFORM:-cuda}"
export PYTHONPATH="${PYTHONPATH:-}"
source "${lightx2v_path}/scripts/base/base.sh"
export DTYPE=BF16
cd -- "${lightx2v_path}"

python -m lightx2v.server \
  --model_cls trellis2 \
  --task i23d \
  --model_path "${model_path}" \
  --host "${HOST:-0.0.0.0}" \
  --port "${PORT:-8000}" \
  "$@"
