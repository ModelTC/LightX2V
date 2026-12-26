#!/bin/bash
set -euo pipefail
lightx2v_path="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
export PLATFORM=ascend_npu
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0}"
export SAVE_RESULT_PATH="${SAVE_RESULT_PATH:-${lightx2v_path}/save_results/trellis2/result.npz}"
exec bash "${lightx2v_path}/scripts/trellis2/run_trellis2.sh" "$@"
