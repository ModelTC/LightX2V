#!/bin/bash
set -euo pipefail

lightx2v_path="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
export PLATFORM=ascend_npu
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export SAVE_RESULT_PATH="${SAVE_RESULT_PATH:-${lightx2v_path}/../outputs/vggt/reconstruction.npz}"
source "${lightx2v_path}/scripts/vggt/run_vggt.sh"
