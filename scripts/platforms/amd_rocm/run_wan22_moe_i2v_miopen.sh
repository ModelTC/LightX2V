#!/usr/bin/env bash

set -euo pipefail

mode="${1:-run}"
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
lightx2v_path="${lightx2v_path:-$(cd "${script_dir}/../../.." && pwd)}"
model_path="${model_path:-${MODEL_PATH:-}}"

if [[ -z "${model_path}" ]]; then
    echo "Set model_path or MODEL_PATH to the Wan2.2-I2V-A14B directory." >&2
    exit 1
fi

export PLATFORM=amd_rocm
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${HIP_VISIBLE_DEVICES}}"
export PYTHONPATH="${PYTHONPATH:-}"
export LIGHTX2V_VAE_CONV3D_BACKEND=miopen
export MIOPEN_USER_DB_PATH="${MIOPEN_USER_DB_PATH:-${HOME}/.cache/lightx2v/miopen/wan22_moe_i2v}"
mkdir -p "${MIOPEN_USER_DB_PATH}"

case "${mode}" in
    tune)
        export MIOPEN_FIND_ENFORCE=3
        echo "First-use MIOpen tuning; this run is expected to be slow."
        ;;
    run)
        unset MIOPEN_FIND_ENFORCE
        echo "Reusing the MIOpen user database from the tuning run."
        ;;
    *)
        echo "Usage: $0 [tune|run]" >&2
        exit 2
        ;;
esac

echo "MIOPEN_USER_DB_PATH=${MIOPEN_USER_DB_PATH}"
source "${lightx2v_path}/scripts/base/base.sh"

python -m lightx2v.infer \
    --model_cls wan2.2_moe \
    --task i2v \
    --model_path "${model_path}" \
    --config_json "${CONFIG_JSON:-${lightx2v_path}/configs/wan22/wan_moe_i2v.json}" \
    --prompt "Summer beach vacation style, a white cat wearing sunglasses sits on a surfboard. The fluffy-furred feline gazes directly at the camera with a relaxed expression. Blurred beach scenery forms the background featuring crystal-clear waters, distant green hills, and a blue sky dotted with white clouds. The cat assumes a naturally relaxed posture, as if savoring the sea breeze and warm sunlight. A close-up shot highlights the feline's intricate details and the refreshing atmosphere of the seaside." \
    --negative_prompt "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走" \
    --image_path "${IMAGE_PATH:-${lightx2v_path}/assets/inputs/imgs/img_0.jpg}" \
    --save_result_path "${SAVE_RESULT_PATH:-${lightx2v_path}/save_results/output_lightx2v_wan22_moe_i2v_miopen.mp4}"
