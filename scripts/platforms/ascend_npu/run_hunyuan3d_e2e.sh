#!/bin/bash

set -euo pipefail

lightx2v_path=/path/to/LightX2V
model_path=/path/to/models/Hunyuan3D-2.1
hy_repo=/path/to/Hunyuan3D-2.1-platform
dino_ckpt_path=/path/to/models/dinov2-giant
python_bin=/path/to/envs/hunyuan3d-ascend/bin/python
shape_dir=/path/to/cache/hunyuan3d/shape

if [[ ! -s "${hy_repo}/hy3dpaint/ckpt/RealESRGAN_x4plus.pth" ]]; then
    echo "Missing RealESRGAN checkpoint: ${hy_repo}/hy3dpaint/ckpt/RealESRGAN_x4plus.pth" >&2
    echo "Download it as documented in ${hy_repo}/README.md." >&2
    exit 1
fi

export PLATFORM=ascend_npu
export ASCEND_RT_VISIBLE_DEVICES=0
export AI_DEVICE=npu
export HF_MODULES_CACHE=/path/to/cache/huggingface/hunyuan3d_ascend_modules
export PYTHONPATH=${PYTHONPATH:-}

source "${lightx2v_path}/scripts/base/base.sh"
export DTYPE=FP16
export PROFILING_DEBUG_LEVEL=1

mkdir -p \
    "${lightx2v_path}/save_results/hunyuan3d" \
    "${shape_dir}" \
    "${HF_MODULES_CACHE}"

echo "=== Step 1/2: shape generation ==="
cd "${shape_dir}"
"${python_bin}" -m lightx2v.infer \
    --model_cls hunyuan3d \
    --task i23d \
    --model_path "${model_path}" \
    --config_json "${lightx2v_path}/configs/platforms/ascend_npu/hunyuan3d_shape.json" \
    --image_path "${hy_repo}/assets/demo.png" \
    --save_result_path "${lightx2v_path}/save_results/hunyuan3d/e2e_shape.glb" \
    --seed 42

test -s "${lightx2v_path}/save_results/hunyuan3d/e2e_shape.glb"
echo "Saved mesh: ${lightx2v_path}/save_results/hunyuan3d/e2e_shape.glb"

echo "=== Step 2/2: mesh texture (paint) ==="
"${python_bin}" "${lightx2v_path}/tools/postprocess/hunyuan3d/paint.py" \
    --hy_repo "${hy_repo}" \
    --model_path "${model_path}" \
    --mesh_path "${lightx2v_path}/save_results/hunyuan3d/e2e_shape.glb" \
    --image_path "${hy_repo}/assets/demo.png" \
    --output "${lightx2v_path}/save_results/hunyuan3d/e2e_textured.glb" \
    --dino_ckpt_path "${dino_ckpt_path}"
