#!/bin/bash

# Hunyuan3D-2.1 end-to-end inference on MetaX:
# reference image -> shape mesh -> textured mesh.

set -euo pipefail

lightx2v_path=/path/to/LightX2V
model_path=/path/to/models/Hunyuan3D-2.1
hy_repo=/path/to/Hunyuan3D-2.1-platform
dino_ckpt_path=/path/to/models/dinov2-giant
realesrgan_ckpt_path=${model_path}/RealESRGAN_x4plus.pth
python_bin=/path/to/conda/bin/python
export MACA_PATH=/path/to/maca-3.7.1

# For MCTlass MoE, use hunyuan3d_shape_mctlass_moe.json and set DTYPE=BF16 below.
shape_config=${lightx2v_path}/configs/platforms/metax/hunyuan3d_shape.json

if [[ ! -x "${python_bin}" ]]; then
    echo "Missing base Python: ${python_bin}" >&2
    exit 1
fi

if [[ ! -x "${hy_repo}/build_metax.sh" ]]; then
    echo "Missing MetaX build script: ${hy_repo}/build_metax.sh" >&2
    exit 1
fi

if [[ ! -s "${realesrgan_ckpt_path}" ]]; then
    echo "Missing RealESRGAN checkpoint: ${realesrgan_ckpt_path}" >&2
    exit 1
fi

if [[ ! -s "${shape_config}" ]]; then
    echo "Missing Hunyuan3D shape config: ${shape_config}" >&2
    exit 1
fi

export PLATFORM=metax_cuda
export CUDA_VISIBLE_DEVICES=0
export AI_DEVICE=cuda
export PATH=$(dirname "${python_bin}"):${MACA_PATH}/bin:${PATH}
torch_lib=$("${python_bin}" -c 'import os, torch; print(os.path.join(os.path.dirname(torch.__file__), "lib"))')
export LD_LIBRARY_PATH=${torch_lib}:${MACA_PATH}/lib:${MACA_PATH}/mxgpu_llvm/lib:${LD_LIBRARY_PATH:-}
export PYTORCH_DEFAULT_NCHW=1
export HF_MODULES_CACHE=/path/to/cache/huggingface/hunyuan3d_metax_modules
export PYTHONPATH=${hy_repo}/hy3dpaint:${hy_repo}/hy3dpaint/custom_rasterizer:${PYTHONPATH:-}

extension_suffix=$("${python_bin}" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
rasterizer_extension=${hy_repo}/hy3dpaint/custom_rasterizer/custom_rasterizer_kernel${extension_suffix}
inpaint_extension=${hy_repo}/hy3dpaint/DifferentiableRenderer/mesh_inpaint_processor${extension_suffix}

if [[ ! -s "${rasterizer_extension}" || ! -s "${inpaint_extension}" ]]; then
    echo "=== Building Hunyuan3D MetaX extensions with the container base environment ==="
    HUNYUAN3D_PYTHON=${python_bin} "${hy_repo}/build_metax.sh"
fi

source "${lightx2v_path}/scripts/base/base.sh"
export DTYPE=FP16

mkdir -p "${lightx2v_path}/save_results/hunyuan3d-metax" "${HF_MODULES_CACHE}"

echo "=== Step 1/2: shape generation on MetaX ==="
"${python_bin}" -m lightx2v.infer \
    --model_cls hunyuan3d \
    --task i23d \
    --model_path "${model_path}" \
    --config_json "${shape_config}" \
    --image_path "${hy_repo}/assets/demo.png" \
    --save_result_path "${lightx2v_path}/save_results/hunyuan3d-metax/shape.glb" \
    --seed 42

test -s "${lightx2v_path}/save_results/hunyuan3d-metax/shape.glb"
echo "Saved mesh: ${lightx2v_path}/save_results/hunyuan3d-metax/shape.glb"

echo "=== Step 2/2: mesh texture generation on MetaX ==="
"${python_bin}" "${lightx2v_path}/tools/postprocess/hunyuan3d/paint.py" \
    --hy_repo "${hy_repo}" \
    --model_path "${model_path}" \
    --mesh_path "${lightx2v_path}/save_results/hunyuan3d-metax/shape.glb" \
    --image_path "${hy_repo}/assets/demo.png" \
    --output "${lightx2v_path}/save_results/hunyuan3d-metax/textured.glb" \
    --dino_ckpt_path "${dino_ckpt_path}" \
    --realesrgan_ckpt_path "${realesrgan_ckpt_path}"
