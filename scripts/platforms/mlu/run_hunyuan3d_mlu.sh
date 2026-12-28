#!/usr/bin/env bash

export LIGHTX2V_PATH=/path/to/LightX2V
export MODEL_PATH=/path/to/models/Hunyuan3D-2.1
export HY_REPO=/path/to/Hunyuan3D-2.1-platform
export DINO_PATH=/path/to/models/dinov2-giant
export HY_ENV=/path/to/envs/hunyuan3d-mlu
export HY_PY="${HY_ENV}/bin/python"

torch_packages=/path/to/envs/pytorch_infer/lib/python3.10/site-packages
export NEUWARE_HOME=/path/to/neuware
export PATH="${NEUWARE_HOME}/bin:${HY_ENV}/bin:${PATH}"
export LD_LIBRARY_PATH="${NEUWARE_HOME}/lib64:${NEUWARE_HOME}/lib:${torch_packages}/torch/lib:${torch_packages}/torch_mlu/csrc/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

unset CN_VISIBLE_DEVICES
export MLU_VISIBLE_DEVICES=0
export AI_DEVICE=mlu:0
export PLATFORM=cambricon_mlu
export TORCH_BANG_ARCH_LIST=5.0

export PYTHONPATH="${LIGHTX2V_PATH}${PYTHONPATH:+:${PYTHONPATH}}"
export XDG_CACHE_HOME=/path/to/cache
export HF_HOME="${XDG_CACHE_HOME}/huggingface"
export HF_MODULES_CACHE="${XDG_CACHE_HOME}/hunyuan3d-mlu/modules"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

export DTYPE=FP16
export SENSITIVE_LAYER_DTYPE=None
export PYTORCH_MLU_ALLOC_CONF=expandable_segments:True

# Sourcing only prepares the build/runtime environment. Executing starts the
# complete Shape + Paint pipeline.
if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
    return 0
fi

set -euo pipefail

mkdir -p "${LIGHTX2V_PATH}/save_results/hunyuan3d-mlu"

echo "=== Step 1/2: Shape on ${AI_DEVICE} ==="
"${HY_PY}" -m lightx2v.infer \
    --model_cls hunyuan3d \
    --task i23d \
    --model_path "${MODEL_PATH}" \
    --config_json "${LIGHTX2V_PATH}/configs/platforms/mlu/hunyuan3d_shape_mlu.json" \
    --image_path "${HY_REPO}/assets/demo.png" \
    --save_result_path "${LIGHTX2V_PATH}/save_results/hunyuan3d-mlu/shape.glb" \
    --seed 42

echo "=== Step 2/2: Paint on ${AI_DEVICE} ==="
"${HY_PY}" -u "${LIGHTX2V_PATH}/tools/postprocess/hunyuan3d/paint.py" \
    --model_path "${MODEL_PATH}" \
    --hy_repo "${HY_REPO}" \
    --mesh_path "${LIGHTX2V_PATH}/save_results/hunyuan3d-mlu/shape.glb" \
    --image_path "${HY_REPO}/assets/demo.png" \
    --output "${LIGHTX2V_PATH}/save_results/hunyuan3d-mlu/textured.glb" \
    --dino_ckpt_path "${DINO_PATH}"
