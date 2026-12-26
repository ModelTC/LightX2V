#!/bin/bash
set -eo pipefail

# Set the LightX2V repository and official model paths.
lightx2v_path=/mnt/hdd0_10t/zhangbilang/LightX2V
model_path=/mnt/hdd0_10t/zhangbilang/models/sensenova/SenseNova-Realita-V1.0

global_file=/mnt/hdd0_10t/zhangbilang/minimax_h3_causal/assets/refa2av/global.txt
motion_file=/mnt/hdd0_10t/zhangbilang/minimax_h3_causal/assets/refa2av/motions.yaml
image_path=/mnt/hdd0_10t/zhangbilang/minimax_h3_causal/assets/refa2av/image.png
audio_path=/mnt/hdd0_10t/zhangbilang/minimax_h3_causal/assets/refa2av/audio.wav

export PLATFORM=intel_xpu
export ZE_AFFINITY_MASK=0,1,2,3
source "${lightx2v_path}/scripts/base/base.sh"

# B70 memory transfers and four-card XCCL communication.
export SYCL_UR_USE_LEVEL_ZERO_V2=0
export UR_L0_USM_RESIDENT=1
export UR_L0_USE_COPY_ENGINE=0
export CCL_SYCL_ALLREDUCE_TMP_BUF=1
export PYTORCH_ALLOC_CONF=expandable_segments:False
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_ALLOC_CONF}"

export DTYPE=BF16
export SENSITIVE_LAYER_DTYPE=BF16
export PROFILING_DEBUG_LEVEL=0

# Load the same prompt and frame-based motions as post_refa2av.py.
prompt=$(< "${global_file}")
motions=$(python -c 'import json, sys, yaml; print(json.dumps(yaml.safe_load(open(sys.argv[1], encoding="utf-8")), ensure_ascii=False))' "${motion_file}")

# Resolve the B70 preset's relative FP8 checkpoint paths from the repository root.
cd "${lightx2v_path}"

# Four B70s with FP8 tensor parallelism. --size is HEIGHT WIDTH.
python -m torch.distributed.run --standalone --nproc_per_node=4 -m lightx2v.infer \
  --model_cls minimax_h3_causal \
  --task refa2av \
  --model_path "${model_path}" \
  --config_json "${lightx2v_path}/configs/minimax_h3_causal/b70/refa2av_fp8_tp4.json" \
  --prompt "${prompt}" \
  --image_path "${image_path}" \
  --audio_path "${audio_path}" \
  --motions "${motions}" \
  --seed 42 \
  --num_frames 957 \
  --size 1344 768 \
  --save_result_path "${lightx2v_path}/save_results/refa2av_b70_$(date +%Y%m%d_%H%M%S).mp4"
