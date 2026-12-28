#!/bin/bash
set -e

# Set the Animate-14B paths below and the 4-step LoRA path in the 4090D config.
lightx2v_path=/path/to/LightX2V
model_path=/path/to/Wan2.2-Animate-14B
video_path=/path/to/video.mp4
refer_path=/path/to/ref.png

export CUDA_VISIBLE_DEVICES=0

# set environment variables
source ${lightx2v_path}/scripts/base/base.sh
export LORA_DTYPE="${LORA_DTYPE:-FP32}"

# process
python ${lightx2v_path}/tools/preprocess/preprocess_data.py \
    --ckpt_path ${model_path}/process_checkpoint \
    --video_path $video_path  \
    --refer_path $refer_path \
    --save_path ${lightx2v_path}/save_results/animate/process_results \
    --resolution_area 1280 720 \
    --retarget_flag

python -m lightx2v.infer \
--model_cls wan2.2_animate \
--task animate \
--model_path $model_path \
--config_json ${lightx2v_path}/configs/wan22/online/wan22_animate_4090d.json \
--pose_video_path ${lightx2v_path}/save_results/animate/process_results/src_pose.mp4 \
--face_video_path ${lightx2v_path}/save_results/animate/process_results/src_face.mp4 \
--ref_image_paths ${lightx2v_path}/save_results/animate/process_results/src_ref.png \
--prompt "视频中的人在做动作" \
--save_result_path ${lightx2v_path}/save_results/output_lightx2v_wan22_animate.mp4
