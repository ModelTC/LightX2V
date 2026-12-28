#!/bin/bash

lightx2v_path=/path/to/LightX2V
model_path=/path/to/Wan2.2-Animate-14B
video_path=/path/to/video.mp4
refer_path=/path/to/ref.png
conditions="$lightx2v_path/save_results/replace/process_results"

export CUDA_VISIBLE_DEVICES=0
source "$lightx2v_path/scripts/base/base.sh" || exit $?

python "$lightx2v_path/tools/preprocess/wan_animate/prepare_wan_animate.py" \
    --mode replace \
    --weights "$model_path/process_checkpoint" \
    --video "$video_path" \
    --output "$conditions" || exit $?

python -m lightx2v.infer \
    --model_cls wan2.2_animate \
    --task animate \
    --model_path "$model_path" \
    --config_json "$lightx2v_path/configs/wan22/4090/wan22_animate_replace_4090.json" \
    --pose_video_path "$conditions/src_pose.mp4" \
    --face_video_path "$conditions/src_face.mp4" \
    --ref_image_paths "$refer_path" \
    --background_video_path "$conditions/src_bg.mp4" \
    --mask_path "$conditions/src_mask.mp4" \
    --prompt "视频中的人在做动作" \
    --save_result_path "$lightx2v_path/save_results/output_lightx2v_wan22_replace.mp4"
