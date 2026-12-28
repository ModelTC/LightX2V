#!/bin/bash

lightx2v_path=/path/to/LightX2V
model_path=/path/to/Wan2.2-Animate-14B
video_path=/path/to/video.mp4
refer_path=/path/to/ref.png
conditions="$lightx2v_path/save_results/animate/process_results"

export PLATFORM=cambricon_mlu
export MLU_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTORCH_MLU_ALLOC_CONF=expandable_segments:True
export LD_LIBRARY_PATH=/usr/local/neuware/lib64:${LD_LIBRARY_PATH}
source "$lightx2v_path/scripts/base/base.sh" || exit $?

python "$lightx2v_path/tools/preprocess/wan_animate/prepare_wan_animate.py" \
    --mode retarget \
    --weights "$model_path/process_checkpoint" \
    --video "$video_path" \
    --reference "$refer_path" \
    --fps 24 \
    --device cpu \
    --output "$conditions" || exit $?

torchrun --nproc_per_node=2 -m lightx2v.infer \
    --model_cls wan2.2_animate \
    --task animate \
    --model_path "$model_path" \
    --config_json "$lightx2v_path/configs/platforms/mlu/wan_animate_dist.json" \
    --pose_video_path "$conditions/src_pose.mp4" \
    --face_video_path "$conditions/src_face.mp4" \
    --ref_image_paths "$refer_path" \
    --prompt "视频中的人在做动作" \
    --save_result_path "$lightx2v_path/save_results/output_lightx2v_wan22_animate_dist.mp4"
