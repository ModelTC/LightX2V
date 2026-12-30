#!/bin/bash

# LTX-2.3 Union-Control uses the LTX-2 model directory and the weights in the config.
lightx2v_path=/path/to/LightX2V
model_path=Lightricks/LTX-2
video_path=/path/to/video.mp4
image_path="$lightx2v_path/assets/inputs/imgs/girl.png"
dwpose_ckpt_path=/path/to/dwpose
control="$lightx2v_path/save_results/ltx2_v2av/process_results/pose_skeleton.mp4"

export CUDA_VISIBLE_DEVICES=0
source "$lightx2v_path/scripts/base/base.sh" || exit $?

python "$lightx2v_path/tools/preprocess/ltx_control/prepare_ltx_control.py" \
    --mode pose --hands --face \
    --weights "$dwpose_ckpt_path" \
    --video "$video_path" \
    --reference "$image_path" \
    --area 1280 768 --fps 24 --frames 241 \
    --output "$control" || exit $?

python -m lightx2v.infer \
    --model_cls ltx2 \
    --task v2av \
    --model_path "$model_path" \
    --config_json "$lightx2v_path/configs/ltx2/ltx2_3_v2av_motion_union.json" \
    --image_path "$image_path" \
    --video_path "$control" \
    --mux_audio_video_path "$video_path" \
    --reference_video_strength 1 \
    --image_strength 1.0 \
    --prompt "角色自然地做动作和表情" \
    --save_result_path "$lightx2v_path/save_results/output_lightx2v_ltx2_3_v2av_motion_pose.mp4"
