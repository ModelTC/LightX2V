#!/bin/bash

lightx2v_path=/path/to/LightX2V
model_path=/path/to/SekoTalk-v2.5-bf16-step4-dummy
# Export the DiT and audio adapter once.
# python "${lightx2v_path}/tools/convert/export_dummy_meta/export_dummy_meta.py" --source /path/to/SekoTalk-v2.5-bf16-step4 --output "$model_path"
# Copy config.json and the google/umt5-xxl/ tokenizer into the dummy model directory.
# Keep HuBERT's config.json and preprocessor_config.json in TencentGameMate-chinese-hubert-large/.

export CUDA_VISIBLE_DEVICES=7

# set environment variables
source ${lightx2v_path}/scripts/base/base.sh


python -m lightx2v.infer \
--model_cls seko_talk \
--task s2v \
--model_path $model_path \
--config_json ${lightx2v_path}/configs/seko_talk/seko_talk_01_base_dummy.json \
--prompt  "The video features a male speaking to the camera with arms spread out, a slightly furrowed brow, and a focused gaze." \
--image_path ${lightx2v_path}/assets/inputs/audio/seko_input.png \
--audio_path ${lightx2v_path}/assets/inputs/audio/seko_input.mp3 \
--save_result_path ${lightx2v_path}/save_results/output_lightx2v_seko_talk.mp4
