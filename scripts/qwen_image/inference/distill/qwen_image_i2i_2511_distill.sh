#!/bin/bash

# set path firstly
lightx2v_path=/path/to/LightX2V
model_path=/path/to/Qwen-Image-Edit-2511

export CUDA_VISIBLE_DEVICES=0

# set environment variables
source ${lightx2v_path}/scripts/base/base.sh
export LORA_DTYPE="${LORA_DTYPE:-FP32}"


python -m lightx2v.infer \
    --model_cls qwen_image \
    --task i2i \
    --model_path $model_path \
    --config_json ${lightx2v_path}/configs/qwen_image/online/qwen_image_i2i_2511_4090d.json \
    --prompt "Change the person to a standing position, bending over to hold the dog's front paws." \
    --image_path /path/to/ref_1.webp \
    --save_result_path ${lightx2v_path}/save_results/qwen_image_i2i_2511_distill.png \
    --seed 0
