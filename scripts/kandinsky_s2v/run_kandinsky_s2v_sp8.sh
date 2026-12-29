#!/bin/bash

lightx2v_path=/path/to/LightX2V
model_path=/path/to/Kandinsky-S2V-1.0-Pro-distill-Diffusers

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export DTYPE=BF16
export SENSITIVE_LAYER_DTYPE=FP32
source "$lightx2v_path/scripts/base/base.sh"

torchrun --standalone --nproc_per_node=8 -m lightx2v.infer \
  --model_cls kandinsky_s2v \
  --task s2v \
  --model_path "$model_path" \
  --config_json "$lightx2v_path/configs/kandinsky_s2v/s2v_distill_sp8.json" \
  --image_path "$lightx2v_path/assets/inputs/audio/seko_input.png" \
  --audio_path "$lightx2v_path/assets/inputs/audio/seko_input.mp3" \
  --seed 42 \
  --save_result_path "$lightx2v_path/save_results/kandinsky_s2v_distill_sp8.mp4"
