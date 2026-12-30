#!/usr/bin/env bash
torchrun --standalone --nproc-per-node=1 train.py --config "${1:-configs/train/d_opsd/z_image_turbo.yaml}"
