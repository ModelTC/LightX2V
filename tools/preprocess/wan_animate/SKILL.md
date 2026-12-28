---
name: wan-animate
description: Prepare Wan2.2 Animate pose and face videos, retarget motion with optional calibration images, or replace one person with SAM2 masks.
---

# Prepare Wan2.2 Animate inputs

[Preparation script](prepare_wan_animate.py) · [ViTPose](vitpose.py) · [Retargeting](retarget.py) · [Replacement](replacement.py)

For a full run, use the [animation launcher](../../../scripts/wan22/run_wan22_animate.sh) with the four-step LoRA path set in the [4090D preset](../../../configs/wan22/4090/wan22_animate_4090d.json), or the [replacement launcher](../../../scripts/wan22/run_wan22_animate_replace.sh). For existing videos, [check the inference inputs](#pass-the-videos-to-inference). Animate2 accepts the driving video directly.

## Prepare a new clip

Run from the repository root with a fresh output directory. Install ONNX Runtime for your device. Place `det/yolov10m.onnx` and `pose2d/vitpose_h_wholebody.onnx` under `--weights`.

```bash
python tools/preprocess/wan_animate/prepare_wan_animate.py \
  --mode retarget --weights models/Wan2.2-Animate-14B/process_checkpoint \
  --video inputs/motion.mp4 --reference inputs/character.jpg --output out/animate
```

| Mode | Purpose | Canvas aspect ratio |
| --- | --- | --- |
| `retarget` | Match character proportions. The first driving frame and reference must both show a detectable body. | Reference |
| `animate` | Keep the driving skeleton. | Reference |
| `replace` | Preserve the background. Only inference needs the reference image. | Driving video |

`--area` sets a pixel budget. Dimensions round down to multiples of 16. Match the preset's FPS (30 by default). The MLU launchers use `--device cpu --fps 24`. Wan segment length does not cap the clip. Use `--trim-tail` to drop trailing frames without valid poses from all streams.

## Replace one person

Install [SAM 2 with per-object tracking](https://github.com/facebookresearch/sam2/tree/2b90b9f5ceec907a1c18123530e92e794ad901a4) and place `sam2/sam2_hiera_large.pt` under `--weights`. Use CUDA. The [4090 replacement preset](../../../configs/wan22/4090/wan22_animate_replace_4090.json) requires quantized DiT, T5 and CLIP weights.

```bash
python tools/preprocess/wan_animate/prepare_wan_animate.py \
  --mode replace --weights models/Wan2.2-Animate-14B/process_checkpoint \
  --video inputs/motion.mp4 --output out/replace
```

The default grid fills most of the bounding box. Try `--mask-grid 8 16` to preserve more background or `--mask-dilation 7 0` for raw masks. Check the outline when tracking restarts every 400 frames. Frames without a valid pose or mask should retain the original background.

## Pass the videos to inference

Each MP4 is written separately. Give [Wan Animate](../../../lightx2v/models/runners/wan/wan_animate_runner.py) all streams from one successful run and the original character image as `--ref_image_paths`. Enable `replace_flag` only for replacement.

| File | Inference argument | Check |
| --- | --- | --- |
| `src_pose.mp4` | `--pose_video_path` | Correctly oriented skeleton on black |
| `src_face.mp4` | `--face_video_path` | 512×512 face crops, black on missed crops |
| `src_bg.mp4` | `--background_video_path` | Replacement only, black inside the mask |
| `src_mask.mp4` | `--mask_path` | Replacement only, white marks the area to replace |

Verify equal frame counts and FPS across all streams. Pose, background and mask dimensions must match.

## Optional calibration with FLUX

If limb lengths are hard to measure, add `--calibration edits/driver.png edits/character.png` to `retarget`. The edits supply proportions only. The original first frame anchors motion.

For FLUX, load `diffusers.FluxKontextPipeline` with local `FLUX.1-Kontext-dev` weights in BF16 on CUDA. Edit the second frame from [VideoSampler](../video.py) at the same FPS and the reference resized with `resize_by_area` using the same pixel budget and divisor 16. Use `guidance_scale=2.5` and `num_inference_steps=28`. Preserve aspect ratios and check that both subjects face forward with visible limbs.
