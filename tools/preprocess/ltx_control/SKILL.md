---
name: ltx-control
description: Prepare LTX-2.3 v2av IC-LoRA control videos with DWPose or Canny. Match timing and audio, or adapt the frame transform for depth and previews.
---

# Prepare an LTX-2.3 control video

[Preparation script](prepare_ltx_control.py) · [DWPose](dwpose.py) · [Video helpers](../video.py) · [Motion launcher](../../../scripts/ltx2/ltx2_3/run_ltx2_3_v2av_motion_pose.sh)

Match the control type to the IC-LoRA. [Reuse a compatible MP4](#run-inference) or run a command below from the repository root with a fresh output path.

## Transfer motion with DWPose

Install ONNX Runtime for your device and place the [DWPose weights](https://huggingface.co/yzd-v/DWPose) under `--weights` as `det/yolox_l.onnx` and `pose2d/dw-ll_ucoco_384.onnx`.

```bash
python tools/preprocess/ltx_control/prepare_ltx_control.py \
  --mode pose --weights models/dwpose --video inputs/motion.mp4 \
  --reference inputs/character.jpg --area 1280 768 --fps 24 --frames 241 \
  --hands --face --output out/pose.mp4
```

DWPose draws all detected people on black. Frames without detections stay black.

## Preserve outlines with Canny

Use an edge-compatible adapter such as [Union-Control](../../../configs/ltx2/ltx2_3_v2av_motion_union.json). Canny needs no pose weights. Try `--blur 0` for fine edges or raise `--thresholds LOW HIGH` to reduce clutter.

```bash
python tools/preprocess/ltx_control/prepare_ltx_control.py \
  --mode canny --video inputs/motion.mp4 --reference inputs/character.jpg \
  --area 1280 768 --fps 24 --frames 241 --output out/edges.mp4
```

## Run inference

- The canvas takes its aspect ratio from `--reference` or, if omitted, the driving video. `--area` sets the pixel budget. Dimensions round down to multiples of 32. Frames use black padding.
- Match `--fps` and `--frames` to the preset. The [condition reader](../../../lightx2v/models/networks/ltx2/media.py) reads sequentially, so a rate mismatch changes motion speed.
- Full clips round to the nearest `8k + 1` frames. Positive limits round down. A 96-frame clip yields 97 frames by default or 89 with `--frames 96`.
- Pass the silent control MP4 as `--video_path` and the original image as `--image_path`. To replace generated audio, pass the driving clip as `--mux_audio_video_path`. A short audio track can truncate the output.

## Other controls and previews

Load models once. The transform takes one RGB uint8 frame and returns the same size and format.

```python
from tools.preprocess.ltx_control.prepare_ltx_control import prepare_control_video

prepare_control_video("inputs/motion.mp4", "out/custom.mp4", transform,
                      reference="inputs/character.jpg", area=(1280, 768),
                      fps=24, num_frames=-1)
```

**Pose preview.** Copy the frame to `canvas`. For each `points, scores` pair in `zip(*detector.detect(frame))`, call `draw_person(canvas, np.column_stack((points, scores)), include_hands=True, include_face=True)`. Save the preview separately.

**Depth.** Check the adapter's depth polarity and scale. For [MiDaS small](https://github.com/isl-org/MiDaS/blob/master/hubconf.py), apply `transforms.small_transform` to RGB, run `MiDaS_small` and resize depth with bicubic interpolation and `align_corners=False`. For per-frame contrast, map the range to 0–255, use black for ranges below `1e-6` and repeat across three channels. Check for flicker.
