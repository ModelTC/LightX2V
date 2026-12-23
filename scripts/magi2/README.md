# MAGI-2-preview

[English](README.md) | [简体中文](README_zh.md)

Set `lightx2v_path`, `model_path`, and `CUDA_VISIBLE_DEVICES` in the selected script. Commands below use repository-relative paths; absolute script paths also work.

## Environment and weights

Complete the [environment setup](../../docs/EN/source/getting_started/quickstart.md) and download the model weights:

```bash
hf download sand-ai/MAGI-2-preview --local-dir /path/to/MAGI-2-preview
```

Keep `model_path` pointed at the downloaded `MAGI-2-preview` directory.

## Basic tasks

| Task | Script | Config |
| --- | --- | --- |
| Text to audio-video (`t2av`) | [run_magi2_preview_t2av_8gpu.sh](run_magi2_preview_t2av_8gpu.sh) | [magi2_preview_8gpu_cfg2_sp4_ep4.json](../../configs/magi2/magi2_preview_8gpu_cfg2_sp4_ep4.json) |
| Image-text to audio-video (`i2av`) | [run_magi2_preview_i2av_8gpu.sh](run_magi2_preview_i2av_8gpu.sh) | [magi2_preview_8gpu_cfg2_sp4_ep4.json](../../configs/magi2/magi2_preview_8gpu_cfg2_sp4_ep4.json) |

```bash
bash scripts/magi2/run_magi2_preview_t2av_8gpu.sh
bash scripts/magi2/run_magi2_preview_i2av_8gpu.sh
```

Edit prompts, input image paths, seed, and output paths in the script; edit inference settings in the JSON selected by `--config_json`. Always keep `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (already set in `scripts/base/base.sh`) for 80 GB GPUs.

## Server and requests

Edit `lightx2v_path` and `model_path` in [start_server_preview_8gpu.sh](server/start_server_preview_8gpu.sh), then start the 8-GPU HTTP server:

```bash
bash scripts/magi2/server/start_server_preview_8gpu.sh
```

Submit `t2av` or `i2av` requests:

```bash
python scripts/magi2/server/post_t2av.py --output ./magi2_t2av.mp4
python scripts/magi2/server/post_i2av.py --image assets/inputs/imgs/img_0.jpg --output ./magi2_i2av.mp4
```
