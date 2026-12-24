# SenseNova-Realita-V1.0

[English](README.md) | [简体中文](README_zh.md)

Use `--model_cls minimax_h3_causal` for both tasks. Both accept a reference image and motion prompts. `refa2av` generates video and speech from reference audio. `refa2v` uses the input audio to drive the video.

## Setup

| Weights | Path |
| --- | --- |
| [Official model](https://huggingface.co/sensenova/SenseNova-Realita-V1.0) | Set `model_path` in the scripts to the full model directory, e.g. `/data/models/sensenova/SenseNova-Realita-V1.0`. |
| [LightX2V FP8](https://huggingface.co/lightx2v/SenseNova-Realita-V1.0-FP8) (**highly recommended**) | Set `dit_quantized_ckpt`, `text_encoder_quantized_ckpt` and `video_vae_quantized_ckpt` to their absolute file paths in the FP8 config. |
| [LightX2V GGUF](https://huggingface.co/lightx2v/SenseNova-Realita-V1.0-GGUF) | Choose Q4_0, Q6_K or Q8_0. Use absolute paths to load the matching weight files from `dit/`, `text_encoder/` and `video_vae/`. |

Download the example inputs for your task from [refa2av](https://github.com/ModelTC/lightx2v_examples/tree/main/refa2av) or [refa2v](https://github.com/ModelTC/lightx2v_examples/tree/main/refa2v). Set the input paths in the CLI or POST script to the downloaded files. Set `lightx2v_path` to the repository root and run the commands there.

Choose the [H100 presets (BF16 SP8 or FP8 SP4)](../../configs/minimax_h3_causal/h100) or the RTX 5090 presets for [FP8](../../configs/minimax_h3_causal/5090) or [GGUF](../../configs/minimax_h3_causal/5090/gguf). For the four-GPU H100 SP4 preset, select four GPUs in `CUDA_VISIBLE_DEVICES` and set `--nproc_per_node=4`.

For one RTX 5090 (32 GB), select the FP8 preset for [refa2av](../../configs/minimax_h3_causal/5090/refa2av_fp8_1gpu.json) or [refa2v](../../configs/minimax_h3_causal/5090/refa2v_fp8_1gpu.json). In the launcher, set `CUDA_VISIBLE_DEVICES=0` and point `--config_json` to the selected preset. Replace the distributed launch command with `python -m lightx2v.infer` for offline inference or `python -m lightx2v.server` for the HTTP server. Keep the task arguments that follow. Both presets offload DiT and text encoder weights by block.

## AdaLN cache

The presets enable AdaLN caching. Before the first run of each task, set `model_path`, `--task` and `--config_json` in the [cache script](../../tools/cache_minimax_h3_adaln/run_cache_minimax_h3_causal_adaln.sh) to match inference. Build the cache once on a single GPU.

```bash
bash tools/cache_minimax_h3_adaln/run_cache_minimax_h3_causal_adaln.sh
```

## Offline CLI inference

Run the script for your task. Both default to BF16 with SP8 on eight H100 GPUs and write an MP4 to `save_results/`.

```bash
bash scripts/minimax_h3_causal/run_minimax_h3_causal_refa2av.sh
bash scripts/minimax_h3_causal/run_minimax_h3_causal_refa2v.sh
```

## Serving and POST requests

The [server launcher](server/start_server.sh) serves `refa2av` on port 8000 by default. To serve `refa2v`, change both `--task` and `--config_json` in the script.

```bash
bash scripts/minimax_h3_causal/server/start_server.sh
```

Once the server is ready, run the matching client in another terminal. Set its input paths to files on the client machine.

```bash
python scripts/minimax_h3_causal/server/post_refa2av.py
python scripts/minimax_h3_causal/server/post_refa2v.py
```
