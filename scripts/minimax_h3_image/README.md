# MiniMax-H3-Image

[English](README.md) | [简体中文](README_zh.md)

Supports text-to-image (`t2i`) and reference-image generation/editing (`i2i`) with the same MiniMax-H3-Image weights and six-step PDD schedule. I2I accepts one or multiple reference images.

## Setup

Model weights: [MiniMaxAI/MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image).

Install LightX2V and the dependencies for your device first. The Qwen3-VL vision encoder requires `transformers>=5.15.0`, including the `get_vision_interpolation_indices_and_weights` interface.

Run the commands below from the repository root. In each new terminal, set the paths and load the base environment:

```bash
lightx2v_path=/path/to/LightX2V
model_path=/path/to/MiniMax-H3-Image

cd "$lightx2v_path"
source "$lightx2v_path/scripts/base/base.sh"
```

Set `model_path` to the complete model root containing the Transformer, Qwen3-VL, VAE, tokenizer/processor, `pdd_config.json`, and `pdd_fused_heads.safetensors`.

Before using an inference script, server startup script, or the cache generation script, update its `lightx2v_path`, `model_path`, and `CUDA_VISIBLE_DEVICES`.

## AdaLN cache

**Example configs enable AdaLN caching by default. Generate a matching cache before your first inference run or server startup; skip this step if a matching cache already exists.**

```bash
bash tools/cache_minimax_h3_adaln/run_cache_minimax_h3_image_adaln.sh
```

The [cache generation script](../../tools/cache_minimax_h3_adaln/run_cache_minimax_h3_image_adaln.sh) needs only one GPU. The log message `AdaLN cache saved to` confirms completion. Inference and serving locate the cache automatically based on the model and schedule.

Default settings:

```json
{
  "use_adaln_cache": true,
  "adaln_cache_dir": "~/.cache/lightx2v/adaln"
}
```

The default cache directory for the current model is:

```text
~/.cache/lightx2v/adaln/minimax_h3_image/
└── image_06steps_1.000_0.9675_0.8875_0.7500_0.5328_0.2320/
    ├── manifest.json
    └── adaln_cache.safetensors
```

The directory name includes the inference step count and the sigma for each step, formatted to four significant digits, including trailing zeros. The terminal `0.0`, which marks the integration endpoint, is excluded. `~` refers to the home directory of the user running the process.

A cache for the same model and schedule can be reused across T2I, I2I, prompts, reference images, seeds, output sizes, and TP/SP configurations. Regenerate it after changing schedule timesteps or the AdaLN-related weights used to build it. `manifest.json` validates exact timesteps and cache structure; it does not record or check checkpoint file fingerprints, PDD configuration hashes, or runtime environment information.

The generation tool raises `FileExistsError` if the target directory already exists. To rebuild, move the old cache directory aside or change `adaln_cache_dir`. Cache generation and inference must use the same cache root.

## Offline CLI inference

| Config | Devices | DiT | CPU offload | Minimum generation area | Launcher |
| --- | --- | --- | --- | --- | --- |
| [Default single GPU](../../configs/minimax_h3_image/minimax_h3_image.json) | 1 × H100 | Single GPU | Model | 2048 × 2048 | [`run_minimax_h3_image_t2i.sh`](run_minimax_h3_image_t2i.sh) |
| [Default multi-GPU](../../configs/minimax_h3_image/minimax_h3_image_sp4.json) | 4 × H100 | SP4 | Disabled | 2048 × 2048 | [`run_minimax_h3_image_t2i_sp4.sh`](run_minimax_h3_image_t2i_sp4.sh) |
| [Online I2I](../../configs/minimax_h3_image/online/minimax_h3_image_i2i_5090.json) | 4 × 5090 | TP4 | DiT blocks | 1024 × 1024 | [`run_minimax_h3_image_i2i_5090.sh`](online/run_minimax_h3_image_i2i_5090.sh) |

Run the selected script from the repository root, e.g. `bash scripts/minimax_h3_image/run_minimax_h3_image_t2i.sh`. Both T2I scripts request 4096 × 4096 output. Online I2I uses `$model_path/examples/reference1.png` and requests 1024 × 1024. The scripts save PNGs under `save_results/`.

Both H100 configs support T2I and I2I with compilation and warmup enabled. Both four-GPU configs use Qwen3-VL TP4 and parallel VAE tiles. Launch with `--nproc_per_node=4`.

For online I2I, replace `/path/to/` in `text_encoder_path` and `adaln_cache_dir`. Point `--config_json` in the cache script and the online I2I script to this local copy. This config disables warmup and enables CUDA graphs for VAE decoding.

For JPEG or WebP, set the filename and quality together, for example `--save_result_path result.webp --quality 80`. T2I and I2I accept integer quality values from 0 to 100. When quality is omitted from both the request and the deployment defaults, OpenCV uses quality 95 for JPEG and lossless encoding for WebP. An explicit WebP quality selects lossy encoding, with 0 treated as 1. For file output with Pillow, omitting quality uses Pillow’s defaults. PNG ignores this setting. Python and HTTP requests use the same `quality` field. Set `request_defaults.quality` in the deployment JSON to change the default.

## Serving and POST requests

Both launchers serve `t2i` and `i2i`. After preparing the AdaLN cache, set `lightx2v_path`, `model_path` and `CUDA_VISIBLE_DEVICES` in the selected launcher. Run one of the commands below from the repository root.

| GPUs | Configuration | Start the server |
| --- | --- | --- |
| 1 × H100 | [`minimax_h3_image.json`](../../configs/minimax_h3_image/minimax_h3_image.json) | `bash scripts/minimax_h3_image/server/start_server.sh` |
| 4 × H100 · SP4 | [`minimax_h3_image_sp4.json`](../../configs/minimax_h3_image/minimax_h3_image_sp4.json) | `bash scripts/minimax_h3_image/server/start_server_sp4.sh` |

After the model loads, run the T2I client in a second terminal. Both launchers accept the same 4096 × 4096 example request.

```bash
python scripts/minimax_h3_image/server/post_t2i.py
```

Check `GET /v1/tasks/{task_id}/status` with the returned task ID and download the result from `GET /v1/tasks/{task_id}/result`.
