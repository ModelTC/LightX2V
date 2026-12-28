# Qwen Image

[English](README.md) | [简体中文](README_zh.md)

Set `lightx2v_path`, `model_path`, and `CUDA_VISIBLE_DEVICES` in the selected script. Commands below use repository-relative paths; absolute sh paths also work.

## Environment and weights

Complete the [environment setup](../../docs/EN/source/getting_started/quickstart.md).
Download only the models and additional weights needed for the selected task:

```bash
# download from huggingface
# Inference with 2512 text-to-image original model
hf download Qwen/Qwen-Image-2512 --local-dir Qwen/Qwen-Image-2512

# Inference with 2512 text-to-image step-distilled model
hf download lightx2v/Qwen-Image-2512-Lightning --local-dir lightx2v/Qwen-Image-2512-Lightning

# Inference with 2511 image editing original model
hf download Qwen/Qwen-Image-Edit-2511 --local-dir Qwen/Qwen-Image-Edit-2511

# Inference with 2511 image editing step-distilled model
hf download lightx2v/Qwen-Image-Edit-2511-Lightning --local-dir lightx2v/Qwen-Image-Edit-2511-Lightning
```

Keep `model_path` pointed at the complete base model directory. Set the checkpoint
and LoRA paths in the selected JSON to the downloaded local files.

## Basic tasks

| Task | Weights | Script |
| --- | --- | --- |
| Text to image | Qwen-Image-2512 | [qwen_image_t2i_2512.sh](qwen_image_t2i_2512.sh) |
| Image editing | Qwen-Image-Edit-2511 | [qwen_image_i2i_2511.sh](qwen_image_i2i_2511.sh) |
| Image layering | Qwen-Image-Layered | [qwen_image_i2i_layered.sh](qwen_image_i2i_layered.sh) |

```bash
bash scripts/qwen_image/qwen_image_t2i_2512.sh
```

Set prompts, input images, seed, and output path in the command. Select a [config](../../configs/qwen_image) with `--config_json`. The Layered script also requires setting its Diffusers source path.

Image editing accepts multiple inputs, corresponding to Image 1, Image 2, and so on in the prompt:

```bash
--image_path "/path/to/1.png" "/path/to/2.png" "/path/to/3.png"
```

## Server and requests

| Service | Launcher |
| --- | --- |
| Single-GPU text to image | [start_server_t2i.sh](../server/start_server_t2i.sh) |
| Single-GPU image editing | [start_server_i2i.sh](../server/start_server_i2i.sh) |
| Eight-GPU image editing (CFG2 × SP4) | [start_server_i2i_dist.sh](server/start_server_i2i_dist.sh) |

For example, start the text-to-image server, then send a request from another terminal:

```bash
bash scripts/server/start_server_t2i.sh
```

```bash
python scripts/server/post_sync_t2i_base64.py --prompt "A cat in a garden" --output result.png
```

Use this client for the image-editing server:

```bash
python scripts/server/post_sync_i2i_base64.py --prompt "Turn the image into a watercolor painting" --image_path /path/to/image.png --output result.png
```

Clients connect to `http://127.0.0.1:8000` by default; override it with `--url`. The image client uploads local images as Base64. When sending your own POST request, `image_path` can also be an absolute path accessible to the server.

## Multi-GPU

| Example | Parallelism | Script |
| --- | --- | --- |
| Image editing | Eight GPUs, CFG2 × SP4 | [qwen_image_i2i_2511_dist.sh](qwen_image_i2i_2511_dist.sh) |
| Text to image | Four GPUs, SP4 | [qwen_image_t2i_2512_dist.sh](qwen_image_t2i_2512_dist.sh) |

When changing parallelism, update `CUDA_VISIBLE_DEVICES` and `--nproc_per_node` together. The process count is `cfg_p_size × seq_p_size`, with omitted dimensions treated as 1.

## Advanced features

### Compilation and reuse

Add `"use_compile": true` to the single-GPU base JSON to enable compilation. To reuse input encodings, also set `"enable_reuse": true` and `"reuse_cache_path": "save_results/reuse_cache/qwen_image_i2i_2511"`. Use a separate directory for each task. Restart the server, set `reuse=False` for the first request, then use `reuse=True` with the same prompts and images.

### Distillation and online presets

| Task | Script | Config |
| --- | --- | --- |
| 2512 text to image, 8 steps | [Lightning](inference/distill/qwen_image_t2i_2512_distill.sh) | [Online 4090D](../../configs/qwen_image/online/qwen_image_t2i_2512_4090d.json) |
| 2511 image editing, 8 steps | [Lightning](inference/distill/qwen_image_i2i_2511_distill.sh) | [Online 4090D](../../configs/qwen_image/online/qwen_image_i2i_2511_4090d.json) |
| Zoe text to image, 4 steps | [Zoe](inference/distill/qwen_image_t2i_2512_distill_zoe.sh) | [Zoe config](../../configs/qwen_image/qwen_image_t2i_2512_distill_zoe.json) |

For Lightning, point `model_path` at the complete base model and set the matching eight-step LoRA path in `lora_configs`. Both online presets use SageAttention 2 and keep 22 DiT blocks resident for generation or 15 for editing. Omit `negative_prompt` when CFG is disabled.

### Other acceleration options

| Feature | Usage |
| --- | --- |
| TensorRT VAE | Select the [T2I config](../../configs/qwen_image/qwen_image_t2i_2512_trt.json) or [I2I config](../../configs/qwen_image/qwen_image_i2i_2511_trt.json) in the base script and set `trt_vae_config.trt_engine_path`. They use static and multi-profile engines, respectively. |
| LightLLM text encoder | Use the [kernel script](inference/text_encoder/qwen_image_i2i_2511_kernel.sh) or [service script](inference/text_encoder/qwen_image_i2i_2511_service.sh). Service mode requires a running LightLLM server and `lightllm_config.service_url`; see the [deployment guide](../../docs/EN/source/deploy_guides/qwen_image_encoder.md). |
| Shared CPU offload | See the [usage guide](inference/shared_offload/README.md). Configs are in `configs/qwen_image/shared_offload/`. |
| Baseline / contiguous layouts | See the [usage guide](inference/offload_layout/README.md) for GPU and NPU examples. |

## Python API examples

See the [Python API guide](../../docs/EN/source/getting_started/python_api.md) for
pipeline setup, offload and repeated generation. Scripts only supplement the model
path, model class and task. Sampling, attention and checkpoint settings come from
the selected JSON. Edit weight paths in that JSON and input/output paths in the
script, then run it from the repository root after installation.

| Use case | Steps | Python entry |
| --- | --- | --- |
| Edit 2511 LoRA | 8 | [qwen_2511_with_distill_lora.py](inference/qwen_2511_with_distill_lora.py) |
| 2512 LoRA | 8 | [qwen_2512_with_distill_lora.py](inference/qwen_2512_with_distill_lora.py) |
| Qwen Image dynamic LoRA | 4 | [qwen_image_with_distill_lora_dynamic.py](inference/qwen_image_with_distill_lora_dynamic.py) |

The Edit-2511 and 2512 examples use the matching eight-step online presets. The original Qwen Image dynamic LoRA example uses four-step weights.

### Recorded DiT timing comparison

The following figure records the Edit-2511 DiT comparison from 2025-12-23,
excluding warmup; it is not an end-to-end latency measurement.

![Qwen-Image-Edit-2511](../../assets/figs/qwen/qwen-image-edit-2511.png)
