# SDXL Base 1.0 text to image

[English](README.md) | [简体中文](README_zh.md)

Generate one or more images from text on a single device. Run all commands from the LightX2V root.

## Setup and weights

Follow the [quickstart](../../docs/EN/source/getting_started/quickstart.md) to set up a BF16 environment. Tested on A100 with PyTorch 2.6.0, CUDA 12.4, Transformers 4.53.3 and Diffusers 0.35.2.

Download [SDXL Base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) to `weights/sdxl`. Keep `unet`, `vae`, `text_encoder`, `text_encoder_2`, `tokenizer`, `tokenizer_2` and `scheduler`. To reuse existing weights, set `MODEL_PATH` to their root directory.

## Generate one image

This single-device runner does not support CPU offload, framework-level compilation or startup warmup.

```bash
PROMPT="A red apple on a wooden table, studio photograph." \
SEED=42 SAVE_RESULT_PATH=save_results/sdxl/apple.png \
bash scripts/sdxl/run_sdxl.sh
```

Open `save_results/sdxl/apple.png` to view the result. The [default configuration](../../configs/sdxl/sdxl.json) uses 1024 × 1024, 50 Euler steps and CFG 5.0. Omitting `SEED` uses the current random state.

### Adjust prompts, size and sampling

Pass height then width to `--size`. Both must be positive multiples of 8. With the official weights, omitting the negative prompt uses zeros. Passing `--negative_prompt ""` encodes an empty string.

```bash
PROMPT="A lighthouse at dusk" SEED=42 SAVE_RESULT_PATH=save_results/sdxl/coast.png \
bash scripts/sdxl/run_sdxl.sh --negative_prompt "blurry, watermark" \
    --size 768 1024 --num_inference_steps 30 --guidance_scale 6
```

Set `CONFIG_JSON` to use a custom configuration. Request options `--num_inference_steps` and `--guidance_scale` override `infer_steps` and `cfg_scale`. For a custom schedule, choose either `--timesteps` or `--sigmas`.

### Batch generation and dual text encoders

Both encoders use the same text by default. Use `--prompt_2` and `--negative_prompt_2` to set separate text for the second encoder. This example generates two images per prompt.

```bash
PROMPT='["A red apple", "A blue vase"]' SEED=42 SAVE_RESULT_PATH=save_results/sdxl/batch.png \
bash scripts/sdxl/run_sdxl.sh --prompt_2 '["Studio lighting", "Sunlight"]' --num_images_per_prompt 2
```

Images are saved in prompt order as `batch_000.png` through `batch_003.png`.

## Output formats

| `--output_type` | Output |
| --- | --- |
| `pil` (default) | One file per image |
| `np` | Image batch in NHWC format, `.npy` |
| `pt` | Image batch in NCHW format, `.pt` |
| `latent` | Latent batch without VAE decoding, `.pt` |

```bash
PROMPT="A lighthouse at dusk" SAVE_RESULT_PATH=save_results/sdxl/coast.npy \
bash scripts/sdxl/run_sdxl.sh --output_type np
```

## Python API

Use the [Python API](../../docs/EN/source/getting_started/python_api.md) to reuse a loaded model. Read `image` for one image or `images` for multiple images.

```python
import json
import os
from pathlib import Path

from lightx2v import LightX2VPipeline

config = json.loads(Path("configs/sdxl/sdxl.json").read_text())
config.update(model_cls="sdxl", task="t2i", model_path=os.getenv("MODEL_PATH", "weights/sdxl"))
with LightX2VPipeline(config) as pipe:
    result = pipe.generate(prompt="A lighthouse at dusk", seed=42)
    result["image"].save("lighthouse.png")
```

`generate` also accepts `latents`, a `generator` in place of `seed`, and paired `prompt_embeds` and `pooled_prompt_embeds`. Prefix negative embeddings with `negative_`.

## Other devices

Use the vendor PyTorch environment and substitute the launcher below. For Python, set `PLATFORM` before importing LightX2V.

| Device | `PLATFORM` | Launcher | Acceleration |
| --- | --- | --- | --- |
| MLU590 | `cambricon_mlu` | `scripts/platforms/mlu/run_sdxl.sh` | Default optimizations can change pixels. Disable with `LIGHTX2V_SDXL_MLU_OPTIMIZE=0`. |
| MetaX C500 | `metax_cuda` | `scripts/platforms/metax/run_sdxl.sh` | [Build the extension](../../lightx2v_platform/ops/sdxl/metax_cuda/build.sh), then set `LIGHTX2V_SDXL_METAX_OPTIMIZE=1`. Serialize requests on one stream. |
| Ascend | `ascend_npu` | `scripts/platforms/ascend_npu/run_sdxl.sh` | Source the CANN `set_env.sh` first. Optionally set `LIGHTX2V_SDXL_ASCEND_BSH_ATTN=1`. |

Approximate reuse on MLU (`SDXL_MLU_COARSE`) is off by default. It applies only to eligible 30-step requests and may affect image quality.

[License](../../lightx2v/models/networks/sdxl/LICENSE)
