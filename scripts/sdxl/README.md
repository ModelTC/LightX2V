# SDXL base 1.0 text-to-image

[English](README.md) | [简体中文](README_zh.md)

Generate an image from a prompt on one NVIDIA A100. Run commands from the LightX2V repository root.

## Environment and weights

Complete the [LightX2V environment setup](../../docs/EN/source/getting_started/quickstart.md). The validated environment uses PyTorch 2.6.0 / CUDA 12.4 and Transformers 5.17.0 / Diffusers 0.40.0.
Prepare [stabilityai/stable-diffusion-xl-base-1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) locally, retaining its `unet`, `vae`, `text_encoder`, `text_encoder_2`, `tokenizer`, `tokenizer_2` and `scheduler` subdirectories. Existing downloads can be reused; FP16 checkpoint variants are loaded into the inference precision described below.

## Inference

```bash
MODEL_PATH=/path/to/stable-diffusion-xl-base-1.0 \
PROMPT="A red apple on a wooden table, studio photograph." \
SEED=42 SAVE_RESULT_PATH=save_results/sdxl/result.png \
bash scripts/sdxl/run_sdxl.sh --size 1024 1024
```

The default size is 1024 × 1024. Both dimensions must be positive multiples of 8. The defaults are 50 Euler steps and CFG 5.0. Omitting the seed uses the current RNG state. Override `infer_steps` and `cfg_scale` in a startup file via `CONFIG_JSON`, or pass `--num_inference_steps` and `--guidance_scale` per request.

Both CLIP encoders use the same text by default. Set `--prompt_2` and `--negative_prompt_2` for the second encoder. With the official weights, omitting `--negative_prompt` gives zero conditioning, while `--negative_prompt ""` encodes empty text. Use JSON arrays for multiple prompts. This example generates four images.

```bash
PROMPT='["A red apple", "A blue vase"]' SEED=42 bash scripts/sdxl/run_sdxl.sh \
    --prompt_2 '["Studio lighting", "Sunlight"]' --num_images_per_prompt 2 \
    --size 512 768 --original_size 768 1024 --crops_coords_top_left 0 32 --target_size 512 768
```

Use `--clip_skip`, `--guidance_rescale`, `--denoising_end` and either `--timesteps` or `--sigmas` to control generation. For negative size conditioning, supply `--negative_original_size`, `--negative_target_size` and `--negative_crops_coords_top_left`.

A single image is saved at `SAVE_RESULT_PATH`. Multiple images receive suffixes such as `_000` and `_001` in prompt order. The default `--output_type pil` produces decoded images. Use `np` for NHWC arrays (.npy), `pt` for NCHW image tensors (.pt), or `latent` to skip VAE decoding and save latents (.pt). These three modes save the whole batch in one file.

The [Python API](../../docs/EN/source/getting_started/python_api.md) also accepts `generator` (one or a list per batch, exclusive with `seed`), `latents` and paired `prompt_embeds` and `pooled_prompt_embeds` in `generate`. Prefix both embedding names with `negative_` for negative conditioning. Read `image` for one result or `images` for multiple results.

Text encoders and UNet run in BF16. Normalization, guidance, sampling state and VAE decoding retain FP32. See the model [license](../../lightx2v/models/networks/sdxl/LICENSE).
