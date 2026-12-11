# SDXL base 1.0 text-to-image

[English](README.md) | [简体中文](README_zh.md)

Generate an image from a prompt on one NVIDIA A100. Run commands from the LightX2V repository root.

## Environment and weights

Complete the [LightX2V environment setup](../../docs/EN/source/getting_started/quickstart.md). The validated environment uses PyTorch 2.6.0 / CUDA 12.4 and Transformers 4.53.3.
Prepare [stabilityai/stable-diffusion-xl-base-1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) locally, retaining its `unet`, `vae`, `text_encoder`, `text_encoder_2`, `tokenizer`, `tokenizer_2` and `scheduler` subdirectories. Existing downloads can be reused; FP16 checkpoint variants are loaded into the inference precision described below.

## Inference

```bash
MODEL_PATH=/path/to/stable-diffusion-xl-base-1.0 \
PROMPT="A red apple on a wooden table, studio photograph." \
SEED=42 SAVE_RESULT_PATH=save_results/sdxl/result.png \
bash scripts/sdxl/run_sdxl.sh --size 1024 1024
```

Use `--negative_prompt` for negative conditioning and `PYTHON_BIN` to select the interpreter. The default seed is 42 and default image size is 1024 × 1024; each dimension must be at least 128 and divisible by 64.
Startup defaults use 30 Euler steps and CFG 5.0. Set `CONFIG_JSON` to a startup JSON file to override `infer_steps` or `cfg_scale`; an independent configuration file is optional.

The output is one image at `SAVE_RESULT_PATH`. Text encoders and UNet run in BF16, while normalization, guidance, sampling state and VAE decoding retain FP32.
For application integration, see the shared [Python API guide](../../docs/EN/source/getting_started/python_api.md). The model [license](../../lightx2v/models/networks/sdxl/LICENSE) is included.
