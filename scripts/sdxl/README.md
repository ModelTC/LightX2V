# SDXL base 1.0 text-to-image

[English](README.md) | [简体中文](README_zh.md)

Generate an image from a prompt on one NVIDIA, Cambricon MLU, MetaX or Ascend device. Run commands from the LightX2V repository root.

## Environment and weights

Complete the [LightX2V environment setup](../../docs/EN/source/getting_started/quickstart.md). The NVIDIA A100 environment uses PyTorch 2.6.0 / CUDA 12.4 and Transformers 5.17.0 / Diffusers 0.40.0.
Prepare [stabilityai/stable-diffusion-xl-base-1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) locally, retaining its `unet`, `vae`, `text_encoder`, `text_encoder_2`, `tokenizer`, `tokenizer_2` and `scheduler` subdirectories. Existing downloads can be reused; FP16 checkpoint variants are loaded into the inference precision described below.

## Device selection

Use the vendor PyTorch build with native BF16 support. Keep the matching device extension installed (torch_mlu for Cambricon, MACA for MetaX, torch_npu and CANN for Ascend). Use the same checkpoint and arguments with any launcher below. The wrappers select one visible device by default and forward all arguments to the shared SDXL script. For Python, set `PLATFORM` and the visibility variable before importing LightX2V.

| Device | `PLATFORM` | Visible device | Launcher |
| --- | --- | --- | --- |
| NVIDIA A100 | `cuda` (default) | `CUDA_VISIBLE_DEVICES` | `scripts/sdxl/run_sdxl.sh` |
| Cambricon MLU590 | `cambricon_mlu` | `MLU_VISIBLE_DEVICES` | `scripts/platforms/mlu/run_sdxl.sh` |
| MetaX C500 | `metax_cuda` | `MACA_VISIBLE_DEVICES` or `CUDA_VISIBLE_DEVICES` | `scripts/platforms/metax/run_sdxl.sh` |
| Ascend NPU | `ascend_npu` | `ASCEND_RT_VISIBLE_DEVICES` | `scripts/platforms/ascend_npu/run_sdxl.sh` |

On MLU590, a matching `torch_mlu_ops` build with Flash Attention and gated GELU enables the optimized UNet for 1024 × 1024 inputs with an effective batch of two and 77 text tokens. It uses channels-last convolutions and mixed-input LayerNorm with FP32 parameters. Other shapes use the standard UNet. Both paths reuse text K/V within a request and save lossless PNGs with compression level 1 and RLE. Packed weights require extra device memory and fused kernels can change pixels. Set `LIGHTX2V_SDXL_MLU_OPTIMIZE=0` before model initialization to restore the original kernels, memory usage and PNG encoding.

On MLU590, `SDXL_MLU_CFG=tensor` is the default for one CFG image when the omitted negative prompt maps to zeros. It runs positive cross-attention and retains the negative output bias. Pixels can change. Use `SDXL_MLU_CFG=off` for the previous MLU path. Optionally run `bash lightx2v_platform/ops/sdxl/cambricon_mlu/build.sh` and set `SDXL_MLU_CFG=bang` for the BANG C kernel. Without the library this mode uses tensor operations. Approximate coarse feature reuse defaults to `SDXL_MLU_COARSE=off`. For the same zero conditioning at 1024 × 1024 with the standard 30-step schedule, choose `six` or `ten` to reuse features on six or ten steps.

On MetaX C500, run `bash lightx2v_platform/ops/sdxl/metax_cuda/build.sh` with the MACA compiler and set `LIGHTX2V_SDXL_METAX_OPTIMIZE=1` before loading the model. This opt-in path uses Wave64 GEGLU, fused residual addition and FP32 LayerNorm, text K/V reuse and single-step graph replay for the BF16 UNet at batch two, 1024 × 1024 and 77 text tokens. Other shapes use the original path. Run requests serially on a fixed device and stream. Rebuild the runner when changing weights or streams.

On Ascend, source CANN's `set_env.sh` first. Generation temporarily disables HF32 for convolution and matmul and restores both settings on exit. Two optional UNet optimizations are off by default. Set `LIGHTX2V_SDXL_ASCEND_BSH_ATTN=1` for fused BSH attention with BF16 inputs and head dimension 64, or `LIGHTX2V_SDXL_ASCEND_MIXED_LN=1` for contiguous BF16 LayerNorm inputs of shape `[2, 1024, 1280]` with FP32 parameters and epsilon `1e-5`. Other inputs follow the default path.

On Ascend 910B2C, BSH also enables request-local K/V reuse for one 1024 × 1024 image with classifier-free guidance, 77 text tokens and a zero-filled omitted negative prompt. Both text rows are projected together. Only the positive branch runs cross-attention, while the negative branch receives the output bias. Splitting the feed-forward weights along output channels gives GEGLU two contiguous inputs and preserves BF16 rounding after GELU. With mixed LayerNorm enabled, the positive branch can also use contiguous `[1, 1024, 1280]` inputs. Explicit negative prompts (including an empty string), supplied embeddings and other shapes keep the previous path. Set `LIGHTX2V_SDXL_ASCEND_ZERO_CFG=0` to disable just this group of optimizations.

## Inference

The scripts pass [sdxl.json](../../configs/sdxl/sdxl.json) by default. When invoking `python -m lightx2v.infer` directly, include `--config_json configs/sdxl/sdxl.json`.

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
