# SDXL base 1.0 文本生成图像

[English](README.md) | [简体中文](README_zh.md)

在单张 NVIDIA A100 上根据提示词生成图像。下面的命令均从 LightX2V 仓库根目录执行。

## 环境与权重

完成 [LightX2V 环境准备](../../docs/ZH_CN/source/getting_started/quickstart.md)。已验证的环境为 PyTorch 2.6.0 / CUDA 12.4、Transformers 5.17.0 / Diffusers 0.40.0。
准备本地 [stabilityai/stable-diffusion-xl-base-1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)，保留 `unet`、`vae`、`text_encoder`、`text_encoder_2`、`tokenizer`、`tokenizer_2` 和 `scheduler` 子目录。已有权重可直接复用；FP16 权重文件在加载后转换到下面说明的推理精度。

## 推理

```bash
MODEL_PATH=/path/to/stable-diffusion-xl-base-1.0 \
PROMPT="A red apple on a wooden table, studio photograph." \
SEED=42 SAVE_RESULT_PATH=save_results/sdxl/result.png \
bash scripts/sdxl/run_sdxl.sh --size 1024 1024
```

默认尺寸为 1024 × 1024，高、宽均须为 8 的正整数倍。默认使用 50 步 Euler 和 CFG 5.0。未指定种子时使用当前随机数状态。设置 `CONFIG_JSON` 可覆盖启动参数 `infer_steps` 和 `cfg_scale`，也可按请求传入 `--num_inference_steps` 和 `--guidance_scale`。

两个 CLIP 编码器默认使用相同文本，可通过 `--prompt_2` 和 `--negative_prompt_2` 指定第二组文本。官方权重下，省略 `--negative_prompt` 会使用零条件，显式传入 `--negative_prompt ""` 会编码空文本。多条提示词使用 JSON 数组，下例生成四张图片。

```bash
PROMPT='["A red apple", "A blue vase"]' SEED=42 bash scripts/sdxl/run_sdxl.sh \
    --prompt_2 '["Studio lighting", "Sunlight"]' --num_images_per_prompt 2 \
    --size 512 768 --original_size 768 1024 --crops_coords_top_left 0 32 --target_size 512 768
```

支持 `--clip_skip`、`--guidance_rescale`、`--denoising_end` 和自定义 `--timesteps` 或 `--sigmas`（二选一）。负向尺寸条件用 `--negative_original_size`、`--negative_target_size` 及 `--negative_crops_coords_top_left`。

单图保存在 `SAVE_RESULT_PATH`，多图按提示词顺序添加 `_000`、`_001` 等后缀。默认 `--output_type pil` 输出完整解码图片。选择 `np` 保存 NHWC 数组（.npy），`pt` 保存 NCHW 图像张量（.pt），`latent` 跳过 VAE 并保存潜变量（.pt）。后三种格式按整个批次保存。

[Python API](../../docs/ZH_CN/source/getting_started/python_api.md) 的 `generate` 还支持 `generator`（单个或每张图一个，和 `seed` 二选一）、`latents` 及预编码的 `prompt_embeds` 与 `pooled_prompt_embeds`，负向嵌入使用对应的 `negative_` 前缀。单图结果键为 `image`，多图为 `images`。

文本编码器和 UNet 使用 BF16，归一化、CFG、采样状态与 VAE 使用 FP32。参见[模型许可证](../../lightx2v/models/networks/sdxl/LICENSE)。
