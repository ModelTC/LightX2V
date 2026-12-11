# SDXL base 1.0 文本生成图像

[English](README.md) | [简体中文](README_zh.md)

在单张 NVIDIA A100 上根据提示词生成图像。下面的命令均从 LightX2V 仓库根目录执行。

## 环境与权重

完成 [LightX2V 环境准备](../../docs/ZH_CN/source/getting_started/quickstart.md)。已验证的环境为 PyTorch 2.6.0 / CUDA 12.4、Transformers 4.53.3。
准备本地 [stabilityai/stable-diffusion-xl-base-1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)，保留 `unet`、`vae`、`text_encoder`、`text_encoder_2`、`tokenizer`、`tokenizer_2` 和 `scheduler` 子目录。已有权重可直接复用；FP16 权重文件在加载后转换到下面说明的推理精度。

## 推理

```bash
MODEL_PATH=/path/to/stable-diffusion-xl-base-1.0 \
PROMPT="A red apple on a wooden table, studio photograph." \
SEED=42 SAVE_RESULT_PATH=save_results/sdxl/result.png \
bash scripts/sdxl/run_sdxl.sh --size 1024 1024
```

使用 `--negative_prompt` 指定负向提示词，设置 `PYTHON_BIN` 选择解释器。默认种子为 42、尺寸为 1024 × 1024；高、宽均须至少为 128 且能被 64 整除。
默认使用 30 步 Euler、CFG 5.0。需要覆盖 `infer_steps` 或 `cfg_scale` 时，通过 `CONFIG_JSON` 指定启动 JSON；无需单独配置文件也能运行。

输出为 `SAVE_RESULT_PATH` 指定的单张图像。文本编码器和 UNet 使用 BF16，归一化、CFG、采样状态和 VAE 解码保留 FP32。
应用集成参考共用 [Python API 指南](../../docs/ZH_CN/source/getting_started/python_api.md)；仓库包含模型[许可证](../../lightx2v/models/networks/sdxl/LICENSE)。
