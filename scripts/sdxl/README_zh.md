# SDXL Base 1.0 文本生成图像

[English](README.md) | [简体中文](README_zh.md)

在单张加速卡上根据提示词生成一张或多张图像。以下命令均在 LightX2V 根目录执行。

## 环境与权重

按[快速入门](../../docs/ZH_CN/source/getting_started/quickstart.md)配置支持 BF16 的环境。A100 实测环境为 PyTorch 2.6.0、CUDA 12.4、Transformers 4.53.3 和 Diffusers 0.35.2。

将 [SDXL Base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) 下载到 `weights/sdxl`。保留 `unet`、`vae`、`text_encoder`、`text_encoder_2`、`tokenizer`、`tokenizer_2` 和 `scheduler`。已有权重可用 `MODEL_PATH` 指定根目录。

## 生成单张图像

当前仅支持单卡推理，不支持 CPU 卸载、框架级编译或启动预热。

```bash
PROMPT="A red apple on a wooden table, studio photograph." \
SEED=42 SAVE_RESULT_PATH=save_results/sdxl/apple.png \
bash scripts/sdxl/run_sdxl.sh
```

打开 `save_results/sdxl/apple.png` 查看结果。[默认配置](../../configs/sdxl/sdxl.json)使用 1024 × 1024、Euler 50 步和 CFG 5.0。省略 `SEED` 时沿用当前随机数状态。

### 调整提示词、尺寸和采样参数

`--size` 按高、宽排列，两者均须为 8 的正整数倍。省略负向提示词时，官方权重使用零向量。显式传入 `--negative_prompt ""` 会编码空文本。

```bash
PROMPT="A lighthouse at dusk" SEED=42 SAVE_RESULT_PATH=save_results/sdxl/coast.png \
bash scripts/sdxl/run_sdxl.sh --negative_prompt "blurry, watermark" \
    --size 768 1024 --num_inference_steps 30 --guidance_scale 6
```

用 `CONFIG_JSON` 指定自定义配置。请求中的 `--num_inference_steps` 和 `--guidance_scale` 优先于配置中的 `infer_steps` 和 `cfg_scale`。自定义采样序列时，`--timesteps` 和 `--sigmas` 二选一。

### 批量生成与双文本编码器

两个编码器默认使用相同文本。用 `--prompt_2` 和 `--negative_prompt_2` 单独设置第二路文本。下例为两条提示词各生成两张图。

```bash
PROMPT='["A red apple", "A blue vase"]' SEED=42 SAVE_RESULT_PATH=save_results/sdxl/batch.png \
bash scripts/sdxl/run_sdxl.sh --prompt_2 '["Studio lighting", "Sunlight"]' --num_images_per_prompt 2
```

按提示词顺序保存为 `batch_000.png` 至 `batch_003.png`。

## 输出格式

| `--output_type` | 产物 |
| --- | --- |
| `pil`（默认） | 每张图单独保存 |
| `np` | 整批图像，NHWC，`.npy` |
| `pt` | 整批图像，NCHW，`.pt` |
| `latent` | 跳过 VAE 解码，保存整批潜变量，`.pt` |

```bash
PROMPT="A lighthouse at dusk" SAVE_RESULT_PATH=save_results/sdxl/coast.npy \
bash scripts/sdxl/run_sdxl.sh --output_type np
```

## Python API

使用 [Python API](../../docs/ZH_CN/source/getting_started/python_api.md) 可复用已加载的模型。单图结果键为 `image`，多图为 `images`。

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

`generate` 也接受 `latents`、`generator`（与 `seed` 二选一）及成对的 `prompt_embeds` 和 `pooled_prompt_embeds`。负向嵌入使用 `negative_` 前缀。

## 其他平台

使用厂商 PyTorch 环境，将命令中的启动脚本换为下表入口。使用 Python API 时，在导入 LightX2V 前设置 `PLATFORM`。

| 设备 | `PLATFORM` | 启动脚本 | 加速选项 |
| --- | --- | --- | --- |
| MLU590 | `cambricon_mlu` | `scripts/platforms/mlu/run_sdxl.sh` | 默认加速可能改变像素，设 `LIGHTX2V_SDXL_MLU_OPTIMIZE=0` 关闭 |
| MetaX C500 | `metax_cuda` | `scripts/platforms/metax/run_sdxl.sh` | [编译扩展](../../lightx2v_platform/ops/sdxl/metax_cuda/build.sh)后设 `LIGHTX2V_SDXL_METAX_OPTIMIZE=1`，限单流串行推理 |
| Ascend | `ascend_npu` | `scripts/platforms/ascend_npu/run_sdxl.sh` | 先加载 CANN 的 `set_env.sh`，可设 `LIGHTX2V_SDXL_ASCEND_BSH_ATTN=1` |

MLU 的近似特征复用（`SDXL_MLU_COARSE`）默认关闭，仅适用于特定的 30 步请求，可能影响画质。

[模型许可证](../../lightx2v/models/networks/sdxl/LICENSE)
