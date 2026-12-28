# Qwen Image

[English](README.md) | [简体中文](README_zh.md)

设置所选脚本中的 `lightx2v_path`、`model_path` 和 `CUDA_VISIBLE_DEVICES`。以下命令使用仓库相对路径，也可使用 sh 的绝对路径。

## 环境与权重

先完成[环境安装](../../docs/ZH_CN/source/getting_started/quickstart.md)，按所选任务下载需要的基础模型和额外权重：

```bash
# 从huggingface下载
# 推理2512文生图原始模型
hf download Qwen/Qwen-Image-2512 --local-dir Qwen/Qwen-Image-2512

# 推理2512文生图步数蒸馏模型
hf download lightx2v/Qwen-Image-2512-Lightning --local-dir lightx2v/Qwen-Image-2512-Lightning

# 推理2511图像编辑原始模型
hf download Qwen/Qwen-Image-Edit-2511 --local-dir Qwen/Qwen-Image-Edit-2511

# 推理2511图像编辑步数蒸馏模型
hf download lightx2v/Qwen-Image-Edit-2511-Lightning --local-dir lightx2v/Qwen-Image-Edit-2511-Lightning
```

`model_path` 指向完整基础模型目录。所选 JSON 中的 checkpoint 和 LoRA 路径填写下载后的本地文件路径。

## 基础任务

| 任务 | 权重 | 脚本 |
| --- | --- | --- |
| 文生图 | Qwen-Image-2512 | [qwen_image_t2i_2512.sh](qwen_image_t2i_2512.sh) |
| 图像编辑 | Qwen-Image-Edit-2511 | [qwen_image_i2i_2511.sh](qwen_image_i2i_2511.sh) |
| 图像分层 | Qwen-Image-Layered | [qwen_image_i2i_layered.sh](qwen_image_i2i_layered.sh) |

```bash
bash scripts/qwen_image/qwen_image_t2i_2512.sh
```

在命令中设置提示词、输入图片、seed 和输出路径，通过 `--config_json` 选择 [配置](../../configs/qwen_image)。Layered 脚本还需设置其中的 Diffusers 源码路径。

图像编辑支持多个输入，按顺序对应提示词中的 Image 1、Image 2 等：

```bash
--image_path "/path/to/1.png" "/path/to/2.png" "/path/to/3.png"
```

## 服务与请求

| 服务 | 启动脚本 |
| --- | --- |
| 单卡文生图 | [start_server_t2i.sh](../server/start_server_t2i.sh) |
| 单卡图像编辑 | [start_server_i2i.sh](../server/start_server_i2i.sh) |
| 八卡图像编辑（CFG2 × SP4） | [start_server_i2i_dist.sh](server/start_server_i2i_dist.sh) |

例如，启动文生图服务后，在另一个终端发送请求：

```bash
bash scripts/server/start_server_t2i.sh
```

```bash
python scripts/server/post_sync_t2i_base64.py --prompt "A cat in a garden" --output result.png
```

图像编辑服务使用以下客户端：

```bash
python scripts/server/post_sync_i2i_base64.py --prompt "Turn the image into a watercolor painting" --image_path /path/to/image.png --output result.png
```

客户端默认连接 `http://127.0.0.1:8000`，可用 `--url` 修改。图片客户端将本地图片转为 Base64 上传；自行发送 POST 时，也可将 `image_path` 设为服务端可访问的绝对路径。

## 多卡

| 示例 | 并行方式 | 脚本 |
| --- | --- | --- |
| 图像编辑 | 八卡 CFG2 × SP4 | [qwen_image_i2i_2511_dist.sh](qwen_image_i2i_2511_dist.sh) |
| 文生图 | 四卡 SP4 | [qwen_image_t2i_2512_dist.sh](qwen_image_t2i_2512_dist.sh) |

调整并行配置时，同步设置 `CUDA_VISIBLE_DEVICES` 和 `--nproc_per_node`；进程数为 `cfg_p_size × seq_p_size`，未设置的维度按 1 计算。

## 进阶功能

### 编译与复用

在单卡基础 JSON 中添加 `"use_compile": true` 开启编译。如需复用输入编码，再添加 `"enable_reuse": true` 和 `"reuse_cache_path": "save_results/reuse_cache/qwen_image_i2i_2511"`，为不同任务设置独立缓存目录。重启服务后，首次请求设置 `reuse=False`，后续复用时设置 `reuse=True`，保持提示词和输入图片不变。

### 蒸馏

| 任务 | 脚本 | 配置 |
| --- | --- | --- |
| 2512 文生图，8 步 | [Lightning](inference/distill/qwen_image_t2i_2512_distill.sh) | [RTX 4090D 配置](../../configs/qwen_image/4090/qwen_image_t2i_2512_4090d.json) |
| 2511 图像编辑，8 步 | [Lightning](inference/distill/qwen_image_i2i_2511_distill.sh) | [RTX 4090D 配置](../../configs/qwen_image/4090/qwen_image_i2i_2511_4090d.json) |
| Zoe 文生图，4 步 | [Zoe](inference/distill/qwen_image_t2i_2512_distill_zoe.sh) | [Zoe 配置](../../configs/qwen_image/qwen_image_t2i_2512_distill_zoe.json) |

使用 Lightning 时，`model_path` 指向完整基础模型，在 `lora_configs` 中填写对应的 8 步 LoRA 路径。两份 RTX 4090D 配置均使用 SageAttention 2，文生图和图像编辑分别常驻 22 和 15 个 DiT block。关闭 CFG 时省略 `negative_prompt`。

### 其他加速方式

| 功能 | 用法 |
| --- | --- |
| TensorRT VAE | 在基础脚本中选择 [T2I 配置](../../configs/qwen_image/qwen_image_t2i_2512_trt.json) 或 [I2I 配置](../../configs/qwen_image/qwen_image_i2i_2511_trt.json)，设置 `trt_vae_config.trt_engine_path`。两者分别使用静态与多 profile 引擎。 |
| LightLLM 文本编码器 | [kernel 脚本](inference/text_encoder/qwen_image_i2i_2511_kernel.sh) 或 [service 脚本](inference/text_encoder/qwen_image_i2i_2511_service.sh)。service 模式需先启动 LightLLM 服务并设置 `lightllm_config.service_url`，见[部署说明](../../docs/ZH_CN/source/deploy_guides/qwen_image_encoder.md)。 |
| 共享 CPU offload | [使用说明](inference/shared_offload/README_CN.md)，配置位于 `configs/qwen_image/shared_offload/`。 |
| baseline / contiguous 布局 | [使用说明](inference/offload_layout/README_CN.md)，提供 GPU 和 NPU 示例。 |

## Python API 示例

生成器创建、配置优先级、卸载和多次生成见 [Python API 指南](../../docs/ZH_CN/source/getting_started/python_api.md)。
安装后，修改所选文件中的路径，从仓库根目录运行。各示例保留各自的模型、采样和注意力设置；
改用 Shell 入口的 JSON 属于显式切换配置。

| 用法 | 步数 | Python 入口 |
| --- | --- | --- |
| Edit 2511 LoRA | 8 | [qwen_2511_with_distill_lora.py](inference/qwen_2511_with_distill_lora.py) |
| 2512 LoRA | 8 | [qwen_2512_with_distill_lora.py](inference/qwen_2512_with_distill_lora.py) |
| Qwen Image dynamic LoRA | 4 | [qwen_image_with_distill_lora_dynamic.py](inference/qwen_image_with_distill_lora_dynamic.py) |

2511 和 2512 示例使用与 RTX 4090D 配置匹配的八步 LoRA。原版 Qwen Image 的动态 LoRA 示例使用四步权重。

### 已记录的 DiT 耗时对比

下图为 2025-12-23 记录的 Edit-2511 DiT 耗时对比，不包含预热，也不表示端到端延迟。

![Qwen-Image-Edit-2511](../../assets/figs/qwen/qwen-image-edit-2511.png)
