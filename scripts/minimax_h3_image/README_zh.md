# MiniMax-H3-Image

[English](README.md) | [简体中文](README_zh.md)

支持文生图（`t2i`）和参考图生成／编辑（`i2i`），共用 MiniMax-H3-Image 权重和六步 PDD 调度。`i2i` 支持单张及多张参考图。

## 运行前准备

模型权重：[MiniMaxAI/MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image)。

先安装 LightX2V 及对应设备的依赖。Qwen3-VL 视觉编码器要求 `transformers>=5.15.0`，需要包含 `get_vision_interpolation_indices_and_weights` 接口。

下文命令均从仓库根目录执行。新终端先设置路径并加载基础环境：

```bash
lightx2v_path=/path/to/LightX2V
model_path=/path/to/MiniMax-H3-Image

cd "$lightx2v_path"
source "$lightx2v_path/scripts/base/base.sh"
```

`model_path` 指向完整的模型根目录，包含 Transformer、Qwen3-VL、VAE、Tokenizer／Processor，以及 `pdd_config.json`、`pdd_fused_heads.safetensors`。

使用推理脚本、服务启动脚本或缓存生成脚本前，先修改脚本内的 `lightx2v_path`、`model_path` 和 `CUDA_VISIBLE_DEVICES`。

## AdaLN 缓存

**示例配置默认启用 AdaLN 缓存；首次推理或启动服务前，需要先生成匹配的缓存。已有匹配缓存时可跳过。**

```bash
bash tools/cache_minimax_h3_adaln/run_cache_minimax_h3_image_adaln.sh
```

[缓存生成脚本](../../tools/cache_minimax_h3_adaln/run_cache_minimax_h3_image_adaln.sh) 只需单卡。日志出现 `AdaLN cache saved to` 表示生成完成。推理和服务会根据模型与调度自动查找缓存。

默认配置为：

```json
{
  "use_adaln_cache": true,
  "adaln_cache_dir": "~/.cache/lightx2v/adaln"
}
```

当前模型的默认缓存目录为：

```text
~/.cache/lightx2v/adaln/minimax_h3_image/
└── image_06steps_1.000_0.9675_0.8875_0.7500_0.5328_0.2320/
    ├── manifest.json
    └── adaln_cache.safetensors
```

目录名包含推理步数和每一步的 sigma，每个 sigma 保留四位有效数字，包含末尾零；调度末尾用于结束积分的 `0.0` 不拼入目录名。`~` 为运行进程所属用户的主目录。

相同模型和调度的缓存可在 T2I、I2I、不同提示词、参考图、seed、输出尺寸及 TP／SP 配置间复用。更改调度时间步或生成缓存所用的 AdaLN 相关权重后，需要重新生成。`manifest.json` 校验精确时间步及缓存结构，不记录或检查 checkpoint 文件指纹、PDD 配置哈希和运行环境信息。

生成工具遇到同名目录会报 `FileExistsError`；需要重建时，先移走旧缓存目录，或修改 `adaln_cache_dir`，并让生成缓存与推理使用相同的缓存根目录。

## CLI 离线推理

| 配置 | 设备 | DiT | CPU 卸载 | 最小生成面积 | 启动脚本 |
| --- | --- | --- | --- | --- | --- |
| [默认单卡](../../configs/minimax_h3_image/minimax_h3_image.json) | 1 × H100 | 单卡 | 整模型 | 2048 × 2048 | [`run_minimax_h3_image_t2i.sh`](run_minimax_h3_image_t2i.sh) |
| [默认多卡](../../configs/minimax_h3_image/minimax_h3_image_sp4.json) | 4 × H100 | SP4 | 关闭 | 2048 × 2048 | [`run_minimax_h3_image_t2i_sp4.sh`](run_minimax_h3_image_t2i_sp4.sh) |
| [I2I](../../configs/minimax_h3_image/5090/minimax_h3_image_i2i_5090.json) | 4 × 5090 | TP4 | DiT 分块 | 1024 × 1024 | [`run_minimax_h3_image_i2i_5090.sh`](5090/run_minimax_h3_image_i2i_5090.sh) |

在仓库根目录运行表中对应的脚本，如 `bash scripts/minimax_h3_image/run_minimax_h3_image_t2i.sh`。两个 T2I 脚本默认输出 4096 × 4096，RTX 5090 的 I2I 脚本默认读取 `$model_path/examples/reference1.png` 并输出 1024 × 1024。PNG 保存到 `save_results/`。

两份 H100 配置都支持 T2I 和 I2I，预热和编译默认开启。两份四卡配置都使用 Qwen3-VL TP4 和 VAE 分块并行，启动时设 `--nproc_per_node=4`。

在 RTX 5090 上运行 I2I 时，先替换 `text_encoder_path` 和 `adaln_cache_dir` 中的 `/path/to/`，在缓存脚本和 I2I 脚本中将 `--config_json` 指向同一份本地配置。该配置关闭预热，开启 VAE 解码 CUDA Graph。

保存 JPEG 或 WebP 时可以同时指定文件名和编码质量，例如 `--save_result_path result.webp --quality 80`。T2I 和 I2I 都接受 0 到 100 的整数。请求和部署都省略质量时，OpenCV 对 JPEG 使用质量 95，对 WebP 使用无损编码。显式指定 WebP 质量时使用有损编码，0 按 1 处理。选择 Pillow 保存文件时，省略质量会使用 Pillow 自身的默认值。PNG 忽略这个参数。Python 和 HTTP 请求使用同名字段 `quality`，部署 JSON 可通过 `request_defaults.quality` 设置默认值。

## 服务与 POST 请求

单卡和四卡服务都支持 `t2i` 和 `i2i`。准备好 AdaLN 缓存，在所选脚本中设置 `lightx2v_path`、`model_path` 和 `CUDA_VISIBLE_DEVICES`。在仓库根目录选一条命令启动服务。

| 设备 | 配置 | 启动命令 |
| --- | --- | --- |
| 1 × H100 | [`minimax_h3_image.json`](../../configs/minimax_h3_image/minimax_h3_image.json) | `bash scripts/minimax_h3_image/server/start_server.sh` |
| 4 × H100 · SP4 | [`minimax_h3_image_sp4.json`](../../configs/minimax_h3_image/minimax_h3_image_sp4.json) | `bash scripts/minimax_h3_image/server/start_server_sp4.sh` |

模型加载完成后，在另一终端运行 T2I 请求脚本。单卡和四卡共用同一个脚本，默认请求 4096 × 4096 的图片。

```bash
python scripts/minimax_h3_image/server/post_t2i.py
```

用返回的任务 ID 查询 `GET /v1/tasks/{task_id}/status`，完成后从 `GET /v1/tasks/{task_id}/result` 下载结果。
