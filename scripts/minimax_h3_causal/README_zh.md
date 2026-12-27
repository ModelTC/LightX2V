# SenseNova-Realita-V1.0

[English](README.md) | [简体中文](README_zh.md)

LightX2V 模型名为 `minimax_h3_causal`。两种任务都支持参考图和动作提示。`refa2av` 使用参考音频生成视频和语音，`refa2v` 使用输入音频驱动视频。

## 运行前准备

| 权重 | 路径设置 |
| --- | --- |
| [官方模型](https://huggingface.co/sensenova/SenseNova-Realita-V1.0) | 将脚本中的 `model_path` 指向完整模型目录，例如 `/data/models/sensenova/SenseNova-Realita-V1.0`。 |
| [LightX2V FP8](https://huggingface.co/lightx2v/SenseNova-Realita-V1.0-FP8)（**强烈推荐使用**） | 在 FP8 配置中分别填写 `dit_quantized_ckpt`、`text_encoder_quantized_ckpt` 和 `video_vae_quantized_ckpt` 的绝对路径。 |
| [LightX2V GGUF](https://huggingface.co/lightx2v/SenseNova-Realita-V1.0-GGUF) | 任选 Q4_0、Q6_K 或 Q8_0，使用绝对路径加载 `dit/`、`text_encoder/` 和 `video_vae/` 下对应档位的三个权重文件。 |

按任务下载推理示例素材：[refa2av](https://github.com/ModelTC/lightx2v_examples/tree/main/refa2av) 或 [refa2v](https://github.com/ModelTC/lightx2v_examples/tree/main/refa2v)。将 CLI 或 POST 脚本中的素材路径指向下载的文件。将 `lightx2v_path` 设为 LightX2V 仓库根目录，并在该目录运行命令。

按硬件选择 [H100 配置（BF16 SP8、FP8 SP4）](../../configs/minimax_h3_causal/h100)或 RTX 5090 的 [FP8 配置](../../configs/minimax_h3_causal/5090)或 [GGUF 配置](../../configs/minimax_h3_causal/5090/gguf)。使用四卡 H100 的 SP4 配置时，在 `CUDA_VISIBLE_DEVICES` 中指定四张卡，并设置 `--nproc_per_node=4`。

单张 RTX 5090（32 GB）可使用 FP8 [refa2av 配置](../../configs/minimax_h3_causal/5090/refa2av_fp8_1gpu.json)或 [refa2v 配置](../../configs/minimax_h3_causal/5090/refa2v_fp8_1gpu.json)。在启动脚本中设置 `CUDA_VISIBLE_DEVICES=0`，将 `--config_json` 指向所选配置。将分布式启动命令替换为 `python -m lightx2v.infer`（离线推理）或 `python -m lightx2v.server`（HTTP 服务），后面接脚本中对应的任务参数。两种配置均按 block 卸载 DiT 和文本编码器权重。

## AdaLN 缓存

示例配置默认启用 AdaLN 缓存。首次运行每个任务前，在[缓存脚本](../../tools/cache_minimax_h3_adaln/run_cache_minimax_h3_causal_adaln.sh)中设置与推理一致的 `model_path`、`--task` 和 `--config_json`，用一张 GPU 生成一次。

```bash
bash tools/cache_minimax_h3_adaln/run_cache_minimax_h3_causal_adaln.sh
```

## CLI 离线推理

按任务选择一个脚本。两者默认使用 8 张 H100、BF16 和 SP8，输出 MP4 到 `save_results/`。

```bash
bash scripts/minimax_h3_causal/run_minimax_h3_causal_refa2av.sh
bash scripts/minimax_h3_causal/run_minimax_h3_causal_refa2v.sh
```

## 服务与 POST 请求

[启动脚本](server/start_server.sh)默认在 8000 端口提供 `refa2av` 服务。运行 `refa2v` 时，在脚本中同时修改 `--task` 和 `--config_json`。

```bash
bash scripts/minimax_h3_causal/server/start_server.sh
```

服务就绪后，在另一终端运行与任务对应的客户端。请求脚本中的素材路径指向客户端本地文件。

```bash
python scripts/minimax_h3_causal/server/post_refa2av.py
python scripts/minimax_h3_causal/server/post_refa2v.py
```
