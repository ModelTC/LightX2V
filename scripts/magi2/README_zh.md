# MAGI-2-preview

[English](README.md) | [简体中文](README_zh.md)

在所选脚本中修改 `lightx2v_path`、`model_path` 和 `CUDA_VISIBLE_DEVICES`。以下命令使用仓库相对路径，也可使用脚本的绝对路径。

## 环境与权重

先完成[环境安装](../../docs/ZH_CN/source/getting_started/quickstart.md)，并下载模型权重：

```bash
hf download sand-ai/MAGI-2-preview --local-dir /path/to/MAGI-2-preview
```

将脚本中的 `model_path` 指向下载好的 `MAGI-2-preview` 完整目录。

## 基础任务

| 任务 | 脚本 | 配置文件 |
| --- | --- | --- |
| 文生音视频（`t2av`） | [run_magi2_preview_t2av_8gpu.sh](run_magi2_preview_t2av_8gpu.sh) | [magi2_preview_8gpu_cfg2_sp4_ep4.json](../../configs/magi2/magi2_preview_8gpu_cfg2_sp4_ep4.json) |
| 图文生音视频（`i2av`） | [run_magi2_preview_i2av_8gpu.sh](run_magi2_preview_i2av_8gpu.sh) | [magi2_preview_8gpu_cfg2_sp4_ep4.json](../../configs/magi2/magi2_preview_8gpu_cfg2_sp4_ep4.json) |

```bash
bash scripts/magi2/run_magi2_preview_t2av_8gpu.sh
bash scripts/magi2/run_magi2_preview_i2av_8gpu.sh
```

在脚本中修改提示词、输入图片路径、`seed` 与输出路径，在 `--config_json` 指定的 JSON 中修改推理参数。80 GB 显存下运行需保留 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`（已在 `scripts/base/base.sh` 中默认导出）。

## 服务与请求

修改 [start_server_preview_8gpu.sh](server/start_server_preview_8gpu.sh) 中的 `lightx2v_path` 和 `model_path` 后，启动 8 卡 HTTP 服务：

```bash
bash scripts/magi2/server/start_server_preview_8gpu.sh
```

提交 `t2av` 或 `i2av` 请求：

```bash
python scripts/magi2/server/post_t2av.py --output ./magi2_t2av.mp4
python scripts/magi2/server/post_i2av.py --image assets/inputs/imgs/img_0.jpg --output ./magi2_i2av.mp4
```
