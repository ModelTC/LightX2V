# Kandinsky S2V 1.0

[English](README.md) | [简体中文](README_zh.md)

`kandinsky_s2v` 使用 `s2v` 任务，根据语音驱动参考图像中的人物。Lite 和 Pro 基础模型使用 Flow Matching Euler 采样和文本、语音联合引导。Lite-distill 和 Pro-distill 使用 16 步 π-Flow 采样，无需引导。每个片段长 5 秒（25 fps，共 125 帧），后续片段使用前一片段的结尾作为条件。仅输出完整的视频帧，时长取语音长度与所设片段上限中的较短者。

## 准备

Diffusers 格式的模型权重：[Lite](https://huggingface.co/kandinskylab/Kandinsky-S2V-1.0-Lite-Diffusers) · [Pro](https://huggingface.co/kandinskylab/Kandinsky-S2V-1.0-Pro-Diffusers) · [Lite-distill](https://huggingface.co/kandinskylab/Kandinsky-S2V-1.0-Lite-distill-Diffusers) · [Pro-distill](https://huggingface.co/kandinskylab/Kandinsky-S2V-1.0-Pro-distill-Diffusers)。将 `model_path` 设为下载目录，其中包含 `transformer/`、`scheduler/`、`vae/`（HunyuanVideo）、`text_encoder/` 和 `tokenizer/`（Qwen2.5-Omni Thinker）以及 `text_encoder_2/` 和 `tokenizer_2/`（CLIP）。

请使用支持 BF16 的 CUDA GPU。预设已在 PyTorch 2.13.0+cu130 上验证。编译时使用 Inductor 的 `emulate_precision_casts` 选项。

在仓库根目录运行 `pip install -e '.[kandinsky-s2v]'` 安装音频依赖和 Omni 语音编码器所需的 Transformers 5。输出带声音的 MP4 需要 FFmpeg。脚本设置了两个必需的精度变量：主路径使用 `DTYPE=BF16`，时间嵌入、调制和归一化层使用 `SENSITIVE_LAYER_DTYPE=FP32`，权重中这些层本身就是 FP32。

先编辑需要使用的启动脚本，将 `lightx2v_path` 和 `model_path` 设为实际路径，检查 `CUDA_VISIBLE_DEVICES` 和 `--config_json`。启动脚本直接使用其中的设置。请从下表选择与权重和 GPU 数量匹配的配置。基础模型使用 `s2v_base` 系列，蒸馏模型使用 `s2v_distill` 系列。单卡或四卡按块卸载时，选择文件名以 `_offload.json` 结尾的配置。

## CLI

在仓库根目录选择一条命令。单卡和双卡示例使用 Lite-distill，四卡使用 Pro，八卡使用 Pro-distill。SP8 仅支持 Pro 和 Pro-distill。

```bash
bash scripts/kandinsky_s2v/run_kandinsky_s2v.sh
bash scripts/kandinsky_s2v/run_kandinsky_s2v_sp2.sh
bash scripts/kandinsky_s2v/run_kandinsky_s2v_sp4.sh
bash scripts/kandinsky_s2v/run_kandinsky_s2v_sp8.sh
```

脚本将带音频的 MP4 写入 `save_results/`。

## HTTP 服务

按相同方式编辑服务启动脚本。以双卡 Lite-distill 为例，运行以下命令。

```bash
bash scripts/kandinsky_s2v/server/start_server_sp2.sh
```

单卡使用 [start_server.sh](server/start_server.sh)，四卡使用 [start_server_sp4.sh](server/start_server_sp4.sh)，八卡使用 [start_server_sp8.sh](server/start_server_sp8.sh)。

模型加载完成后，在另一终端发送请求。[post_s2v.py](server/post_s2v.py) 以 Base64 发送图像和语音，并打印任务 ID。

```bash
python scripts/kandinsky_s2v/server/post_s2v.py
```

查询状态，任务完成后下载视频。服务端同时将视频保存在 `save_results/server_cache/outputs/` 下。

```bash
TASK_ID=replace_with_task_id
curl http://localhost:8000/v1/tasks/$TASK_ID/status
curl -o kandinsky_s2v.mp4 http://localhost:8000/v1/tasks/$TASK_ID/result
```

## 请求参数

CLI 使用 `--name value`，HTTP 请求使用同名 JSON 字段。

| 参数 | 说明 |
| --- | --- |
| `image_path` | 说话人的参考图像，必填。 |
| `audio_path` | 语音，必填。会重采样为 16 kHz 单声道，长度须至少达到一帧（40 毫秒）。仅输出完整的视频帧。 |
| `prompt` | 文本提示词。留空则使用模型调优时的参考说话人提示词。 |
| `negative_prompt` | 仅用于启用引导的基础模型。留空时使用参考实现的默认负向提示词。 |
| `size` | `[height, width]`：`[512, 512]`、`[768, 512]` 或 `[512, 768]`。默认选择与图像宽高比最接近的尺寸。图像先缩放至覆盖该尺寸，再居中裁剪。 |
| `num_chunks` | 5 秒片段数的上限，必须为正整数。默认覆盖整段语音。例如，对 12 秒语音设置 `--num_chunks 2` 时，输出的视频与音频均为 10 秒。 |
| `seed` | 初始噪声的随机种子。 |

语音编码器最多接受 300 秒，因此一段语音最多对应 60 个片段。

## 配置

| GPU 数 | 模式 | 基础模型 | 蒸馏模型 |
| --- | --- | --- | --- |
| 1 | 单卡 | [s2v_base.json](../../configs/kandinsky_s2v/s2v_base.json) | [s2v_distill.json](../../configs/kandinsky_s2v/s2v_distill.json) |
| 1 | 单卡 + 块卸载 | [s2v_base_offload.json](../../configs/kandinsky_s2v/s2v_base_offload.json) | [s2v_distill_offload.json](../../configs/kandinsky_s2v/s2v_distill_offload.json) |
| 2 | Ulysses SP2 | [s2v_base_sp2.json](../../configs/kandinsky_s2v/s2v_base_sp2.json) | [s2v_distill_sp2.json](../../configs/kandinsky_s2v/s2v_distill_sp2.json) |
| 4 | Ulysses SP4 | [s2v_base_sp4.json](../../configs/kandinsky_s2v/s2v_base_sp4.json) | [s2v_distill_sp4.json](../../configs/kandinsky_s2v/s2v_distill_sp4.json) |
| 4 | Ulysses SP4 + 块卸载 | [s2v_base_sp4_offload.json](../../configs/kandinsky_s2v/s2v_base_sp4_offload.json) | [s2v_distill_sp4_offload.json](../../configs/kandinsky_s2v/s2v_distill_sp4_offload.json) |
| 8 | Ulysses SP8（仅 Pro 系列） | [s2v_base_sp8.json](../../configs/kandinsky_s2v/s2v_base_sp8.json) | [s2v_distill_sp8.json](../../configs/kandinsky_s2v/s2v_distill_sp8.json) |

基础模型的启动配置中，`infer_steps` 是每个片段的 Euler 更新次数，默认 49，对应 Diffusers 的 `num_inference_steps=50`。默认 `guidance_scale=3.0`。每步先使用正向提示词和语音，再使用负向提示词和置零的语音特征。设为 1.0 时跳过第二次前向计算。

所有配置均默认启用 `torch.compile` 和启动预热。设 `"use_compile": false` 可关闭编译。设 `"warmup": false` 可跳过启动时每种分辨率的一步去噪和解码。两者都设为 `false` 即可使用不预热的 eager 推理。仅开启编译时，首次请求会触发编译。

启动脚本通过 Ulysses 将视觉序列分配到单个节点上的多张 GPU。默认权重加载器使用全局 rank 作为设备索引，因此这里的说明仅适用于单节点。使用 `torchrun` 为每张 GPU 启动一个进程。进程数必须等于 `parallel.seq_p_size` 并整除注意力头数（Lite 为 28，Pro 为 32）。rank 0 负责编码、广播输入和解码视频。

所有配置均在请求之间将 Omni Thinker 和 CLIP 卸载至 CPU。卸载配置还会在不使用 VAE 时将其移至 CPU，并通过两个 GPU 缓冲区流式加载视觉 DiT 块。使用 `"cpu_offload": true` 和 `"offload_granularity": "block"` 启用分块传输。`text_encoder_cpu_offload` 和 `vae_cpu_offload` 可独立设置。

标准配置启用 `dit_offload_during_decode`。当显存不足时，rank 0 在 VAE 解码期间临时将部分 DiT 块移至 CPU，解码后再恢复。512 × 768 和 768 × 512 的估算显存预算为 48 GiB，512 × 512 为 32 GiB。请为临时权重预留主机内存。设为 `false` 或在自定义配置中省略此项可关闭该行为。启用 `cpu_offload` 时，视觉块已在 CPU 上，不会重复转移。

注意力使用 PyTorch SDPA（`attn_type: "torch_sdpa"`），这是唯一支持的后端。

视觉模块逐块编译。时间步嵌入的 SiLU、前馈网络的 GELU、LayerNorm、RMSNorm、RoPE 和本地 SDPA 通过自定义算子保留原始的 PyTorch 实现。这样 PyTorch 可以在运行时根据与 eager 相同的设置选择 SDPA 内核。FP32 激活和归约结果的微小差异会改变 BF16 的舍入，并可能通过 FramePack 传到后续片段。默认的 Inductor 后端还将 `compile_options.emulate_precision_casts` 设为 `true`，以保留中间结果的 BF16 舍入。硬件、注意力算子或 PyTorch 版本不同仍可能导致结果差异。
