# EdenLive

[English](README.md) | [简体中文](README_zh.md)

EdenLive 根据代理录屏、目标首帧和文本提示生成视频。本文说明 Wan2.2 5B 自回归推理。公开任务统一为 `v2v`：`--video_path` 提供录屏，`--image_path` 提供目标首帧。

## 准备模型

按 LightX2V [快速开始](../../docs/ZH_CN/source/getting_started/quickstart.md)安装环境，下载 [EdenLive 权重](https://huggingface.co/VAST-AI/EdenLive)，在仓库根目录运行以下命令。

```bash
hf download VAST-AI/EdenLive --local-dir ./models/EdenLive
```

向使用[权重映射 Skill](../../tools/convert/map_keys/SKILL_ZH.md) 的助手提供 EdenLive 源代码路径，并交给它以下任务。

> 对照源推理代码、LightX2V EdenLive 加载器和权重布局，生成并运行独立脚本，将 `./models/EdenLive` 转到 `./models/EdenLive-x2v`。核对所选配置的 DiT、UMT5 和 CLIP，保留训练好的代理通道、DINO、VAE、分词器和配置，检查转换后的目录能否被加载。

将下面的任务交给[量化 Skill](../../tools/convert/quantize/SKILL_ZH.md)。该配置需要 SM120 FP8-FP16 算子，Proxy 量化依赖 `comfy-kitchen`。

> 根据 RTX 5090 的 FP8 配置，在 `./models/EdenLive-x2v` 中读取 `dit-5b/diffusion_pytorch_model.safetensors`、`umt5/text_encoder/model.safetensors` 和 `vision-encoder/projection.safetensors`。生成并运行独立量化脚本。DiT 和 T5 使用 FP8-FP16 累加。Proxy 的 FP8 误差会在生成中放大，请使用分组 256 的 INT8 ConvRot。将三份权重写到配置指定的 `quantized/` 路径，复用已有权重前核对量化策略和缩放值。

## 运行

RTX 5090 保留两份配置：

- [最终 FP8 配置](../../configs/edenlive/realtime/wan22_5b_ar_fp8_f16_accum_sage_lighttae_async_5090.json)
- [BF16 对照配置](../../configs/edenlive/realtime/wan22_5b_ar_bf16_sage_lighttae_async_5090.json)

```bash
export MODEL_PATH="$PWD/models/EdenLive-x2v"
export IMAGE_PATH=/path/to/cover.png
export VIDEO_PATH=/path/to/recording.mp4
export PROMPT="A cinematic scene with detailed, realistic lighting."
export OUTPUT_PATH="$PWD/edenlive_output.mp4"
CUDA_VISIBLE_DEVICES=0 bash scripts/edenlive/run_5090.sh
```

`run_5090.sh` 默认使用 FP8 配置。运行 BF16 时，在同一命令中将 `CONFIG_PATH` 设为 BF16 JSON。迁移模型时，需要修改复制后的 JSON 中模型、量化权重及 LightTAE 的路径。两份配置都开启 Sage、warmup、DiT compile/CUDA Graph、流式 LightTAE 和顶层异步解码；`vae_use_compile` 独立控制解码器编译。KV offload 关闭。

## SOL 注意力、静态 NVFP4 和 LightVAE

将 `CONFIG_PATH` 指向 realtime 目录中的 `wan22_5b_ar_sol_nvfp4_lightvae_5090.json`，将 `dit_quantized_ckpt` 指向静态 NVFP4 DiT 权重。每个量化线性层都需要包含 `weight`、`weight_scale`、`input_global_scale` 和 `alpha`。加载时直接从权重中读取后两个 FP32 标量。

将 `lightvae_path` 指向兼容的 Wan2.2 解码器。T5 和 Proxy 沿用上面 FP8 配置的权重。

环形缓存的查询长度和 KV 长度可以不同。使用项目固定版本的 Sana SM120 后端时，在含 `sol_attn/` 的后端目录用 `patch -p1` 应用 `scripts/edenlive/sol_sm120_rectangular.patch`。此配置开启 SOL 严格模式，LightVAE 解码器需提供 `optimize_inference`。

启用 DiT CUDA Graph 且 KV 常驻设备时，`ar_config.merge_commit_graph` 可将最后一层的 KV 写入并入前面各层的提交图。启用异步 VAE 时，`ar_config.overlap_vae_commit` 可让后续块的解码与 KV 提交重叠。首块先完成条件帧更新，再解码。这两个开关默认关闭。

在 RTX 5090 的 81 帧复测中，SOL 长短 Q/KV 配置使用相同种子重复请求时，从第二块开始出现 latent 差异，关闭以上两个调度开关也能复现。换用 SageAttention2 后，各调度配置的逐块 latent 和解码输出一致。

## RTX 5090 实测

完整官方 cryo-crossing case：717 个实际视频帧、1280×704、24 FPS、七段定时 prompt、四步去噪、每块三个 latent 帧、窗口 18、sink 6。各行均为排除预热后的一次正式请求。

| 实现 / GPU | Generation FPS ↑ | Inference FPS ↑ | 首块延迟 ms ↓ | 出块间隔 P95 ms ↓ | RTF@fps24 ↓ | Peak allocated GiB ↓ | Peak reserved GiB ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 官方源码 BF16 / RTX 5090 | 13.4663 | 11.6319 | 9083.1971 | 908.8465 | 2.0633 | 21.3601 | 25.3223 |
| LightX2V FP8 / RTX 5090 | **25.2811** | **25.1732** | **509.6956** | **511.9061** | **0.9534** | **23.3308** | **24.9082** |
