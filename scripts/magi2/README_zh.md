# MAGI-2 / MAGI-2 Preview

[English](README.md) | [简体中文](README_zh.md)

## MAGI-2 正式版

先完成[环境安装](../../docs/ZH_CN/source/getting_started/quickstart.md)。以下示例使用单机 8 张 H100 80 GB、2 TiB 主机内存、PyTorch 2.11、FlashAttention 2 和 `transformers==5.17.0`。安装与 PyTorch 和 CUDA 匹配的 `flash-attn`，并准备 `av` 和 `imageio-ffmpeg`。正式版与 Preview 都使用 `--model_cls magi2`。正式版配置选择 `model_variant=base`。

```bash
hf download sand-ai/MAGI-2 --local-dir /path/to/MAGI-2
hf download Qwen/Qwen3.5-27B --local-dir /path/to/MAGI-2/text_encoder
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir /path/to/MAGI-2/vae
hf download earlab/EAR_VAE pretrained_weight/ear_vae_44k.pyt --local-dir /path/to/MAGI-2/ear_vae
```

将脚本的 `lightx2v_path` 和 `model_path` 分别指向仓库及包含 `base/`、`turbo_vae/`、`vae/`、`ear_vae/` 和 `text_encoder/` 的目录。可用软链接复用已有权重。配置文件也支持分别指定各组件的路径。

[8 卡配置](../../configs/magi2/magi2_8gpu.json) 使用 Ulysses SP8 和 EP8，同一组卡同时切分序列和专家头。每卡的主干权重仍超过 80 GB，请保留 `cpu_offload=true`、`offload_granularity=block` 及 `pin_cpu_memory=true`，以双缓冲预取下一层。文本编码器和 VAE 独立卸载。可单独关闭 `use_compile` 或 `warmup`，复核 eager 精度时将两项均设为 `false`。主干使用 BF16，门控、路由、归一化和 Euler 更新按模型定义使用 FP32。

```bash
bash scripts/magi2/run_magi2_t2av_8gpu.sh
bash scripts/magi2/run_magi2_i2av_8gpu.sh
```

输出在 `save_results/`。示例用 16 步生成 720p 音视频，文生示例请求 1 秒，图生示例请求 2 秒。可调整 `--seconds` 和 `--size 高 宽`。支持 720×1280、1280×720、832×1120、1120×832、960×960、640×1472。总帧数向上对齐为 4n−2，末帧复制一次，25 fps，44.1 kHz 双声道。保存 MP4 时使用 H.264（CRF 17、medium、无 B 帧），音轨保留视频时长内的完整 AAC 包。要使用原始 Wan 解码器，可设 `video_decoder=wan`。

### 服务和参考素材

```bash
bash scripts/magi2/server/start_server_8gpu.sh
```

另开终端提交请求。客户端输出任务 ID。所有媒体路径都需要服务端可读。服务仅监听本机，限可信用户使用。

```bash
client=scripts/magi2/server/post_magi2.py
id=$(python "$client" --prompt "A dog running along a beach at sunset, with the sound of waves." --output dog.mp4)
curl "http://127.0.0.1:8000/v1/tasks/$id/status"
# After completion
curl -f "http://127.0.0.1:8000/v1/tasks/$id/result" -o dog.mp4

python "$client" --prompt "The scene comes to life, with gentle camera motion." --image "$PWD/assets/inputs/imgs/img_0.jpg" --output image.mp4
python "$client" --prompt "A close-up of ref_1." --reference-groups '[{"image_path":"/path/to/reference.jpg"}]' --output ref.mp4
```

`--image` 固定图生视频的首帧。`--reference-groups`（推理 CLI 为 `--reference_groups`）传 JSON 数组，按顺序对应 `ref_1`、`ref_2` 等。每项可为 `image_path`、`audio_path` 或 `video_path`，视频可附带 `audio_path`。将音频和视频设为同一个路径即可使用视频自带音轨。

### 可选提示词增强

示例直接使用最终提示词。无参考素材时，可在独立的 vLLM 环境启动兼容 OpenAI 的服务，使用官方 MAGI-2 仓库的增强模板。以下以 Qwen3.5-27B 为例，无需 LoRA。第二段在安装了官方依赖的终端执行。图生视频可将 `None` 换成首帧路径。

```bash
vllm serve Qwen/Qwen3.5-27B --port 8080 --api-key local --max-model-len 32768
```

```bash
export MAGI2_PE_API_KEY=local MAGI2_PE_BASE_URL=http://127.0.0.1:8080/v1 MAGI2_PE_MODEL=Qwen/Qwen3.5-27B
prompt=$(cd /path/to/MAGI-2-main && python -c 'from inference.prompt_enhancement.enhancer import enhance_prompt; print(enhance_prompt("A dog runs along the beach", None))')
python scripts/magi2/server/post_magi2.py --prompt "$prompt" --output enhanced.mp4
```

## MAGI-2 Preview

在所选脚本中修改 `lightx2v_path`、`model_path` 和 `CUDA_VISIBLE_DEVICES`。以下命令使用仓库相对路径，也可使用脚本的绝对路径。

### 环境与权重

先完成[环境安装](../../docs/ZH_CN/source/getting_started/quickstart.md)，并下载模型权重：

```bash
hf download sand-ai/MAGI-2-preview --local-dir /path/to/MAGI-2-preview
```

将脚本中的 `model_path` 指向下载好的 `MAGI-2-preview` 完整目录。

### 基础任务

| 任务 | 脚本 | 配置文件 |
| --- | --- | --- |
| 文生音视频（`t2av`） | [run_magi2_preview_t2av_8gpu.sh](run_magi2_preview_t2av_8gpu.sh) | [magi2_preview_8gpu_cfg2_sp4_ep4.json](../../configs/magi2/magi2_preview_8gpu_cfg2_sp4_ep4.json) |
| 图文生音视频（`i2av`） | [run_magi2_preview_i2av_8gpu.sh](run_magi2_preview_i2av_8gpu.sh) | [magi2_preview_8gpu_cfg2_sp4_ep4.json](../../configs/magi2/magi2_preview_8gpu_cfg2_sp4_ep4.json) |

```bash
bash scripts/magi2/run_magi2_preview_t2av_8gpu.sh
bash scripts/magi2/run_magi2_preview_i2av_8gpu.sh
```

在脚本中修改提示词、输入图片路径、`seed` 与输出路径，在 `--config_json` 指定的 JSON 中修改推理参数。80 GB 显存下运行需保留 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`（已在 `scripts/base/base.sh` 中默认导出）。

### 服务与请求

修改 [start_server_preview_8gpu.sh](server/start_server_preview_8gpu.sh) 中的 `lightx2v_path` 和 `model_path` 后，启动 8 卡 HTTP 服务：

```bash
bash scripts/magi2/server/start_server_preview_8gpu.sh
```

提交 `t2av` 或 `i2av` 请求：

```bash
python scripts/magi2/server/post_t2av.py --output ./magi2_t2av.mp4
python scripts/magi2/server/post_i2av.py --image assets/inputs/imgs/img_0.jpg --output ./magi2_i2av.mp4
```
