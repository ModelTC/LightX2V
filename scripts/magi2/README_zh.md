# MAGI-2

[English](README.md) | [简体中文](README_zh.md)

LightX2V 支持在 **7 个芯片平台**上运行 MAGI-2，覆盖 NVIDIA H100 和 RTX 5090、昇腾 950 NPU、摩尔线程 S5000、海光 BW1000、沐曦（MetaX）C500、寒武纪 MLU590 和壁仞 BR166M。

阅读 [MAGI-2 推理优化技术博客](https://light-ai.top/LightX2V-BLOG/posts/MAGI-2-Inference-Optimization/)，了解稀疏注意力、GPU 权重常驻和多平台部署的实现细节。

MAGI-2 支持文生音视频、首帧图生音视频和多模态参考生成。请先在[各平台推理配置](#各平台推理配置)中选择与硬件匹配的配置，再从仓库根目录执行以下命令。

## 下载权重

以下两种下载方式任选其一。将 `model_path` 设为本地模型根目录。

### 🔥 FP8 权重（推荐）

[lightx2v/MAGI-2-FP8](https://huggingface.co/lightx2v/MAGI-2-FP8) 包含经过 FP8 量化的 DiT 和 Qwen3.5 文本编码器，以及保留原始精度的音视频 VAE。完整模型约 521 GB，一条命令即可下载全部组件。

```bash
model_path=/path/to/MAGI-2-FP8
hf download lightx2v/MAGI-2-FP8 --local-dir "$model_path"
```

将 `--model_path` 指向下载目录。H100 FA3 预设会从权重索引自动识别 FP8，无需修改 JSON 配置。

### 原始 BF16 权重

分别下载 [sand-ai/MAGI-2](https://huggingface.co/sand-ai/MAGI-2)、文本编码器和音视频 VAE 权重。

```bash
model_path=/path/to/MAGI-2
hf download sand-ai/MAGI-2 --local-dir "$model_path/base"
hf download sand-ai/MAGI-2-TurboVAED --local-dir "$model_path/turbo_vae"
hf download Qwen/Qwen3.5-27B --local-dir "$model_path/text_encoder"
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir "$model_path/vae"
hf download earlab/EAR_VAE pretrained_weight/ear_vae_44k.pyt --local-dir "$model_path/ear_vae"
```

下载全部组件后，也可以[在本地将 BF16 模型转换为 FP8](../../tools/convert/quantize/SKILL.md#magi-2)。

## 在 8 张 H100 上推理

8 卡 NVIDIA 预设需要 PyTorch 2.11+ 和 Triton 3.6+。已验证的 Transformers 版本为 5.17.0 和 5.27.1。

使用 Docker 进行 NVIDIA 推理时，可在宿主机上运行以下命令拉取 LightX2V 镜像。

```bash
docker pull lightx2v/lightx2v:261230-torch211-cu130
```

### 使用 FP8 或 BF16 权重生成音视频

下载完成后，在同一终端执行以下命令。该示例使用 16 步去噪，生成一段 10 秒的 720p 视频，帧率为 25 fps，包含同步音频。

```bash
lightx2v_path="$PWD"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
source scripts/base/base.sh
mkdir -p save_results

torchrun --standalone --nproc_per_node=8 -m lightx2v.infer \
  --model_cls magi2 --task t2av \
  --model_path "$model_path" \
  --config_json configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_offload.json \
  --prompt "A golden retriever runs along the beach at sunset. Waves break on the shore." \
  --seconds 10.0 --aspect_ratio 16:9 --resolution 720p --fps 25 \
  --seed 42 --save_result_path save_results/magi2_t2av.mp4
```

### 选择启动脚本

在所选脚本中，将 `lightx2v_path` 设为仓库根目录，`model_path` 设为对应的权重目录。**文生音视频脚本默认都使用 FP8 权重。** 如果使用原始 BF16 权重，请将稠密版脚本中的 `--config_json` 改为上例的 FA3 配置路径。

| 任务 | 启动脚本 | H100 默认配置 |
| --- | --- | --- |
| 文生音视频（T2AV） | [run_magi2_t2av_8gpu.sh](run_magi2_t2av_8gpu.sh) | FP8 + 自研 Sage2 |
| 文生音视频（变分辨率） | [run_magi2_t2av_8gpu_progressive.sh](run_magi2_t2av_8gpu_progressive.sh) | FP8 + 自研 Sage2 |
| 文生音视频（稀疏注意力） | [run_magi2_t2av_8gpu_sparse.sh](run_magi2_t2av_8gpu_sparse.sh) | FP8 + 自研 Sage2（80% 稀疏） |
| 首帧图生音视频（I2AV，`--image_path`） | [run_magi2_i2av_8gpu.sh](run_magi2_i2av_8gpu.sh) | BF16 或 FP8 + FA3 |
| 多模态参考生成（`--reference_groups`） | [run_magi2_ref_8gpu.sh](run_magi2_ref_8gpu.sh) | BF16 + FA3 |
| HTTP 服务 | [server/start_server_8gpu.sh](server/start_server_8gpu.sh) | BF16 + FA3 |

例如，运行 `bash scripts/magi2/run_magi2_t2av_8gpu.sh` 即可根据文本生成音视频。若选择 HTTP 服务，启动后可在另一终端运行[文本请求示例](server/post_magi2_t2av.py)或[图片请求示例](server/post_magi2_i2av.py)。

### 文生音视频变分辨率推理

标准脚本默认在 720p、25 fps 下运行全部 16 步。变分辨率模式从 540p 开始，两个阶段的帧率都保持在 25 fps。

运行 `MODEL_PATH="$model_path" bash scripts/magi2/run_magi2_t2av_8gpu_progressive.sh`，或在标准命令中加入 `--progressive_resolution --infer_steps 16`，即可对单次请求启用变分辨率推理。如需默认启用，可在 `request_defaults` 中设置 `"progressive_resolution": true`。即使配置中指定了 Taylor 跳步，变分辨率模式也会执行全部 16 + 4 步。

以默认的 10 秒、16:9 视频为例，两个阶段的处理流程如下。

1. 在 540p（896 × 512）下完成 16 步去噪，解码得到 249 帧，此时不重复末帧。在像素空间用双线性插值将每帧放大到 720p（1280 × 720），再用 Wan2.2 VAE 在内存中重新编码全部 249 帧。完整保留音频潜变量，无需裁剪。
2. 按原始时间表中第 13 步开始时各自的噪声强度，分别给视频和音频潜变量加噪，然后在 720p 下联合执行第 13 至 16 步去噪。最终解码后重复末帧一次，输出 250 帧、25 fps 的视频。

整个过程无需读写临时 MP4，也无需 MAGI-2 Preview 权重。

### 设置时长、分辨率和帧率

脚本中显式指定的参数会覆盖配置文件中的 `request_defaults`。T2AV 脚本都指定了 `--seconds 10.0 --aspect_ratio 16:9 --resolution 720p --fps 25`。如需单阶段输出 540p、12.5 fps 的视频，请在标准脚本中同时修改 `--resolution` 和 `--fps`。

| 示例 | 宽 × 高 | 启动参数 |
| --- | --- | --- |
| 540p，12.5 fps | 896 × 512 | `--aspect_ratio 16:9 --resolution 540p --fps 12.5` |
| 720p，25 fps | 1280 × 720 | `--aspect_ratio 16:9 --resolution 720p --fps 25` |

其他宽高比对应的尺寸见[分辨率预设](../../lightx2v/models/networks/magi2/output_spec.py)。用 `--save_result_path` 指定输出文件。

## 各平台推理配置

将 `--config_json` 设为与硬件和权重匹配的配置文件路径。

| 硬件 | 配置文件 |
| --- | --- |
| H100 80 GB | [BF16 + FA3](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_offload.json) · [FP8 + FA3](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_fp8_offload.json) · [FP8 + 自研 Sage2](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_fp8_sage_attn2_triton.json) · [FP8 + 稀疏 Sage2](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_fp8_sage_attn2_sparse.json) |
| RTX 5090 32 GB | [BF16](../../configs/magi2/5090/magi2_5090_8gpu_sp8_ep8_bf16.json) · [FP8](../../configs/magi2/5090/magi2_5090_8gpu_sp8_ep8_fp8.json) · [NVFP4 注意力](../../configs/magi2/5090/magi2_5090_8gpu_sp8_ep8_nvfp4.json) |
| 昇腾 950 NPU | [MindIE](../../configs/magi2/platforms/ascend_npu/magi2_npu_sp8_ep8_mindie.json) · [MindIE BF16](../../configs/magi2/platforms/ascend_npu/magi2_npu_sp8_ep8_mindie_bf16.json) · [MindIE W8A8](../../configs/magi2/platforms/ascend_npu/magi2_npu_sp8_ep8_mindie_w8a8.json) · [RainFusion BF16](../../configs/magi2/platforms/ascend_npu/magi2_npu_sp8_ep8_mindie_rainfusion_bf16.json) · [RainFusion FP8](../../configs/magi2/platforms/ascend_npu/magi2_npu_sp8_ep8_mindie_rainfusion_fp8.json) · [MXFP4 W4A4 + EQBSA](../../configs/magi2/platforms/ascend_npu/magi2_npu_sp8_ep8_mindie_mxfp4.json) |
| 摩尔线程 S5000 | [BF16 卸载](../../configs/magi2/platforms/musa_s5000/magi2_8gpu_sp8_ep8_musa_offload.json) · [FP8](../../configs/magi2/platforms/musa_s5000/magi2_8gpu_sp8_ep8_musa_fp8.json) · [FP8 卸载](../../configs/magi2/platforms/musa_s5000/magi2_8gpu_sp8_ep8_musa_fp8_offload.json) |
| 海光 BW1000 | [8 卡 BF16](../../configs/magi2/platforms/hygon_bw1000/magi2_bw1000_8gpu_sp8_ep8_bf16.json) · [8 卡常驻服务](../../configs/magi2/platforms/hygon_bw1000/magi2_bw1000_8gpu_resident.json) · [16 卡常驻服务](../../configs/magi2/platforms/hygon_bw1000/magi2_bw1000_16gpu_resident.json) |
| MetaX C500 | [BF16](../../configs/magi2/platforms/metax_c500/magi2_c500_16gpu_sp16_ep16_offload.json) |
| 寒武纪 MLU590 | [BF16 卸载](../../configs/magi2/platforms/mlu590/magi2_8gpu.json) |
| 壁仞 BR166M | [540p / 12.5 fps](../../configs/magi2/platforms/biren_br166m/magi2_biren_8gpu_sp8_ep8_540p_12p5hz.json) · [720p / 25 fps](../../configs/magi2/platforms/biren_br166m/magi2_biren_8gpu_sp8_ep8_720p_25hz.json) |
