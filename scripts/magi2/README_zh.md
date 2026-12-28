# MAGI-2

[English](README.md) | [简体中文](README_zh.md)

使用 8 张 GPU，需 PyTorch 2.11+ 和 Triton 3.6+。已验证 Transformers 5.17.0 和 5.27.1。以下命令在仓库根目录执行。

## 下载权重

```bash
src=/path/to/MAGI-2
hf download sand-ai/MAGI-2 --local-dir "$src"
hf download Qwen/Qwen3.5-27B --local-dir "$src/text_encoder"
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir "$src/vae"
hf download earlab/EAR_VAE pretrained_weight/ear_vae_44k.pyt --local-dir "$src/ear_vae"
```

## 启动推理

在启动脚本中将 `lightx2v_path` 设为仓库根目录，`model_path` 设为权重目录，然后运行对应命令。默认使用 H100 BF16 配置。

```bash
bash scripts/magi2/run_magi2_t2av_8gpu.sh      # 文生音视频
bash scripts/magi2/run_magi2_i2av_8gpu.sh      # 首帧图生音视频
bash scripts/magi2/run_magi2_ref_8gpu.sh       # 多模态参考
bash scripts/magi2/server/start_server_8gpu.sh # HTTP 服务
```

启动 HTTP 服务后，可在另一终端运行[文生音视频](server/post_magi2_t2av.py)或[图生音视频](server/post_magi2_i2av.py)示例。

## 选择配置

将脚本中的 `--config_json` 改为与显卡和权重匹配的配置。用 `--seconds` 设置时长，`--resolution` 选择 540p 或 720p，`--fps` 选择 12.5 或 25。

| GPU | 配置 |
| --- | --- |
| H100 80 GB | [BF16](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_offload.json) · [FP8](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_fp8_offload.json) · [FP8 + Sage2](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_fp8_sage_attn2_triton.json) · [FP8 + 稀疏 Sage2](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_fp8_sage_attn2_sparse.json) |
| RTX 5090 32 GB | [BF16](../../configs/magi2/5090/magi2_5090_8gpu_sp8_ep8_bf16.json) · [FP8](../../configs/magi2/5090/magi2_5090_8gpu_sp8_ep8_fp8.json) · [NVFP4](../../configs/magi2/5090/magi2_5090_8gpu_sp8_ep8_nvfp4.json) |
| 单卡 240 GB | [BF16 全常驻](../../configs/magi2/magi2_8gpu_sp8_ep8.json) |
| Moore Threads S5000 | [BF16 卸载](../../configs/magi2/platforms/musa_s5000/magi2_8gpu_sp8_ep8_musa_offload.json) · [FP8](../../configs/magi2/platforms/musa_s5000/magi2_8gpu_sp8_ep8_musa_fp8.json) · [FP8 卸载](../../configs/magi2/platforms/musa_s5000/magi2_8gpu_sp8_ep8_musa_fp8_offload.json) |
| Biren BR166M | [540p · 12.5 fps](../../configs/magi2/platforms/biren_br166m/magi2_biren_8gpu_sp8_ep8_540p_12p5hz.json) · [720p · 25 fps](../../configs/magi2/platforms/biren_br166m/magi2_biren_8gpu_sp8_ep8_720p_25hz.json) |

BR166M 使用 `PLATFORM=biren_supa`，需安装 `torch_br` 和 `lightx2v-patch-biren`。加载原始 BF16 权重时，仅对路由专家做 W8A16 量化。请移除脚本中的 `--seconds`、`--resolution` 和 `--fps`，以使用预设的 5 秒时长、分辨率和帧率。

S5000 使用 `PLATFORM=musa`，将 `model_path` 指向模型根目录。FP8 预设要求 `base/` 和 `text_encoder/` 都已离线量化为 E4M3，每个输出通道对应一个 FP32 缩放因子。索引支持 `fp8-sgl` 和 `fp8-triton`。推理时，线性层和 MoE 逐 token 动态量化激活值，注意力使用 BF16。

稠密 Sage2 需要支持 `return_lse=True` 的 `sageattention`。稀疏 Sage2 默认 `sage2_sparsity=0.8`，可能影响生成质量。

## 量化权重

准备 FP8 或 NVFP4 权重时，请参考[量化 Skill](../../tools/convert/quantize/SKILL.md#other-models-and-backends)。
