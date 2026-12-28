# MAGI-2

[English](README.md) | [简体中文](README_zh.md)

MAGI-2 支持文生音视频、首帧图生音视频和多模态参考生成。请在仓库根目录执行以下命令。

## 下载权重

将 `model_path` 设为模型根目录，下载 MAGI-2、文本编码器和音视频 VAE 权重。

```bash
model_path=/path/to/MAGI-2
hf download sand-ai/MAGI-2 --local-dir "$model_path"
hf download Qwen/Qwen3.5-27B --local-dir "$model_path/text_encoder"
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir "$model_path/vae"
hf download earlab/EAR_VAE pretrained_weight/ear_vae_44k.pyt --local-dir "$model_path/ear_vae"
```

## 在 8 张 H100 上推理

8 卡 NVIDIA 预设需要 PyTorch 2.11+ 和 Triton 3.6+。已验证的 Transformers 版本为 5.17.0 和 5.27.1。

### 使用原始 BF16 权重生成音视频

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

在所选脚本中，将 `lightx2v_path` 设为仓库根目录，`model_path` 设为对应的权重目录。**两个文生音视频脚本默认都使用 FP8 权重。** 如果使用刚下载的 BF16 权重，请将稠密版脚本中的 `--config_json` 改为上例的 BF16 配置路径。

| 任务 | 启动脚本 | H100 默认配置 |
| --- | --- | --- |
| 文生音视频（T2AV） | [run_magi2_t2av_8gpu.sh](run_magi2_t2av_8gpu.sh) | FP8 + 自研 Sage2 |
| 文生音视频（稀疏注意力） | [run_magi2_t2av_8gpu_sparse.sh](run_magi2_t2av_8gpu_sparse.sh) | FP8 + 自研 Sage2（80% 稀疏） |
| 首帧图生音视频（I2AV，`--image_path`） | [run_magi2_i2av_8gpu.sh](run_magi2_i2av_8gpu.sh) | BF16 + FA3 |
| 多模态参考生成（`--reference_groups`） | [run_magi2_ref_8gpu.sh](run_magi2_ref_8gpu.sh) | BF16 + FA3 |
| HTTP 服务 | [server/start_server_8gpu.sh](server/start_server_8gpu.sh) | BF16 + FA3 |

例如，运行 `bash scripts/magi2/run_magi2_t2av_8gpu.sh` 即可根据文本生成音视频。若选择 HTTP 服务，启动后可在另一终端运行[文本请求示例](server/post_magi2_t2av.py)或[图片请求示例](server/post_magi2_i2av.py)。

### 设置时长、分辨率和帧率

脚本中显式指定的参数会覆盖配置文件中的 `request_defaults`。两个 T2AV 脚本都指定了 `--seconds 10.0 --aspect_ratio 16:9 --resolution 720p --fps 25`。切换到 540p、12.5 fps 时，请同时修改 `--resolution` 和 `--fps`。

| 示例 | 宽 × 高 | 启动参数 |
| --- | --- | --- |
| 540p，12.5 fps | 896 × 512 | `--aspect_ratio 16:9 --resolution 540p --fps 12.5` |
| 720p，25 fps | 1280 × 720 | `--aspect_ratio 16:9 --resolution 720p --fps 25` |

其他宽高比对应的尺寸见[分辨率预设](../../lightx2v/models/networks/magi2/output_spec.py)。用 `--save_result_path` 指定输出文件。

## 选择配置

将 `--config_json` 设为与硬件和权重匹配的配置文件路径。

| 硬件 | 配置文件 |
| --- | --- |
| H100 80 GB | [BF16 + FA3](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_offload.json) · [FP8 + FA3](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_fp8_offload.json) · [FP8 + 自研 Sage2](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_fp8_sage_attn2_triton.json) · [FP8 + 稀疏 Sage2](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_fp8_sage_attn2_sparse.json) |
| RTX 5090 32 GB | [BF16](../../configs/magi2/5090/magi2_5090_8gpu_sp8_ep8_bf16.json) · [FP8](../../configs/magi2/5090/magi2_5090_8gpu_sp8_ep8_fp8.json) · [NVFP4 注意力](../../configs/magi2/5090/magi2_5090_8gpu_sp8_ep8_nvfp4.json) |
| 每卡 240 GB | [BF16 全常驻](../../configs/magi2/magi2_8gpu_sp8_ep8.json) |
| 昇腾 NPU × 8 | [MindIE](../../configs/magi2/platforms/ascend_npu/magi2_npu_sp8_ep8_mindie.json) · [MindIE BF16](../../configs/magi2/platforms/ascend_npu/magi2_npu_sp8_ep8_mindie_bf16.json) · [MindIE W8A8](../../configs/magi2/platforms/ascend_npu/magi2_npu_sp8_ep8_mindie_w8a8.json) · [RainFusion BF16](../../configs/magi2/platforms/ascend_npu/magi2_npu_sp8_ep8_mindie_rainfusion_bf16.json) · [RainFusion FP8](../../configs/magi2/platforms/ascend_npu/magi2_npu_sp8_ep8_mindie_rainfusion_fp8.json) |
| 摩尔线程 S5000 | [BF16 卸载](../../configs/magi2/platforms/musa_s5000/magi2_8gpu_sp8_ep8_musa_offload.json) · [FP8](../../configs/magi2/platforms/musa_s5000/magi2_8gpu_sp8_ep8_musa_fp8.json) · [FP8 卸载](../../configs/magi2/platforms/musa_s5000/magi2_8gpu_sp8_ep8_musa_fp8_offload.json) |
| 海光 BW1000 | [8 卡 BF16](../../configs/magi2/platforms/hygon_bw1000/magi2_bw1000_8gpu_sp8_ep8_bf16.json) · [8 卡常驻服务](../../configs/magi2/platforms/hygon_bw1000/magi2_bw1000_8gpu_resident.json) · [16 卡常驻服务](../../configs/magi2/platforms/hygon_bw1000/magi2_bw1000_16gpu_resident.json) |
| MetaX C500 64 GiB × 16 | [BF16](../../configs/magi2/platforms/metax_c500/magi2_c500_16gpu_sp16_ep16_offload.json) |
| 寒武纪 MLU590 × 8 | [BF16 卸载](../../configs/magi2/platforms/mlu590/magi2_8gpu.json) |
| 壁仞 BR166M | [540p / 12.5 fps](../../configs/magi2/platforms/biren_br166m/magi2_biren_8gpu_sp8_ep8_540p_12p5hz.json) · [720p / 25 fps](../../configs/magi2/platforms/biren_br166m/magi2_biren_8gpu_sp8_ep8_720p_25hz.json) |

### NVIDIA 权重与注意力后端

- **H100** 的 FP8 配置要求 `base/` 和 `text_encoder/` 都使用 `fp8-triton` 权重。原版 Sage2 需要支持 `return_lse=True` 的 `sageattention`。稠密版自研 Sage2 不可用时会回退到原版。稀疏版默认设置 `sage2_sparsity=0.8`，可能影响生成质量。
- **RTX 5090** 的 FP8 和 NVFP4 配置都使用 `fp8-f16-accum` 权重，注意力后端分别为 Sage2 和 FlashInfer NVFP4。权重格式可参考[量化指南](../../tools/convert/quantize/SKILL.md#other-models-and-backends)。

### 其他平台设置

- **摩尔线程 S5000** 使用 `PLATFORM=musa`。FP8 配置要求 `base/` 和 `text_encoder/` 都已离线量化为 E4M3，每个输出通道对应一个 FP32 缩放因子。权重索引支持 `fp8-sgl` 和 `fp8-triton`。推理时，线性层和 MoE 逐 token 量化激活值，注意力使用 BF16。
- 在 **海光 BW1000** 上，将 `MODEL_PATH` 设为模型根目录后，启动[常驻服务](server/start_hygon_resident.sh)。使用 16 卡时，在两台机器上设置 `NNODES=2` 和相同的 `MASTER_ADDR`，并分别将 `NODE_RANK` 设为 0 和 1。
- 在 **寒武纪 MLU590** 上，安装寒武纪版 PyTorch 和 `torch_mlu_ops`，将 `MAGI2_MODEL_PATH` 设为模型根目录，运行[单机 8 卡脚本](../platforms/mlu/run_magi2_8card.sh)（SP8、EP8）。配置中的 `flash_attn3` 会调用 `torch_mlu_ops` 的 FlashAttention。
- 在 **壁仞 BR166M** 上，安装 `torch_br` 和 `lightx2v-patch-biren`，设置 `PLATFORM=biren_supa`。加载原始 BF16 权重时，仅对路由专家做 W8A16 量化。移除脚本中的 `--seconds`、`--resolution` 和 `--fps`，即可使用预设的 5 秒时长、分辨率和帧率。
