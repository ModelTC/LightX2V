# 模型量化技术

## 📖 概述

LightX2V 支持对 DIT、VAE、T5 和 CLIP 模型进行量化推理，通过降低模型精度来减少显存占用并提升推理速度。

---

## 🔧 量化模式

从仓库根目录执行 `pip install -e lightx2v_kernel/nvidia/triton`。该包独立提供普通 NVIDIA FP8 和 INT8 的激活量化、矩阵乘与融合反量化。无需编译 LightX2V CUDA 扩展，Triton 会在首次执行时即时编译。

普通 W8A8 配置采用「算子名-实现方式」命名。按权重类型选择 `fp8-triton` 或 `int8-triton`。要迁移相应的 RMSNorm 配置，将 `rms_type`、`rms_norm_type` 或 `t5_rms_norm_type` 设为 `rmsnorm-triton`。A100 上的 FP8 请求会在初始化时报错，请使用 `int8-triton` 和匹配的权重。下表列出目标硬件，实际性能需逐卡测量。

| 量化模式 | 权重量化 | 激活量化 | 计算内核 | 适用硬件 |
|--------------|----------|----------|----------|----------|
| `fp8-triton` | FP8 E4M3 逐输出通道 | FP8 逐 token 动态 | Triton，FP32 累加 | H100、RTX 5090、L40S、RTX 4090 |
| `int8-triton` | INT8 逐输出通道 | INT8 逐 token 动态 | Triton，INT32 累加 | H100、RTX 5090、L40S、RTX 4090、A100 |
| `fp8-f16-accum` | FP8 逐输出通道 | FP8 逐 token 动态 | CUTLASS，FP16 累加 | H100（SM90）、RTX 5090（SM120） |
| `fp8-f32-accum` | FP8 逐输出通道 | FP8 逐 token 动态 | CUTLASS，FP32 累加 | H100（SM90） |
| `fp8-q8f` | FP8 通道对称 | FP8 通道动态对称 | [Q8-Kernels](https://github.com/KONAKONA666/q8_kernels) | RTX 40系, L40S等 |
| `int8-q8f` | INT8 通道对称 | INT8 通道动态对称 | [Q8-Kernels](https://github.com/KONAKONA666/q8_kernels) | RTX 40系, L40S等 |
| `int8-torchao` | INT8 通道对称 | INT8 通道动态对称 | [TorchAO](https://github.com/pytorch/ao) | A100/A800, RTX 30/40系等 |
| `int4-g128-marlin` | INT4 分组对称 | FP16 | [Marlin](https://github.com/IST-DASLab/marlin) | H200/H800/A100/A800, RTX 30/40系等 |
| `fp8-b128-deepgemm` | FP8 分块对称 | FP8 分组对称 | [DeepGemm](https://github.com/deepseek-ai/DeepGEMM) | H100/H200/H800, RTX 40系等|

---

## 🔧 量化模型获取

### 方式一：下载预量化模型

从 LightX2V 模型仓库下载预量化的模型：

**DIT 模型**

从 [Wan2.1-Distill-Models](https://huggingface.co/lightx2v/Wan2.1-Distill-Models) 下载预量化的 DIT 模型：

```bash
# 下载 DIT FP8 量化模型
hf download lightx2v/Wan2.1-Distill-Models \
    --local-dir ./models \
    --include "wan2.1_i2v_720p_scaled_fp8_e4m3_lightx2v_4step.safetensors"
```

**Encoder 模型**

从 [Encoders-LightX2V](https://huggingface.co/lightx2v/Encoders-Lightx2v) 下载预量化的 T5 和 CLIP 模型：

```bash
# 下载 T5 FP8 量化模型
hf download lightx2v/Encoders-Lightx2v \
    --local-dir ./models \
    --include "models_t5_umt5-xxl-enc-fp8.pth"

# 下载 CLIP FP8 量化模型
hf download lightx2v/Encoders-Lightx2v \
    --local-dir ./models \
    --include "models_clip_open-clip-xlm-roberta-large-vit-huge-14-fp8.pth"
```

### 方式二：自行量化模型

详细量化工具使用方法请参考：[模型转换文档](https://github.com/ModelTC/lightx2v/tree/main/tools/convert/readme_zh.md)

---

## 🚀 量化模型使用

### DIT 模型量化

#### 支持的量化模式

`dit_quant_scheme` 的常规选项为 `fp8-triton` 和 `int8-triton`。其他选项包括 `fp8-f16-accum`、`fp8-f32-accum`、`fp8-q8f`、`int8-q8f`、`int8-torchao`、`int4-g128-marlin` 与 `fp8-b128-deepgemm`，具体以模型和权重格式为准。

#### 配置示例

```json
{
    "dit_quantized": true,
    "dit_quant_scheme": "fp8-triton",
    "dit_quantized_ckpt": "/path/to/dit_quantized_model"
}
```

> 💡 **提示**：当运行脚本的 `model_path` 中只有一个 DIT 模型时，`dit_quantized_ckpt` 可以不用单独指定。

#### MiniMax-H3 专用 FP8 累加模式

H100 和 RTX 5090 可选择 `fp8-f16-accum`。H100 还可选择 `fp8-f32-accum`。两种专用模式均需要 NVIDIA Triton 包和匹配架构的 `lightx2v-kernel-nvidia-cuda`。参阅 [CUDA 扩展安装说明](https://github.com/ModelTC/LightX2V/tree/main/lightx2v_kernel/nvidia/cuda)。
请使用 `h3-fp8-f16-accum` 配置分别转换 DiT 和 Video VAE 解码器。转换工具将指定投影层的权重 qmax 设为 14，其他层保留普通 FP8，并将策略写入 safetensors 元数据。普通 FP8 权重不能直接用于专用模式。

```bash
python tools/convert/converter.py \
    --source /path/to/MiniMax-H3/transformer \
    --output /path/to/h3_quantized \
    --output_name minimax_h3_dit_fp8_f16_accum \
    --output_ext .safetensors \
    --model_type h3 \
    --device cuda \
    --quantized \
    --bits 8 \
    --linear_type fp8 \
    --quantization_profile h3-fp8-f16-accum \
    --single_file

python tools/convert/converter.py \
    --source /path/to/MiniMax-H3/vae \
    --output /path/to/h3_quantized \
    --output_name minimax_h3_video_vae_fp8_f16_accum \
    --output_ext .safetensors \
    --model_type h3_video_vae_decoder \
    --device cuda \
    --quantized \
    --bits 8 \
    --linear_type fp8 \
    --quantization_profile h3-fp8-f16-accum \
    --single_file
```

```json
{
  "dit_quantized": true,
  "dit_quant_scheme": "fp8-f16-accum",
  "dit_quantized_ckpt": "/path/to/minimax_h3_dit_fp8_f16_accum.safetensors",
  "video_vae_quantized": true,
  "video_vae_quant_scheme": "fp8-f16-accum",
  "video_vae_quantized_ckpt": "/path/to/minimax_h3_video_vae_fp8_f16_accum.safetensors"
}
```

激活按行动态量化，`scale = max(abs(x)) / qmax`。减小 qmax 会扩大 scale，从而降低 FP16
累加器中的原始数值范围，但也会减少 FP8 有效量化级数。实测中 DiT 的 qmax 14 和 12 会在 FFN-out
产生非有限值，qmax 7 可完成全部去噪步骤；Video VAE decoder 在 qmax 14 下保持有限且误差最小。因此
当前 H3 策略固定使用 DiT activation qmax 7 和 Video VAE activation qmax 14，避免运行配置与
checkpoint 的转换策略错配。

专用累加只用于 DiT 的 Q/K/V、注意力输出、FFN 投影和 Video VAE 解码器的合并 QKV、注意力输出、FFN 投影。普通 AdaLN 投影和解码器的 `proj_out` 使用 Triton FP8。设备或已安装的扩展不支持指定模式时，模型初始化会报错。

### MiniMax-H3 Video VAE Encoder Conv3D

MiniMax-H3 Video VAE Encoder 支持默认 PyTorch 路径和三种可选的 Conv3D 模式：

| mode | 实现 | 权重 qmax | 激活 qmax | 累加类型 | checkpoint 约束 |
| --- | --- | ---: | ---: | --- | --- |
| `torch`（默认） | PyTorch Conv3D | - | - | 由后端决定 | 原始 Encoder 权重 |
| `torch_channels_last` | PyTorch Conv3D + `channels_last_3d` | - | - | 由后端决定 | 原始 Encoder 权重 |
| `cutlass_fp8_f32_accum` | CUTLASS FP8 Conv3D | 448 | 448 | FP32 | 标准 FP8 权重与 scale |
| `cutlass_fp8_f16_accum` | CUTLASS FP8 Conv3D | 21 | 21 | FP16 | `h3-vae-encoder-fp8-f16-accum` profile |

这些模式只影响会调用 Video VAE Encoder 的任务，例如 I2AV 和 REF2AV；T2AV 不执行 Encoder。
`torch_channels_last` 使用相同的 PyTorch 算子和 dtype 策略，该配置只改变 tensor layout。

FP32 累加使用标准 E4M3 全量程，不需要额外的命名 profile。FP16 累加的 qmax 是权重量化与运行时
激活量化共同遵守的数值约束，因此 checkpoint 必须携带对应 profile。它是更激进的模式，部署前应完成
输出质量准出。

转换器的输入必须是运行时兼容的 H3 Video VAE FP8 混合 checkpoint：Decoder Linear 的权重和
scale 已分别是 FP8 和 FP32，对应 bias 为 FP16；所有 Encoder tensor 则保持原始 FP32 dtype。转换器会校验
但不会修改 Decoder，只量化 33 个 Encoder Conv3D 中已经验证的 27 个；其余 6 个敏感权重和所有
Encoder bias 保持 FP32。转换器不负责把 BF16 Decoder 转换为 FP8。离线转换和运行时必须使用相同的
Encoder FP8 mode。Decoder tensor 和 metadata 均原样保留，因此 `video_vae_quant_scheme` 必须与源
Decoder 一致（`fp8-triton` 或 `fp8-f16-accum`）。下例以满足上述 dtype 约束的 FP8-F16 Decoder checkpoint 为输入，
追加 Encoder qmax 21 量化，不改变 Decoder 的 qmax 14 策略：

```bash
python tools/convert/converter.py \
    --source /path/to/minimax_h3_video_vae_fp8_f16_accum.safetensors \
    --output /path/to/h3_quantized \
    --output_name minimax_h3_video_vae_fp8_f16_accum_encoder_conv_q21 \
    --output_ext .safetensors \
    --model_type h3_video_vae_encoder \
    --vae_encoder_conv_mode cutlass_fp8_f16_accum \
    --device cuda \
    --quantized \
    --bits 8 \
    --linear_type fp8 \
    --single_file
```

将匹配的 mode 和权重路径加入完整的启动 JSON，通过 `--config_json`，或 Python 的
`create_generator(config_json=...)` 使用：

```json
{
    "video_vae_quantized": true,
    "video_vae_quant_scheme": "fp8-f16-accum",
    "video_vae_quantized_ckpt": "/path/to/minimax_h3_video_vae_fp8_f16_accum_encoder_conv_q21.safetensors",
    "vae_encoder_conv_mode": "cutlass_fp8_f16_accum"
}
```

这些设置在加载 VAE 时确定，供后续请求共用。启动时仍用 `model_variant` 选择权重分支
（`fl2av` 或 `ref2av`），请求通过 `task` 选择该分支支持的任务。请求覆盖继续使用
`size=[height, width]`、`num_frames` 和 `save_result_path`；`fps`、compile、warmup 和
`vae_encoder_conv_mode` 属于启动设置。上面的转换命令是离线权重转换工具，其输出参数描述
checkpoint 文件，与推理结果的保存参数各有职责。

FP8 Conv3D 当前仅支持 SM120。请安装包含该算子的 `lightx2v-kernel-nvidia-cuda` 包。首次执行新形状时自动调优，后续调用在进程内复用配置。

### T5 模型量化

#### 支持的量化模式

T5 量化模式（`t5_quant_scheme`）支持：`int8-triton`、`fp8-triton`、`int8-q8f`、`fp8-q8f`、`int8-torchao`

#### 配置示例

```json
{
    "t5_quantized": true,
    "t5_quant_scheme": "fp8-triton",
    "t5_quantized_ckpt": "/path/to/t5_quantized_model"
}
```

> 💡 **提示**：当运行脚本指定的 `model_path` 中存在 T5 量化模型（如 `models_t5_umt5-xxl-enc-fp8.pth` 或 `models_t5_umt5-xxl-enc-int8.pth`）时，`t5_quantized_ckpt` 可以不用单独指定。

### CLIP 模型量化

#### 支持的量化模式

CLIP 量化模式（`clip_quant_scheme`）支持：`int8-triton`、`fp8-triton`、`int8-q8f`、`fp8-q8f`、`int8-torchao`

#### 配置示例

```json
{
    "clip_quantized": true,
    "clip_quant_scheme": "fp8-triton",
    "clip_quantized_ckpt": "/path/to/clip_quantized_model"
}
```

> 💡 **提示**：当运行脚本指定的 `model_path` 中存在 CLIP 量化模型（如 `models_clip_open-clip-xlm-roberta-large-vit-huge-14-fp8.pth` 或 `models_clip_open-clip-xlm-roberta-large-vit-huge-14-int8.pth`）时，`clip_quantized_ckpt` 可以不用单独指定。

### 性能优化策略

如果显存不够，可以结合参数卸载来进一步减少显存占用，参考[参数卸载文档](../method_tutorials/offload.md)：

> - **Wan2.1 配置**：参考 [offload 配置文件](https://github.com/ModelTC/LightX2V/tree/main/configs/offload)
> - **Wan2.2 配置**：参考 [wan22 配置文件](https://github.com/ModelTC/LightX2V/tree/main/configs/wan22) 中以 `4090` 结尾的配置

---

## 📚 相关资源

### 配置文件示例
- [INT8 量化配置](https://github.com/ModelTC/LightX2V/blob/main/configs/quantization/wan_i2v.json)
- [Q8F 量化配置](https://github.com/ModelTC/LightX2V/blob/main/configs/quantization/wan_i2v_q8f.json)
- [TorchAO 量化配置](https://github.com/ModelTC/LightX2V/blob/main/configs/quantization/wan_i2v_torchao.json)

### 运行脚本
- [量化推理脚本](https://github.com/ModelTC/LightX2V/tree/main/scripts/quantization)

### 工具文档
- [量化工具文档](https://github.com/ModelTC/lightx2v/tree/main/tools/convert/readme_zh.md)
- [LightCompress 量化文档](https://github.com/ModelTC/llmc/blob/main/docs/zh_cn/source/backend/lightx2v.md)

### 模型仓库
- [Wan2.1-LightX2V 量化模型](https://huggingface.co/lightx2v/Wan2.1-Distill-Models)
- [Wan2.2-LightX2V 量化模型](https://huggingface.co/lightx2v/Wan2.2-Distill-Models)
- [Encoders 量化模型](https://huggingface.co/lightx2v/Encoders-Lightx2v)

---

通过本文档，您应该能够：

✅ 理解 LightX2V 支持的量化方案
✅ 根据硬件选择合适的量化策略
✅ 正确配置量化参数
✅ 获取和使用量化模型
✅ 优化推理性能和显存使用

如有其他问题，欢迎在 [GitHub Issues](https://github.com/ModelTC/LightX2V/issues) 中提问。
