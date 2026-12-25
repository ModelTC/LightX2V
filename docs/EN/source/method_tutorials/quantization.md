# Model Quantization Techniques

## 📖 Overview

LightX2V supports quantized inference for DIT, VAE, T5, and CLIP models, reducing memory usage and improving inference speed by lowering model precision.

---

## 🔧 Quantization Modes

Run `pip install -e lightx2v_kernel/nvidia/triton` from the repository root. This package provides activation quantization, matrix multiplication, and fused dequantization for standard FP8 and INT8 on NVIDIA GPUs. Triton compiles on first use. No manual LightX2V CUDA extension build is required.

For standard W8A8, use the `kernel-implementation` naming convention. Select `fp8-triton` or `int8-triton` to match the weights. To migrate RMSNorm, set the relevant `rms_type`, `rms_norm_type`, or `t5_rms_norm_type` to `rmsnorm-triton`. A100 rejects FP8 during initialization. Select `int8-triton` with matching weights on A100. The table lists hardware targets. Measure performance on each device.

| Quantization Mode | Weight Quantization | Activation Quantization | Compute Kernel | Supported Hardware |
|--------------|----------|----------|----------|----------|
| `fp8-triton` | FP8 E4M3 per output channel | Dynamic per-token FP8 | Triton with FP32 accumulation | H100, RTX 5090, L40S, RTX 4090 |
| `int8-triton` | INT8 per output channel | Dynamic per-token INT8 | Triton with INT32 accumulation | H100, RTX 5090, L40S, RTX 4090, A100 |
| `fp8-f16-accum` | FP8 per output channel | Dynamic per-token FP8 | CUTLASS with FP16 accumulation | H100 (SM90), RTX 5090 (SM120) |
| `fp8-f32-accum` | FP8 per output channel | Dynamic per-token FP8 | CUTLASS with FP32 accumulation | H100 (SM90) |
| `fp8-q8f` | FP8 channel symmetric | FP8 channel dynamic symmetric | [Q8-Kernels](https://github.com/KONAKONA666/q8_kernels) | RTX 40 series, L40S, etc. |
| `int8-q8f` | INT8 channel symmetric | INT8 channel dynamic symmetric | [Q8-Kernels](https://github.com/KONAKONA666/q8_kernels) | RTX 40 series, L40S, etc. |
| `int8-torchao` | INT8 channel symmetric | INT8 channel dynamic symmetric | [TorchAO](https://github.com/pytorch/ao) | A100/A800, RTX 30/40 series, etc. |
| `int4-g128-marlin` | INT4 group symmetric | FP16 | [Marlin](https://github.com/IST-DASLab/marlin) | H200/H800/A100/A800, RTX 30/40 series, etc. |
| `fp8-b128-deepgemm` | FP8 block symmetric | FP8 group symmetric | [DeepGemm](https://github.com/deepseek-ai/DeepGEMM) | H100/H200/H800, RTX 40 series, etc.|

---

## 🔧 Obtaining Quantized Models

### Method 1: Download Pre-Quantized Models

Download pre-quantized models from LightX2V model repositories:

**DIT Models**

Download pre-quantized DIT models from [Wan2.1-Distill-Models](https://huggingface.co/lightx2v/Wan2.1-Distill-Models):

```bash
# Download DIT FP8 quantized model
hf download lightx2v/Wan2.1-Distill-Models \
    --local-dir ./models \
    --include "wan2.1_i2v_720p_scaled_fp8_e4m3_lightx2v_4step.safetensors"
```

**Encoder Models**

Download pre-quantized T5 and CLIP models from [Encoders-LightX2V](https://huggingface.co/lightx2v/Encoders-Lightx2v):

```bash
# Download T5 FP8 quantized model
hf download lightx2v/Encoders-Lightx2v \
    --local-dir ./models \
    --include "models_t5_umt5-xxl-enc-fp8.pth"

# Download CLIP FP8 quantized model
hf download lightx2v/Encoders-Lightx2v \
    --local-dir ./models \
    --include "models_clip_open-clip-xlm-roberta-large-vit-huge-14-fp8.pth"
```

### Method 2: Self-Quantize Models

For detailed quantization tool usage, refer to: [Model Conversion Documentation](https://github.com/ModelTC/lightx2v/tree/main/tools/convert/readme_zh.md)

---

## 🚀 Using Quantized Models

### DIT Model Quantization

#### Supported Quantization Modes

Use `fp8-triton` or `int8-triton` for standard `dit_quant_scheme` configurations. Depending on the model and checkpoint, other options include `fp8-f16-accum`, `fp8-f32-accum`, `fp8-q8f`, `int8-q8f`, `int8-torchao`, `int4-g128-marlin`, and `fp8-b128-deepgemm`.

#### Configuration Example

```json
{
    "dit_quantized": true,
    "dit_quant_scheme": "fp8-triton",
    "dit_quantized_ckpt": "/path/to/dit_quantized_model"
}
```

> 💡 **Tip**: When there's only one DIT model in the script's `model_path`, `dit_quantized_ckpt` doesn't need to be specified separately.

#### MiniMax-H3 dedicated FP8 accumulation modes

H100 and RTX 5090 can use `fp8-f16-accum`. H100 also supports `fp8-f32-accum`. Both modes require the NVIDIA Triton package and an architecture-matched `lightx2v-kernel-nvidia-cuda` build. See the [CUDA extension instructions](https://github.com/ModelTC/LightX2V/tree/main/lightx2v_kernel/nvidia/cuda).
Convert the DiT and Video VAE decoder separately with the `h3-fp8-f16-accum` profile. It uses weight qmax 14 for selected projections, retains standard FP8 for the remaining layers, and records the policy in safetensors metadata. Standard FP8 checkpoints are incompatible with these dedicated modes.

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

Activations use dynamic row-wise quantization with `scale = max(abs(x)) / qmax`. Reducing qmax
increases the scale and lowers the raw values accumulated in FP16, at the cost of fewer effective FP8
levels. In the validated MiniMax-H3 workload, DiT produced non-finite FFN-out values with qmax 14 and
12, while qmax 7 completed every denoising step. Video VAE decoder remained finite and had the lowest
error with qmax 14. The current H3 policy therefore fixes activation qmax to 7 for DiT and 14 for
Video VAE, avoiding mismatches between runtime configuration and checkpoint conversion.

Dedicated accumulation applies to DiT Q/K/V, attention output, and FFN projections and to the Video VAE decoder’s packed QKV, attention output, and FFN projections. Standard AdaLN projections and the decoder’s `proj_out` use Triton FP8. Initialization fails if the requested mode is unavailable on the device or in the installed extension.

### MiniMax-H3 Video VAE Encoder Conv3D

The MiniMax-H3 Video VAE Encoder supports the default PyTorch path and three optional Conv3D modes:

| Mode | Implementation | Weight qmax | Activation qmax | Accumulator | Checkpoint constraint |
| --- | --- | ---: | ---: | --- | --- |
| `torch` (default) | PyTorch Conv3D | - | - | Backend-managed | Original Encoder weights |
| `torch_channels_last` | PyTorch Conv3D with `channels_last_3d` | - | - | Backend-managed | Original Encoder weights |
| `cutlass_fp8_f32_accum` | CUTLASS FP8 Conv3D | 448 | 448 | FP32 | Standard FP8 weight and scale |
| `cutlass_fp8_f16_accum` | CUTLASS FP8 Conv3D | 21 | 21 | FP16 | `h3-vae-encoder-fp8-f16-accum` profile |

These modes affect only tasks that invoke the Video VAE Encoder, such as I2AV and REF2AV. T2AV does not execute the
Encoder. The `torch_channels_last` mode uses the same PyTorch operators and dtype policy; this setting changes only
the tensor layout.

FP32 accumulation uses the standard full E4M3 range and does not require a named profile. FP16 accumulation requires
the checkpoint profile because weight and activation quantization must share its validated qmax constraint. It is the
more aggressive mode and should be qualified for output quality before deployment.

The converter starts from a runtime-compatible combined H3 Video VAE FP8 checkpoint. Its Decoder Linear weights
and scales must already be FP8 and FP32, with FP16 biases. In this source checkpoint, all Encoder tensors retain the
original FP32 dtype. The converter validates but does not modify the Decoder. It quantizes 27 of the 33 Encoder Conv3D
weights; the remaining six sensitive weights and all Encoder biases stay FP32. It does not convert a BF16 Decoder.
Use the same Encoder FP8 mode for conversion and runtime execution. Decoder tensors and metadata are preserved,
so `video_vae_quant_scheme` must match the source Decoder (`fp8-triton` or `fp8-f16-accum`). The example below starts
from an FP8-F16 Decoder checkpoint meeting the dtype requirements above and adds Encoder qmax-21 quantization;
it does not change the Decoder's qmax-14 policy:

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

Add the matching mode and checkpoint to the complete startup JSON selected by `--config_json`,
or by Python `create_generator(config_json=...)`:

```json
{
    "video_vae_quantized": true,
    "video_vae_quant_scheme": "fp8-f16-accum",
    "video_vae_quantized_ckpt": "/path/to/minimax_h3_video_vae_fp8_f16_accum_encoder_conv_q21.safetensors",
    "vae_encoder_conv_mode": "cutlass_fp8_f16_accum"
}
```

These settings are loaded once with the VAE and apply to subsequent requests. Keep `model_variant` as the
startup weight selection (`fl2av` or `ref2av`); choose `task` within that variant in each request. Request
overrides continue to use `size=[height, width]`, `num_frames`, and `save_result_path`; `fps`, compile,
warmup, and `vae_encoder_conv_mode` remain startup settings. The conversion command above is an offline
weight-conversion tool, so its output arguments describe a checkpoint rather than an inference result.

FP8 Conv3D requires SM120 and a `lightx2v-kernel-nvidia-cuda` build containing the operator. It tunes a new Conv3D shape on first use and reuses the result within the process.

### T5 Model Quantization

#### Supported Quantization Modes

T5 quantization modes (`t5_quant_scheme`) support: `int8-triton`, `fp8-triton`, `int8-q8f`, `fp8-q8f`, `int8-torchao`

#### Configuration Example

```json
{
    "t5_quantized": true,
    "t5_quant_scheme": "fp8-triton",
    "t5_quantized_ckpt": "/path/to/t5_quantized_model"
}
```

> 💡 **Tip**: When a T5 quantized model exists in the script's specified `model_path` (such as `models_t5_umt5-xxl-enc-fp8.pth` or `models_t5_umt5-xxl-enc-int8.pth`), `t5_quantized_ckpt` doesn't need to be specified separately.

### CLIP Model Quantization

#### Supported Quantization Modes

CLIP quantization modes (`clip_quant_scheme`) support: `int8-triton`, `fp8-triton`, `int8-q8f`, `fp8-q8f`, `int8-torchao`

#### Configuration Example

```json
{
    "clip_quantized": true,
    "clip_quant_scheme": "fp8-triton",
    "clip_quantized_ckpt": "/path/to/clip_quantized_model"
}
```

> 💡 **Tip**: When a CLIP quantized model exists in the script's specified `model_path` (such as `models_clip_open-clip-xlm-roberta-large-vit-huge-14-fp8.pth` or `models_clip_open-clip-xlm-roberta-large-vit-huge-14-int8.pth`), `clip_quantized_ckpt` doesn't need to be specified separately.

### Performance Optimization Strategy

If memory is insufficient, you can combine parameter offloading to further reduce memory usage. Refer to [Parameter Offload Documentation](../method_tutorials/offload.md):

> - **Wan2.1 Configuration**: Refer to [offload config files](https://github.com/ModelTC/LightX2V/tree/main/configs/offload)
> - **Wan2.2 Configuration**: Refer to [wan22 config files](https://github.com/ModelTC/LightX2V/tree/main/configs/wan22) with `4090` suffix

---

## 📚 Related Resources

### Configuration File Examples
- [INT8 Quantization Config](https://github.com/ModelTC/LightX2V/blob/main/configs/quantization/wan_i2v.json)
- [Q8F Quantization Config](https://github.com/ModelTC/LightX2V/blob/main/configs/quantization/wan_i2v_q8f.json)
- [TorchAO Quantization Config](https://github.com/ModelTC/LightX2V/blob/main/configs/quantization/wan_i2v_torchao.json)

### Run Scripts
- [Quantization Inference Scripts](https://github.com/ModelTC/LightX2V/tree/main/scripts/quantization)

### Tool Documentation
- [Quantization Tool Documentation](https://github.com/ModelTC/lightx2v/tree/main/tools/convert/readme_zh.md)
- [LightCompress Quantization Documentation](https://github.com/ModelTC/llmc/blob/main/docs/zh_cn/source/backend/lightx2v.md)

### Model Repositories
- [Wan2.1-LightX2V Quantized Models](https://huggingface.co/lightx2v/Wan2.1-Distill-Models)
- [Wan2.2-LightX2V Quantized Models](https://huggingface.co/lightx2v/Wan2.2-Distill-Models)
- [Encoders Quantized Models](https://huggingface.co/lightx2v/Encoders-Lightx2v)

---

Through this document, you should be able to:

✅ Understand quantization schemes supported by LightX2V
✅ Select appropriate quantization strategies based on hardware
✅ Correctly configure quantization parameters
✅ Obtain and use quantized models
✅ Optimize inference performance and memory usage

If you have other questions, feel free to ask in [GitHub Issues](https://github.com/ModelTC/LightX2V/issues).
