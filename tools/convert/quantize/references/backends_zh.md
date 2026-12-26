# 量化后端格式

[English](backends.md) · [量化](../SKILL_ZH.md) · [模型要点](models_zh.md)

以组件推理配置选用的后端为准。仓库外的脚本通过 `PYTHONPATH` 引入仓库根目录。复用 [lightx2v.common.quantization](../../../../lightx2v/common/quantization.py) 中的函数，模型特有的选层和类型转换留在生成的脚本里。

| 目标 | 函数 | 保存的缩放值 |
| --- | --- | --- |
| INT8 线性层 | `quantize_weight_per_channel(w, torch.int8)` | FP32 `[out, 1]` |
| 标准 E4M3 线性层 | `quantize_weight_per_channel(w, torch.float8_e4m3fn)` | FP32 `[out, 1]` |
| [INT8 ConvRot](#int8-convrot) | `quantize_int8_convrot(w)` | FP32 `[out, 1]`，另存分组大小 |
| VAE 卷积 | `quantize_fp8_per_tensor(w, qmax)` | 每个张量一个 FP32 标量 |

原生线性层的 `foo.weight` 对应 `foo.weight_scale`。[DiT 加载器](../../../../lightx2v/common/checkpoint/quantized.py)为 Triton FP8/INT8、FP8 专用累加和 INT8 ConvRot 保留 FP32 缩放值。ComfyUI 先核对 `foo.scale_weight` 和 `scaled_fp8`，再使用 `FloatQuantizer` 或 `IntegerQuantizer` 的 `"per_tensor"` 粒度，按要求转换类型。

## INT8 ConvRot

使用 `comfy-kitchen` 和兼容的[推理算子](../../../../lightx2v/common/ops/mm/mm_weight.py)。函数从 256、64、16 中选择能整除输入维度的最大分组大小。保存返回的 INT32 标量，推理端据此对激活做相同的分组旋转。

```python
from lightx2v.common.quantization import quantize_int8_convrot

weight, scale, group_size = quantize_int8_convrot(tensor)
weights[key] = weight.cpu()
weights[key + "_scale"] = scale.cpu()
weights[key.removesuffix(".weight") + ".convrot_groupsize"] = group_size.cpu()
```

## FP8 权重与 FP16 累加

标准 E4M3 的 qmax 为 448。仅对模型指定的投影，从原始浮点权重调用[缩小范围的 FP8 量化函数](../../../../lightx2v/common/checkpoint/quantized.py)，将权重 qmax 设为 14。下面以 Wan 为例。

```python
from lightx2v.common.checkpoint.quantized import WAN_QUANTIZATION_PROFILE, fp8_checkpoint_metadata, quantize_fp8_weight

profile = WAN_QUANTIZATION_PROFILE
weight, scale = quantize_fp8_weight(tensor)
metadata = fp8_checkpoint_metadata(profile)
```

按行保存 FP32 缩放值。每个分片都写入对应模型的 `metadata`。UMT5 和 ProxyDINO 的策略还会写入激活 qmax 7。用 `validate_fp8_checkpoint(path, profile=profile)` 校验元数据，另行核对选层、权重和激活范围。VAE 卷积使用独立策略。

## NVFP4 中间权重

在 SM120 设备上通过 [CUDA 入口](../../../../lightx2v_platform/ops/nvidia_cuda.py)调用已安装的 NVIDIA 内核。

```python
from lightx2v_platform.ops.nvidia_cuda import sm120_gemm_op

values = tensor.to(device=device, dtype=torch.bfloat16)
absmax = values.abs().amax()
global_scale = (6 * 448 / torch.where(absmax == 0, 1.0, absmax)).float()
packed, scales = sm120_gemm_op("scaled_nvfp4_quant")(values, global_scale)
```

将 `packed`、`scales` 和 `global_scale` 分别保存为 `foo.weight`、`foo.weight_scale` 和 `foo.weight_global_scale`。明确标记为**中间权重**。[加载器](../../../../lightx2v/common/ops/mm/mm_weight.py)还要求权重内置静态 FP32 标量 `foo.input_global_scale` 和 `foo.alpha`，仅打包无法得到这两个值。

## MX 格式

对 BF16 CUDA 矩阵通过 [`sm120_gemm_op(name)`](../../../../lightx2v_platform/ops/nvidia_cuda.py) 调用 `scaled_mxfp4_quant`、`scaled_mxfp6_quant` 或 `scaled_mxfp8_quant`。对照目标算子检查打包后的权重和缩放布局。
