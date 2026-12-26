# Quantization formats

[中文](backends_zh.md) · [Quantize](../SKILL.md) · [Model notes](models.md)

Use the backend selected by the component's inference preset. For an external script, add the repository root to `PYTHONPATH`. Use [lightx2v.common.quantization](../../../../lightx2v/common/quantization.py) for the operations below. Keep model-specific selection and casts in the generated script.

| Target | Function | Stored scale |
| --- | --- | --- |
| INT8 linear | `quantize_weight_per_channel(w, torch.int8)` | FP32 `[out, 1]` |
| Standard E4M3 linear | `quantize_weight_per_channel(w, torch.float8_e4m3fn)` | FP32 `[out, 1]` |
| [INT8 ConvRot](#int8-convrot) | `quantize_int8_convrot(w)` | FP32 `[out, 1]` plus group size |
| VAE convolution | `quantize_fp8_per_tensor(w, qmax)` | FP32 scalar per tensor |

For native linear layers, pair `foo.weight` with `foo.weight_scale`. The [DiT loader](../../../../lightx2v/common/checkpoint/quantized.py) preserves FP32 scales for Triton FP8/INT8, dedicated FP8 accumulation and INT8 ConvRot. For ComfyUI, check for `foo.scale_weight` and `scaled_fp8` first. Use `FloatQuantizer` or `IntegerQuantizer` with `"per_tensor"` and cast to the required dtype.

## INT8 ConvRot

Use `comfy-kitchen` with a compatible [operator](../../../../lightx2v/common/ops/mm/mm_weight.py). The helper chooses the largest of 256, 64 and 16 that divides the input width. Store the returned INT32 scalar so inference rotates activations with the same group size.

```python
from lightx2v.common.quantization import quantize_int8_convrot

weight, scale, group_size = quantize_int8_convrot(tensor)
weights[key] = weight.cpu()
weights[key + "_scale"] = scale.cpu()
weights[key.removesuffix(".weight") + ".convrot_groupsize"] = group_size.cpu()
```

## FP8 with FP16 accumulation

Standard E4M3 uses qmax 448. For projections selected by the model, apply [reduced-range FP8](../../../../lightx2v/common/checkpoint/quantized.py) to the original floating-point weights with weight qmax 14. This example uses Wan.

```python
from lightx2v.common.checkpoint.quantized import WAN_QUANTIZATION_PROFILE, fp8_checkpoint_metadata, quantize_fp8_weight

profile = WAN_QUANTIZATION_PROFILE
weight, scale = quantize_fp8_weight(tensor)
metadata = fp8_checkpoint_metadata(profile)
```

Store FP32 row scales. Write the matching `metadata` on every shard. The UMT5 and ProxyDINO profiles also set activation qmax 7. Use `validate_fp8_checkpoint(path, profile=profile)` to check metadata and verify layer selection, weights and activation ranges separately. VAE convolutions have their own policies.

## NVFP4 intermediate weights

On SM120, load the installed NVIDIA kernel through the [CUDA adapter](../../../../lightx2v_platform/ops/nvidia_cuda.py).

```python
from lightx2v_platform.ops.nvidia_cuda import sm120_gemm_op

values = tensor.to(device=device, dtype=torch.bfloat16)
absmax = values.abs().amax()
global_scale = (6 * 448 / torch.where(absmax == 0, 1.0, absmax)).float()
packed, scales = sm120_gemm_op("scaled_nvfp4_quant")(values, global_scale)
```

Save `packed`, `scales` and `global_scale` as `foo.weight`, `foo.weight_scale` and `foo.weight_global_scale`. Label this file **intermediate**. The [loader](../../../../lightx2v/common/ops/mm/mm_weight.py) also requires static FP32 scalars `foo.input_global_scale` and `foo.alpha` in the checkpoint. Packing cannot supply them.

## MX formats

Use [`sm120_gemm_op(name)`](../../../../lightx2v_platform/ops/nvidia_cuda.py) with `scaled_mxfp4_quant`, `scaled_mxfp6_quant` or `scaled_mxfp8_quant` on BF16 CUDA matrices. Verify the packed weight and scale layout against the selected operator.
