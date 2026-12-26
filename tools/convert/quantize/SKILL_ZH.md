# 权重量化

[English](SKILL.md) · [Wan DiT](quantize_wan_dit.py) · [H3 DiT](quantize_minimax_h3_dit.py) · [H3 视频 VAE](quantize_minimax_h3_vae.py) · [H3 文本编码器](quantize_minimax_h3_text.py) · [后端格式](references/backends_zh.md) · [模型要点](references/models_zh.md)

从仓库根目录运行。DiT 和视频 VAE 输入未量化的 safetensors 单文件或只含该组件分片的目录，文本编码器输入带索引的目录。输出指定在源目录外的新文件。脚本默认在 CPU 上逐个处理矩阵，写出前将全部输出保存在主机内存中。使用 GPU 时加上 `--device cuda:0`。

标准 FP8 转换使用 `qtorch`。使用 NVIDIA Triton 推理时，在仓库根目录执行 `pip install -e lightx2v_kernel/nvidia/triton`。每个量化矩阵都有一个形状为 `[out, 1]` 的 FP32 `.weight_scale`。DiT 推理时启用 `dit_quantized=true`，选择匹配的 `dit_quant_scheme`，将 `dit_quantized_ckpt` 指向输出文件。

## Wan2.1 DiT

使用未经量化的原生权重，例如 `blocks.0.self_attn.q.weight`。按需先[映射 Diffusers 键名](../map_keys/SKILL_ZH.md)或[合并 LoRA](../merge_lora/SKILL_ZH.md)。

```bash
python tools/convert/quantize/quantize_wan_dit.py --source out/wan.safetensors \
  --linear_type int8 --output out/wan-int8.safetensors
```

脚本量化所有二维 `blocks.*.weight`。本例可选用 `int8-triton` 等兼容后端。仅在使用兼容的懒加载器时再[按 Block 分片](../shard/SKILL_ZH.md)。

## MiniMax-H3 DiT

根据模型版本选择原生 `transformer` 或 `transformer_ref` 目录。对于 50 个 Block 的模型，核对脚本输出的统计结果，应有 300 个注意力和 FFN 投影、50 个 AdaLN 投影。

```bash
python tools/convert/quantize/quantize_minimax_h3_dit.py --source models/MiniMax-H3/transformer \
  --linear_type fp8-f16-accum --output out/minimax_h3_dit_fp8_f16_accum.safetensors

python tools/convert/quantize/quantize_minimax_h3_dit.py --source models/MiniMax-H3/transformer \
  --linear_type int8-convrot --output out/minimax_h3_int8_convrot.safetensors
```

| `--linear_type` | `dit_quant_scheme` | 权重量化方式 |
| --- | --- | --- |
| `fp8` | `fp8-triton` | 标准 E4M3，qmax 448 |
| `fp8-f16-accum` | `fp8-f16-accum` 或 `fp8-f32-accum` | [H3 专用策略](references/models_zh.md#minimax-h3)，注意力和 FFN 的 qmax 为 14，AdaLN 为 448 |
| `int8` | `int8-triton` | 逐通道 INT8，qmax 127 |
| `int8-convrot` | `int8-convrot` | 使用 `comfy-kitchen` 做 [ConvRot](references/backends_zh.md#int8-convrot)，每个矩阵保存 `.convrot_groupsize` |

启用 `use_adaln_cache=true` 时，需单独[生成 AdaLN 缓存](../../../scripts/minimax_h3/README_zh.md#adaln-缓存)。底模、模型版本、时间步序列以及影响 AdaLN 或最终归一化层的 LoRA 设置（含 `LORA_DTYPE`）要与推理一致。

## MiniMax-H3 视频 VAE 解码器

```bash
python tools/convert/quantize/quantize_minimax_h3_vae.py --source models/MiniMax-H3/vae \
  --linear_type fp8-f16-accum --output out/minimax_h3_video_vae_fp8_f16_accum.safetensors
```

输入原始视频 VAE，输出文件中编码器保持原样。启用 `video_vae_quantized=true`，将 `video_vae_quantized_ckpt` 指向输出文件。本例的 `video_vae_quant_scheme` 设为 `fp8-f16-accum`，使用默认的 `--linear_type fp8` 时设为 `fp8-triton`。启用 CUTLASS FP8 编码器卷积的预设需要[另外转换](references/models_zh.md#minimax-h3)。

## MiniMax-H3 文本编码器

```bash
python tools/convert/quantize/quantize_minimax_h3_text.py --source models/MiniMax-H3/text_encoder \
  --output out/minimax_h3_text_encoder_fp8.safetensors
```

脚本读取 `model.safetensors.index.json`，导出 Qwen3-VL 语言模型第 0–49 层。量化 350 个投影，词嵌入和归一化权重保留 BF16。设置 `text_encoder_quantized=true`、`text_encoder_quant_scheme=fp8-triton`，将 `text_encoder_quantized_ckpt` 指向输出文件。

## 扩展到其他模型和后端

> 请根据 EdenLive RTX 5090 配置和我的原生权重，生成并测试独立脚本，分别按对应后端量化 DiT、UMT5 和 ProxyDINO。

1. 查看推理配置、组件加载器和算子。对照源权重文件头，按对应的[模型要点](references/models_zh.md)确认目标层和例外。Wan 的二维矩阵筛选规则在衍生模型上可能多选层。
2. 参考 Wan 示例读写权重，复用[通用量化函数](../../../lightx2v/common/quantization.py)生成独立脚本。INT8 ConvRot 使用 `weight, scale, group_size = quantize_int8_convrot(tensor)`。按[后端格式](references/backends_zh.md)保存缩放值、分组大小和元数据。NVFP4 打包**只生成中间权重**。
3. 核对选层覆盖、缩放值是否有限、其他张量是否保持原值。仅当目标加载器需要时重建索引。尽量用对应校验器和目标加载器验证。交付运行命令、产物、推理配置和验证范围，区分小样本测试与实际模型测试。
