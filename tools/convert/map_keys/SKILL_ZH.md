# 映射权重键名

[English](SKILL.md) · [Wan 脚本](map_wan_dit_keys.py)

## Wan2.1 DiT

Diffusers 使用 `blocks.0.attn1.to_q.weight`，LightX2V 使用 `blocks.0.self_attn.q.weight`。目标加载器已经能读取当前键名时，跳过转换。

```bash
python tools/convert/map_keys/map_wan_dit_keys.py \
  --source models/wan/transformer --output out/wan.safetensors
```

从仓库根目录运行。输入单个 safetensors 文件或只含该 DiT 分片的目录。脚本在 CPU 上改名，输出一个新文件，保留张量的数值、形状和数据类型。配置和其他组件需单独保留。

**反向转换**　输入原生权重，加上 `--reverse`，指定新输出。正向再反向转换后，所有键名和张量应与原始权重一致。

## 扩展到其他模型

> 请将我的 SwiftVR 权重转换为可运行的 LightX2V 模型目录，对照两边的推理实现核实映射，并验证加载。

为目标组件生成并测试独立脚本。Wan 示例只保留 Wan2.1 规则。

1. 从两边的加载器跟到前向计算。以 Wan 为例，对照 Diffusers 的 `WanTransformer3DModel` 与[输入层权重](../../../lightx2v/models/networks/wan/weights/pre_weights.py)、[各块权重](../../../lightx2v/models/networks/wan/weights/transformer_weights.py)和[推理代码](../../../lightx2v/models/networks/wan/infer/transformer_infer.py)。两边都在交叉注意力前归一化，所以 Diffusers 的 `norm2` 对应 `norm3`。
2. 如有分片索引，按 JSON 解析。用 `safe_open` 查看权重文件头。按层的用途建立源键到目标键的映射。遇到融合 QKV 或门控 MLP，从代码确认拆分维度和顺序，区分磁盘布局与加载时的转置。
3. 检查缺失、冲突和未解释的多余键，核对首尾 Block 和输出头。对变换过的投影层使用相同输入比较结果，条件允许时用目标加载器验证。交付脚本、命令和验证范围。

**完整模型目录**　[SwiftVR](../../../scripts/swiftvr/README_zh.md) 还需要 Transformer 配置、`reae.safetensors` 和 `prompt_embedding.safetensors`。[EdenLive](../../../scripts/edenlive/README_zh.md) 要保留训练好的代理通道，分别检查 UMT5 和 CLIP。[SekoTalk](../../../lightx2v/models/networks/wan/audio_model.py) 需区分音频适配器、R2V DiT 和它的 LoRA。

## PyTorch 权重

针对 `.pt` 或 `.pth`，生成独立脚本，用 `torch.load(path, map_location="cpu", weights_only=True)` 加载。按源加载器选择张量字典，例如 Hunyuan 的 `module` 或 Self Forcing 的 `generator_ema`。用 `safetensors.torch.save_file` 写出并核对张量，再按需[合并 LoRA](../merge_lora/SKILL_ZH.md)或[量化](../quantize/SKILL_ZH.md)。
