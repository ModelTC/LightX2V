# 按 Block 分片

[English](SKILL.md) · [分片脚本](shard_weights.py)

## 磁盘懒加载

目标加载器按 `block_N.safetensors` 读取时使用此布局。脚本识别顶层的 `blocks.N.*` 和 `transformer_blocks.N.*`。其他前缀先查看[扩展到其他模型](#扩展到其他模型)。

```bash
python tools/convert/shard/shard_weights.py \
  --source out/wan-int8.safetensors --output out/blocks
```

若需[合并 LoRA](../merge_lora/SKILL_ZH.md)或[量化](../quantize/SKILL_ZH.md)，先完成这些操作，再从仓库根目录运行。输入单个 DiT safetensors 文件或其分片目录。输出目录中应无已有的权重或索引。

| 输出 | 内容 |
| --- | --- |
| `block_0.safetensors`、`block_1.safetensors` 等 | 按 Block 编号归组的权重和缩放值。 |
| `non_block.safetensors` | 其他所有键，包括嵌入层和输出头。即使文件中没有张量也要保留。 |

加载器按文件名读取，脚本不生成 JSON 索引。选择兼容的[懒加载配置](../../../configs/offload/disk/wan_i2v_phase_lazy_load_480p.json)，启用 `lazy_load=true`。浮点权重将 `dit_original_ckpt` 指向输出目录，量化权重使用 `dit_quantized_ckpt` 。链接中的 Wan 预设使用 FP8，本例的 INT8 权重需选择兼容的 INT8 后端。

## 验证分片

每个输入键应恰好出现一次。对照源文件检查首尾 Block 的权重和缩放值。仅保留所有输入分片共有的元数据，需核对 `quantization_profile` 和 `weight_qmax` 等必需字段。

## 扩展到其他模型

先确认模型支持磁盘懒加载。遇到 `double_blocks` 和 `single_blocks`，跟踪[读取代码](../../../lightx2v/common/ops/utils.py)如何区分分组和编号，再基于 `block_filename` 生成独立脚本。通用脚本会把未匹配的键放进 `non_block.safetensors`，完全没有匹配的 Block 时会退出。

**Wan Animate**　第 2 组适配器在第 10 个 Block 执行（`5 × 2`），但 [WanAnimateFuserBlock](../../../lightx2v/models/networks/wan/weights/animate/transformer_weights.py) 从 `face_adapter.fuser_block_2.safetensors` 读取 `face_adapter.fuser_blocks.2.*`。同组张量保留原键名。当前实现把 `safe_open` 句柄传给了需要路径的读取函数。实际验证适配器缓冲区加载成功前，交付时应说明这一限制。
