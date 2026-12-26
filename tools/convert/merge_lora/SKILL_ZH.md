# 合并 LoRA

[English](SKILL.md) · [合并脚本](merge_lora.py)

## 单个适配器

使用浮点底模，确认适配器的键名能匹配目标层。原生 MiniMax-H3 请直接看 [MiniMax-H3 LoRA](#minimax-h3-lora)，以保留文件中的 alpha。

```bash
python tools/convert/merge_lora/merge_lora.py --source out/wan.safetensors \
  --lora_path models/style.safetensors --output out/merged.safetensors
```

从仓库根目录运行。每项输入可以是单个 safetensors 文件或仅含其分片的目录。底模默认加载到 CPU，显存足够时可用 `--device cuda:0`。

**核对结果**　逐个检查 `Applied` 数量是否符合预期，查看未使用键的警告。部分匹配也可能生成文件。推理配置中移除已经合并的适配器。如需[量化](../quantize/SKILL_ZH.md)，将 `out/merged.safetensors` 作为输入。

## 多个适配器

将适配器参数换成 `--lora_path models/a.safetensors models/b.safetensors --lora_strength 0.8 0.5`。路径和强度按顺序对应，只传一个强度时所有适配器共用该值，默认值为 `1.0`。

## 扩展到其他模型

对照 [LoRA 加载器](../../../lightx2v/common/checkpoint/lora.py)检查一对实际键名。例如 `foo.lora_A.weight` 和 `foo.lora_B.weight` 对应 `foo.weight`。布局不同时先[映射键名](../map_keys/SKILL_ZH.md)，或按模型推理端的合并方式生成独立脚本。比较一个合并后的投影层和一个应保持不变的张量。遇到 `.pt` 或 `.pth` 先[转换张量字典](../map_keys/SKILL_ZH.md#pytorch-权重)。

### MiniMax-H3 LoRA

通用命令会忽略 H3 文件元数据中的 alpha。针对原生 `.lora_A.default.weight` 和 `.lora_B.default.weight`，生成独立脚本，复用 [H3 合并函数](../../../lightx2v/models/networks/minimax_h3/lora.py)。

1. 用合并脚本的 `load_weights(Path(base_path))` 读取浮点底模，保留元数据。仓库外的脚本需将仓库根目录加入 `PYTHONPATH`。合并设备和 `GET_LORA_DTYPE()` 与推理保持一致。导入 H3 模块会初始化 LightX2V 配置的设备。
2. 按 `lora_configs` 顺序用 `safe_open` 打开各适配器，调用 `read_lora_pairs(source, adapter.get("alpha"))`。alpha 优先取逐层张量，其次取文件元数据，最后取配置。
3. 对每个 `prefix: (down, up, alpha)`，用 `merge_lora_weight` 更新 `weights[prefix + ".weight"]`。传参时**先传 up 张量，再传 down 张量**，然后传 alpha 和强度。用关键字传入 `lora_dtype` 和 `device`。与推理合并结果对比，连同元数据一起保存。
