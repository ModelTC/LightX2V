# 导出 Dummy 元数据

[English](SKILL.md) · [导出脚本](export_dummy_meta.py) · [Dummy 加载器](../../../lightx2v/models/networks/base_model.py)

## 单个权重文件

启用 `dummy_model` 前先导出元数据。脚本只读 safetensors 文件头。推理时生成合成权重，结果不能用于评估模型效果。

```bash
python tools/convert/export_dummy_meta/export_dummy_meta.py \
  --source out/wan.safetensors --output out/dummy/wan.safetensors
```

安装 NumPy 和 safetensors，从仓库根目录运行。将下面两个字段写入推理配置。模型配置和分词器仍放在 `model_path`。

```json
{
  "dummy_model": true,
  "dit_original_ckpt": "out/dummy/wan.safetensors"
}
```

## 推理设置

- **量化 DiT**　从量化权重导出，保留 `dit_quantized=true` 和对应的 `dit_quant_scheme`。Dummy 模式优先使用 `dit_original_ckpt`，未设置时再使用 `dit_quantized_ckpt`。将生效的路径指向导出文件，关闭 `lazy_load` 和 `dit_disk_streaming`。
- **分片目录**　使用 `--source models/wan/shards --output out/dummy-shards`。脚本保留顶层文件名，跳过空分片，拒绝覆盖已有文件。将 `dit_original_ckpt` 指向导出目录。
- **独立适配器**　用相同命令单独导出，将 `adapter_model_path` 指向导出的适配器文件。换用其他模型时，先确认对应 runner 支持 `dummy_model`，并检查各组件的加载路径。
- **Wan T5 的 CPU 卸载**　设置 `t5_quantized=false` 和 `t5_lazy_load=false`。若启用 Tiny VAE，仍需提供对应权重。

## 加载失败时

逐个检查所选目录中的文件。导出文件应没有张量条目，元数据中包含 `_is_dummy_meta="true"` 和非空的 `_tensor_meta`。完整权重单独存放。如果输入为空或混入了已导出的 Dummy 文件，重新选择原始权重和新的输出位置。
