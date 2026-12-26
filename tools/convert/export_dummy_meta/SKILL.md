---
name: export-dummy-meta
description: Export tensor names, shapes and dtypes for LightX2V dummy_model. Prepare DiT or adapter metadata and diagnose rejected full weights or mixed directories.
---

# Export dummy metadata

[中文](SKILL_ZH.md) · [Export script](export_dummy_meta.py) · [Dummy loader](../../../lightx2v/models/networks/base_model.py)

## One checkpoint

Export before enabling `dummy_model`. This reads only safetensors headers. Inference creates synthetic weights, so the output cannot measure model quality.

```bash
python tools/convert/export_dummy_meta/export_dummy_meta.py \
  --source out/wan.safetensors --output out/dummy/wan.safetensors
```

Run from the repository root with NumPy and safetensors. Apply these fields to your inference config. Keep configs and tokenizers in `model_path`.

```json
{
  "dummy_model": true,
  "dit_original_ckpt": "out/dummy/wan.safetensors"
}
```

## Inference settings

- **Quantized DiT.** Export the quantized weights and keep `dit_quantized=true` and the matching `dit_quant_scheme`. In dummy mode, `dit_original_ckpt` takes priority over `dit_quantized_ckpt`. Point the selected path at the export. Disable `lazy_load` and `dit_disk_streaming`.
- **Shards.** Use `--source models/wan/shards --output out/dummy-shards`. The script keeps top-level filenames, skips empty shards and refuses overwrites. Point `dit_original_ckpt` at the exported directory.
- **Separate adapter.** Export its file the same way. Set `adapter_model_path` to the exported adapter file. For another model, first check that its runner supports `dummy_model` and how it locates each component.
- **Wan T5 with CPU offload.** Set `t5_quantized=false` and `t5_lazy_load=false`. The optional Tiny VAE still requires its weights.

## If loading fails

Check every file in the selected directory. Each export has no tensor entries, `_is_dummy_meta="true"` and a populated `_tensor_meta`. Keep full checkpoints separate. If the source is empty or already includes dummy exports, choose the original weights and a fresh destination.
