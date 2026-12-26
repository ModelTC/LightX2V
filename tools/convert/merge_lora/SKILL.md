---
name: merge-lora
description: Merge one or more LoRAs into floating-point weights offline. Check adapter targets, strengths and partial matches. Use native inference functions for MiniMax-H3.
---

# Merge LoRA adapters

[中文](SKILL_ZH.md) · [Merge script](merge_lora.py)

## One adapter

Use a floating-point base and matching adapter keys. For native MiniMax-H3, go to [MiniMax-H3 LoRA](#minimax-h3-lora) to preserve file-level alpha.

```bash
python tools/convert/merge_lora/merge_lora.py --source out/wan.safetensors \
  --lora_path models/style.safetensors --output out/merged.safetensors
```

Run from the repository root. Each input can be one safetensors file or a directory of its shards. The base loads on CPU by default. Use `--device cuda:0` if it fits.

**Check the result.** Compare each `Applied` count with the intended targets and review unused keys. A partial match can still produce a file. Remove merged adapters from the inference config. Use `out/merged.safetensors` as the source for [quantization](../quantize/SKILL.md) if needed.

## Multiple adapters

Replace the adapter argument with `--lora_path models/a.safetensors models/b.safetensors --lora_strength 0.8 0.5`. Paths and strengths pair in order. A single strength applies to all adapters. The default is `1.0`.

## Other models

Check the [LoRA loader](../../../lightx2v/common/checkpoint/lora.py) against an actual pair. For example, `foo.lora_A.weight` and `foo.lora_B.weight` target `foo.weight`. For different layouts, [map the keys](../map_keys/SKILL.md) or generate a separate script matching the model's inference merge. Compare a merged projection and an untouched tensor. For `.pt` or `.pth`, [convert the tensor dictionary](../map_keys/SKILL.md#pytorch-checkpoints) first.

### MiniMax-H3 LoRA

The generic command ignores H3 file-level alpha. Generate a standalone script using [H3's merge functions](../../../lightx2v/models/networks/minimax_h3/lora.py) for native `.lora_A.default.weight` and `.lora_B.default.weight` pairs.

1. Load the floating-point base with `load_weights(Path(base_path))` from the merge script. Keep its metadata. Put the repository root on `PYTHONPATH` for external scripts. Match the inference device and `GET_LORA_DTYPE()`. H3 imports initialize the configured LightX2V device.
2. In `lora_configs` order, open each adapter with `safe_open` and call `read_lora_pairs(source, adapter.get("alpha"))`. Alpha comes from the layer tensor, then file metadata, then config.
3. For each `prefix: (down, up, alpha)`, call `merge_lora_weight` on `weights[prefix + ".weight"]` with the **up tensor first**, then down, alpha and strength. Pass `lora_dtype` and `device` by keyword. Verify against inference and save the merged weights with their metadata.
