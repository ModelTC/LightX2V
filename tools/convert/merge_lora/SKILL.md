---
name: merge-lora
description: Merge one or more LoRAs into floating-point weights offline. Check adapter targets, strengths and partial matches. Use native inference functions for MiniMax-H3.
---

# Merge LoRA adapters

[Merge script](merge_lora.py)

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

## Adapters extracted from full weights

[Extract LoRA](../../extract/extract_lora/SKILL.md) writes the normalized module name plus up, down and FP32 alpha. Pass the exact base component in that same layout. When migrating from the old extraction merger, pass its `--alpha` value as `--lora_strength`. For a pair, the update is `strength * (alpha / rank) * (up @ down)`. Without layer alpha the pair scale defaults to 1. The script uses the base tensor's dtype for each update. To reproduce an FP32 merge followed by a BF16 export, start with fresh FP32 working weights and cast after all updates.

### Qwen-Image 2.1

- Match `module.weight` exactly. A legacy `transformer.` prefix does not automatically match an unprefixed base in this command. For such an adapter, strip the prefix from both factors and their alpha together after checking for collisions. Alternatively, use `LoRALoader(key_mapping_rules=[(r"^transformer\.", "")], target_keys=weights.keys())` in a separate script. Its merge modifies loaded tensors in place, so reload the base for each independent comparison.
- Inspect the [Qwen inference rules](../../../lightx2v/models/networks/qwen_image_21/lora.py) for adapters with metadata-only alpha. Supply the matching per-layer scalars before offline merging. Do not assume unit scaling for those files.
- [Split fused MLPs](../../extract/extract_lora/SKILL.md#fused-qwen-mlps) first. With 32 blocks and all 15 example patterns, reconstruction targets 232 matrices. A fused base can still report 168 updates while missing both MLP halves in every block. Compare the expected **target names** and counts. For an external fused consumer concatenate the merged halves in the verified order, keeping an untargeted half unchanged.

## Other models

Check the [LoRA loader](../../../lightx2v/common/checkpoint/lora.py) against an actual pair. For example, `foo.lora_A.weight` and `foo.lora_B.weight` target `foo.weight`. For different layouts, [map the keys](../map_keys/SKILL.md) or generate a separate script matching the model's inference merge. Compare a merged projection and an untouched tensor. For `.pt` or `.pth`, [convert the tensor dictionary](../map_keys/SKILL.md#pytorch-checkpoints) first.

### MiniMax-H3 LoRA

The generic command ignores H3 file-level alpha. Generate a standalone script using [H3's merge functions](../../../lightx2v/models/networks/minimax_h3/lora.py) for native `.lora_A.default.weight` and `.lora_B.default.weight` pairs.

1. Load the floating-point base with `load_weights(Path(base_path))` from the merge script. Keep its metadata. Put the repository root on `PYTHONPATH` for external scripts. Match the inference device and `GET_LORA_DTYPE()`. H3 imports initialize the configured LightX2V device.
2. In `lora_configs` order, open each adapter with `safe_open` and call `read_lora_pairs(source, adapter.get("alpha"))`. Alpha comes from the layer tensor, then file metadata, then config.
3. For each `prefix: (down, up, alpha)`, call `merge_lora_weight` on `weights[prefix + ".weight"]` with the **up tensor first**, then down, alpha and strength. Pass `lora_dtype` and `device` by keyword. Verify against inference and save the merged weights with their metadata.
