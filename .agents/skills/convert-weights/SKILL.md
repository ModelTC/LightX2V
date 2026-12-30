---
name: convert-weights
description: Prepare or diagnose LightX2V checkpoints offline. Map keys, merge LoRA adapters, quantize weights, shard by block for lazy loading, or export dummy_model metadata.
---

# Convert LightX2V weights

To derive an adapter from two checkpoints or export a training student, use [extract-weights](../extract-weights/SKILL.md).

Check the source checkpoint against the target model's loader and inference configuration. Follow the guides below for the transformations the target needs. Run the selected script from the repository root with `--help` to check its options.

1. [Map keys](../../../tools/convert/map_keys/SKILL.md) when source and target names or tensor layouts differ.
2. [Merge LoRA](../../../tools/convert/merge_lora/SKILL.md) into matching floating-point weights before quantization if the adapter should be baked in.
3. [Quantize weights](../../../tools/convert/quantize/SKILL.md) for the selected inference backend and its scale format.
4. [Shard by block](../../../tools/convert/shard/SKILL.md) after conversion when the disk loader expects per-block files.

For `dummy_model`, [export metadata](../../../tools/convert/export_dummy_meta/SKILL.md) from the checkpoint whose names, shapes and dtypes the model should simulate. Keep the export separate from real weights.

Write to a fresh destination. Follow the selected guide's checks and report the output path, required inference settings and whether the target loader was tested.
