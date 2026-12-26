---
name: shard
description: Split DiT safetensors into block_N and non_block files for LightX2V disk lazy loading. Inspect custom block names and Wan Animate adapters when adapting this layout.
---

# Split weights by block

[中文](SKILL_ZH.md) · [Sharding script](shard_weights.py)

## Disk lazy loading

Use this layout when the target loader opens `block_N.safetensors`. The script recognizes top-level `blocks.N.*` and `transformer_blocks.N.*`. Check other prefixes [before splitting](#other-models).

```bash
python tools/convert/shard/shard_weights.py \
  --source out/wan-int8.safetensors --output out/blocks
```

Run from the repository root after any [LoRA merge](../merge_lora/SKILL.md) or [quantization](../quantize/SKILL.md). Pass one DiT safetensors file or its shard directory. Choose a directory without existing weights or indexes.

| Output | Contents |
| --- | --- |
| `block_0.safetensors`, `block_1.safetensors`, … | Weights and scales grouped by block number. |
| `non_block.safetensors` | All other keys, including embeddings and the head. Keep this file even when empty. |

The loader opens files by name. No JSON index is written. Use a compatible [lazy-loading preset](../../../configs/offload/disk/wan_i2v_phase_lazy_load_480p.json) with `lazy_load=true`. Set `dit_original_ckpt` for floating-point weights or `dit_quantized_ckpt` for quantized weights to the output directory. The linked Wan preset uses FP8. For this INT8 example, select a compatible INT8 backend.

## Verify the split

Check each input key appears exactly once. Compare the first and last blocks with the source, including scales. Only metadata common to all input shards is retained. Check required fields such as `quantization_profile` and `weight_qmax`.

## Other models

First confirm disk lazy loading is supported. For `double_blocks` and `single_blocks`, trace how the [reader](../../../lightx2v/common/ops/utils.py) resolves each group and index. Generate a separate script adapting `block_filename`. The generic script places unmatched keys in `non_block.safetensors` and stops if no blocks match.

**Wan Animate.** [WanAnimateFuserBlock](../../../lightx2v/models/networks/wan/weights/animate/transformer_weights.py) opens `face_adapter.fuser_block_2.safetensors` for `face_adapter.fuser_blocks.2.*`, even though adapter 2 runs at block 10 (`5 × 2`). Keep original keys together. This version passes a `safe_open` handle to a reader expecting a path. Report that limitation until a real adapter buffer load succeeds.
