---
name: extract-lora
description: Factor selected Linear weight differences into a LoRA with FP32 SVD. Choose Wan or Qwen-Image 2.1 layers, align checkpoint layouts and verify the merged result.
---

# Extract a LoRA

[Extraction script](extract_lora.py) · [Checkpoint reader](../checkpoint_reader.py) · [SVD](../lora_svd.py)

Start with a base and a tuned version of the same transformer. Pass the component file or directory containing its shards. For training checkpoints see [student inputs](../export_student_weights/SKILL.md#choose-the-component). Export first if frozen layers are missing. Merge adapter-only training results into their matching base before taking a difference.

## First run

Run from the repository root. Quote module globs and omit `.weight`. This example selects just two Wan projections per block.

```bash
python tools/extract/extract_lora/extract_lora.py \
  --source models/wan/transformer --target out/student \
  --layers 'blocks.*.self_attn.q' 'blocks.*.self_attn.v' \
  --output out/wan_qv.safetensors
```

The defaults are rank 32, alpha equal to the requested rank, BF16 output and CPU SVD. Use `--device cuda:0` for GPU SVD. Memory must fit the largest selected matrix and its SVD workspace. Use `--dtype fp32` when checking precision.

## Choose layers

Inspect both inventories before selecting patterns. The reader removes leading wrappers such as `module.`, `model.`, `diffusion_model.` and `transformer.`. If the base stores these prefixes on disk, [map its keys](../../convert/map_keys/SKILL.md#other-models) to the normalized layout before offline merging. Check that both sides have the intended block indices, names, orientations and shapes. A glob matches two-dimensional base weights, which can include embeddings. Select actual Linear projections.

```python
from tools.extract.checkpoint_reader import ModelWeights

weights = ModelWeights("out/student")
for key, shape in sorted(weights.shapes.items()):
    if key.endswith(".weight") and len(shape) == 2:
        print(key.removesuffix(".weight"), shape)
```

**Wan2.1**. For Diffusers names such as `blocks.0.attn1.to_q`, [map both components to the same layout](../../convert/map_keys/SKILL.md#wan21-dit) first. For the broader native selection replace the example's `--layers` argument with the following.

```bash
--layers 'blocks.*.self_attn.q' 'blocks.*.self_attn.k' 'blocks.*.self_attn.v' 'blocks.*.self_attn.o' \
         'blocks.*.cross_attn.q' 'blocks.*.cross_attn.k' 'blocks.*.cross_attn.v' 'blocks.*.cross_attn.o' \
         'blocks.*.ffn.0' 'blocks.*.ffn.2' text_embedding.0 text_embedding.2 time_embedding.0 time_embedding.2 time_projection.1 head.head
```

**Qwen-Image 2.1**. Reuse the layer list from the [reconstruction example](../reconstruct_lora/qwen_image_21_reconstruction.json) without collecting any traces. Run in Bash.

```bash
mapfile -t layers < <(python -c 'import json; print(*json.load(open("tools/extract/reconstruct_lora/qwen_image_21_reconstruction.json"))["layers"], sep="\n")')
python tools/extract/extract_lora/extract_lora.py \
  --source models/qwen/transformer --target models/tuned/transformer \
  --layers "${layers[@]}" --rank 64 --alpha 8 --dtype fp32 \
  --output out/qwen.safetensors
```

### Fused Qwen MLPs

The [native loader](../../../lightx2v/models/networks/qwen_image_21/weights/transformer_weights.py) expects separate `img_mlp.gate_layer.weight` and `img_mlp.proj.weight`. If either checkpoint has `img_mlp.gate_up.weight`, verify the producer's layout. For gate-first concatenation, generate a [separate mapping script](../../convert/map_keys/SKILL.md#other-models) that splits the even output dimension into equal row ranges, gate first and projection second. Reject collisions. Preserve every other tensor and the transformer config, and rebuild any shard index. Check that concatenating the halves exactly restores the input. Use split weights for extraction, reconstruction and merging.

## Verify

- Every pattern must match. Check selected and skipped counts against the intended layer set. Unchanged matrices are skipped. If all are unchanged no adapter is written.
- For each retained module expect `.lora_up.weight`, `.lora_down.weight` and a scalar FP32 `.alpha`, with no extra prefix. With effective rank `r = min(rank, rows, columns)`, compare `(alpha / r) * up.float() @ down.float()` with the rank-`r` SVD approximation of `target.float() - source.float()`. Allow for factor rounding.
- [Merge into a fresh copy](../../convert/merge_lora/SKILL.md) of the base in the same key layout. Check the exact updated targets and an untouched tensor. A full-rank FP32 test should recover the chosen target weights within floating-point tolerance. For an external loader requiring a prefix, rename both factors and their alpha together in a separate file and verify its loader.
