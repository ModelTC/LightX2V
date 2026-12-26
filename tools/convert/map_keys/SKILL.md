---
name: map-keys
description: Rename Wan2.1 DiT keys between Diffusers and LightX2V. Generate a standalone converter for another checkpoint layout, fused layers or a PyTorch state dict.
---

# Map checkpoint keys

[中文](SKILL_ZH.md) · [Wan script](map_wan_dit_keys.py)

## Wan2.1 DiT

Diffusers uses `blocks.0.attn1.to_q.weight`. LightX2V uses `blocks.0.self_attn.q.weight`. Skip conversion if the target already reads your keys.

```bash
python tools/convert/map_keys/map_wan_dit_keys.py \
  --source models/wan/transformer --output out/wan.safetensors
```

Run from the repository root. Pass one safetensors file or a directory containing only this DiT's shards. The script renames keys on CPU and writes one new file. It preserves tensor values, shapes and dtypes. Keep configs and other components separately.

**Reverse direction.** Add `--reverse` with a native input and a fresh output. Reversing the result should restore every original key and tensor.

## Other models

> Convert my SwiftVR checkpoint to a runnable LightX2V directory. Use both implementations to verify the mapping and test loading.

Generate and test a separate script for the requested component. Keep the Wan example focused on Wan2.1.

1. Trace both loaders through the forward pass. For Wan, compare Diffusers `WanTransformer3DModel` with the [input weights](../../../lightx2v/models/networks/wan/weights/pre_weights.py), [block weights](../../../lightx2v/models/networks/wan/weights/transformer_weights.py) and [inference](../../../lightx2v/models/networks/wan/infer/transformer_infer.py). Diffusers `norm2` maps to `norm3` because both feed cross-attention.
2. Read any shard indexes on both sides as JSON and safetensors headers with `safe_open`. Map source → target by role. Determine split axes and order for fused QKV or gated MLPs from the code. Check whether transposition happens on disk or during loading.
3. Check for missing keys, collisions and unexplained leftovers. Compare the first and last blocks and the output head. Test transformed projections on the same input and use the target loader when available. Return the script, command and verification scope.

**Packaging.** For [SwiftVR](../../../scripts/swiftvr/README.md), include the transformer config, `reae.safetensors` and `prompt_embedding.safetensors` when a runnable directory is requested. For [EdenLive](../../../scripts/edenlive/README.md), preserve trained proxy channels and check UMT5 and CLIP separately. For [SekoTalk](../../../lightx2v/models/networks/wan/audio_model.py), distinguish the audio adapter from the R2V DiT and its LoRA.

## PyTorch checkpoints

For `.pt` or `.pth`, generate a separate script using `torch.load(path, map_location="cpu", weights_only=True)`. Follow the source loader to select the tensor dictionary, such as `module` in Hunyuan or `generator_ema` in Self Forcing. Save it with `safetensors.torch.save_file` and verify the tensors before [merging LoRA](../merge_lora/SKILL.md) or [quantizing](../quantize/SKILL.md).
