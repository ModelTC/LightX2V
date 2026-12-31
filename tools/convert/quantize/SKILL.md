---
name: quantize
description: Export a complete MAGI-2 FP8 model. Quantize native Wan2.1 and MiniMax-H3 DiT checkpoints to FP8 or INT8. Prepare MiniMax-H3 FP8 video VAE decoder and text encoder checkpoints. H3 DiT also supports FP8 with FP16 accumulation and INT8 ConvRot. Generate scripts for other models and formats such as NVFP4.
---

# Quantize weights

[MAGI-2](quantize_magi2.py) · [Wan DiT](quantize_wan_dit.py) · [H3 DiT](quantize_minimax_h3_dit.py) · [H3 Video VAE](quantize_minimax_h3_vae.py) · [H3 Text](quantize_minimax_h3_text.py) · [Backend formats](references/backends.md) · [Model notes](references/models.md)

Run from the repository root. Standard FP8 uses `qtorch` and FP32 `.weight_scale` tensors shaped `[out, 1]` for linear layers. LightX2V imports NVIDIA Triton kernels from this repository.

**Wan and MiniMax-H3**

- Pass one native, unquantized DiT or video VAE safetensors file or a directory containing only its shards. H3 text requires an indexed directory.
- Conversion processes one matrix at a time on CPU or `--device cuda:0`, holding output in host RAM. Write to a new file outside the source tree.
- For DiT inference, set `dit_quantized=true`, select the matching `dit_quant_scheme` and point `dit_quantized_ckpt` at the file.

## MAGI-2

The native model root must contain `base/`, `text_encoder/`, `vae/`, `turbo_vae/` and `ear_vae/`. Reserve about 521 GB in a new or empty directory outside the source tree.

```bash
python tools/convert/quantize/quantize_magi2.py --source models/MAGI-2 --output models/MAGI-2-FP8
```

- All visible GPUs run by default. Use `CUDA_VISIBLE_DEVICES` for a subset, `--device cuda:0` for one GPU or `--device cpu`. Budget one output shard (up to 13.34 GB) plus buffers per worker in host RAM.
- `--dry-run` checks indexes and tensor headers without writing. Expect [376 DiT tensors (41 shards) and 400 Qwen projections (11 shards)](references/models.md#magi-2).
- `--resume` requires the same paths and unchanged source shard timestamps. It reuses completed shards with matching headers.
- For [inference](../../../scripts/magi2/README.md), set `--model_path` to the output root. The [H100 FA3 preset](../../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_offload.json) detects FP8 from the indexes without JSON changes.

## Wan2.1 DiT

Use unquantized native weights such as `blocks.0.self_attn.q.weight`. [Map Diffusers keys](../map_keys/SKILL.md) or [merge LoRA](../merge_lora/SKILL.md) first if needed.

```bash
python tools/convert/quantize/quantize_wan_dit.py --source out/wan.safetensors \
  --linear_type int8 --output out/wan-int8.safetensors
```

The script selects every two-dimensional `blocks.*.weight`. Use a compatible backend such as `int8-triton` for this example. [Split by block](../shard/SKILL.md) only for a compatible lazy loader.

## MiniMax-H3 DiT

Use the native `transformer` or `transformer_ref` directory for your variant. For 50 blocks, check the reported counts of 300 attention/FFN matrices and 50 AdaLN projections.

```bash
python tools/convert/quantize/quantize_minimax_h3_dit.py --source models/MiniMax-H3/transformer \
  --linear_type fp8-f16-accum --output out/minimax_h3_dit_fp8_f16_accum.safetensors

python tools/convert/quantize/quantize_minimax_h3_dit.py --source models/MiniMax-H3/transformer \
  --linear_type int8-convrot --output out/minimax_h3_int8_convrot.safetensors
```

| `--linear_type` | `dit_quant_scheme` | Weight quantization |
| --- | --- | --- |
| `fp8` | `fp8-triton` | Standard E4M3, qmax 448 |
| `fp8-f16-accum` | `fp8-f16-accum` or `fp8-f32-accum` | [H3 profile](references/models.md#minimax-h3), qmax 14 for attention and FFN, 448 for AdaLN |
| `int8` | `int8-triton` | Per-channel INT8, qmax 127 |
| `int8-convrot` | `int8-convrot` | [ConvRot](references/backends.md#int8-convrot) via `comfy-kitchen`, with `.convrot_groupsize` per matrix |

If `use_adaln_cache=true`, [prepare the AdaLN cache](../../../scripts/minimax_h3/README.md#adaln-cache) separately. Match the base checkpoint, variant, timestep grid and any LoRA settings affecting AdaLN or final norm, including `LORA_DTYPE`.

## MiniMax-H3 video VAE decoder

```bash
python tools/convert/quantize/quantize_minimax_h3_vae.py --source models/MiniMax-H3/vae \
  --linear_type fp8-f16-accum --output out/minimax_h3_video_vae_fp8_f16_accum.safetensors
```

Start from the original video VAE. The output includes the unchanged encoder. Set `video_vae_quantized=true`, point `video_vae_quantized_ckpt` at the output and set `video_vae_quant_scheme` to `fp8-f16-accum` for this example or `fp8-triton` for the default `--linear_type fp8`. Presets with CUTLASS FP8 encoder convolutions need a [separate conversion](references/models.md#minimax-h3).

## MiniMax-H3 text encoder

```bash
python tools/convert/quantize/quantize_minimax_h3_text.py --source models/MiniMax-H3/text_encoder \
  --output out/minimax_h3_text_encoder_fp8.safetensors
```

The script reads `model.safetensors.index.json` and exports Qwen3-VL language layers 0–49. It quantizes 350 projections and keeps embeddings and norms in BF16. Set `text_encoder_quantized=true`, `text_encoder_quant_scheme=fp8-triton` and `text_encoder_quantized_ckpt` to the output path.

## Other models and backends

> Generate and test a script for the EdenLive RTX 5090 preset using my native checkpoint. Prepare DiT, UMT5 and ProxyDINO for their respective backends.

1. Read the preset, component loader and operator. Compare their expected keys with the source headers. Use the relevant [model notes](references/models.md) to select projections and exceptions. The Wan matrix rule may include unrelated layers in a derivative.
2. Generate a standalone script using the Wan example for I/O and [shared quantizers](../../../lightx2v/common/quantization.py) for math. For INT8 ConvRot, use `weight, scale, group_size = quantize_int8_convrot(tensor)`. Follow the [backend format](references/backends.md) for scales, group sizes and metadata. NVFP4 packing produces **intermediate weights only**.
3. Verify coverage, finite scales and untouched tensors. Rebuild an index only if the loader needs it. Use the matching validator and target loader when available. Return the command, files, inference settings and verification scope. Distinguish fixture checks from real-model tests.
