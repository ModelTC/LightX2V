# Quantization by model

[Quantize](../SKILL.md) · [Backend formats](backends.md)

Read only the matching component. Counts below are checks for the named presets. Derive the actual layer set from the selected revision, loader and checkpoint headers.

## MAGI-2

The [converter](../quantize_magi2.py) preserves shard names and tensor layouts. [Export the full model](../SKILL.md#magi-2) with [per-channel E4M3](backends.md) (qmax 448).

| Component | FP8 weights | Original precision |
| --- | --- | --- |
| DiT (`base/`) | 304 matrices (QKV, attention output, dense FFN, split/merge, shared and modality-specific experts) + 72 routed expert tensors | Pre/post adapters, mHC, routers, `linear_g`, norms, attention sinks |
| Qwen3.5-27B (`text_encoder/`) | Language MLP gate/up/down, self-attention Q/K/V/O, linear attention `in_proj_qkv`, `in_proj_z`, `out_proj` | Vision tower, embeddings, norms, convolutions, DeltaNet controls (`in_proj_a`, `in_proj_b`), LM head, MTP |

Copy Wan, Turbo and EAR VAEs and `base/audio_latent_stats.safetensors` unchanged.

- Append `_scale` to each full weight key. Store FP32 scales in the same shard, shaped `[out, 1]` for matrices or `[experts, out, 1]` for `W_gate_up` and `W_down` (independent per expert).
- The [DiT loader](../../../../lightx2v/models/networks/magi2/checkpoint_io.py) applies EP slicing and gate/up interleaving to weights and scales together.
- The [Qwen encoder](../../../../lightx2v/models/input_encoders/hf/magi2/joint_qwen35_encoder.py) runs layers 0–61, using 387 of the 400 FP8 projections exported across 64 layers.
- In both `model.safetensors.index.json` files, include scales in `weight_map` and all indexed tensor bytes in `metadata.total_size`. The [loader](../../../../lightx2v/models/runners/magi2/config.py) reads `metadata.quant_scheme="fp8-triton"` per component. The preset selects attention separately via `attn_type`.

## Wan and SekoTalk

- **Wan2.1.** Check attention, FFN and I2V image projections. For Wan Animate check the face adapter separately. For Self Forcing inspect `generator_ema` before selecting weights.
- **Encoders.** UMT5 uses attention and FFN matrices. For a vision-only CLIP export, select vision attention and MLP weights and exclude the text tower.
- **SekoTalk.** Handle the R2V distillation merge separately from the audio adapter. Quantize [audio projections](../../../../lightx2v/models/networks/wan/weights/audio/transformer_weights.py) `ca.N.to_q`, `to_kv` and `to_out` to FP8 with FP32 scales. Keep other audio tensors BF16. Check the [adapter filename](../../../../lightx2v/models/networks/wan/audio_model.py).

## EdenLive and LingBot Fast

For the [EdenLive RTX 5090 preset](../../../../scripts/edenlive/README.md), prepare three files.

| Component | Target |
| --- | --- |
| DiT | `wan-ar-fp8-f16-accum` |
| UMT5 | `wan-t5-fp8-f16-accum` for Q/K/V/O, FC1, FC2 and gate. Activation qmax 7. |
| [ProxyDINO](../../../../lightx2v/models/input_encoders/hf/edenlive/proxy_dino.py) | [INT8 ConvRot](backends.md#int8-convrot), group 256. Store `quant_scheme=int8-convrot` and `group_size=256`. |

For ProxyDINO, check for the `model.module.encoder.` prefix. Select `backbone.layer.N.attention.{q,k,v,o}_proj`, `mlp.{up,down}_proj` and `patch_projection`. Round their weights and biases to BF16 before quantizing the weights. Only use `edenlive-proxy-fp8-f16-accum` with activation qmax 7 when the preset requests FP8 for ProxyDINO.

For [LingBot Fast v2](../../../../configs/lingbot_fast/realtime_v2_fp8_f16_accum_sage_lighttae_5090_sp8.json), inspect `transformers/`. Expect 40 × (10 Wan projections + `cam_injector_layer1/2` + `cam_scale_layer` + `cam_shift_layer`), plus `patch_embedding_wancamctrl` and `c2ws_hidden_states_layer1/2`. Verify 563 matrices before writing `wan-ar-fp8-f16-accum`, `model_type=lingbot_fast` and `quantized_linears=563`.

## MiniMax-H3

- **DiT.** [Merge H3 LoRAs](../../merge_lora/SKILL.md#minimax-h3-lora) first if needed. Run the [H3 script](../quantize_minimax_h3_dit.py) with `--linear_type fp8-f16-accum`. It writes the [`h3-fp8-f16-accum` profile](../../../../lightx2v/common/checkpoint/quantized.py). Check 300 attention and FFN matrices at weight qmax 14 and 50 AdaLN projections at 448. Inference sets activation qmax 7 for the 300 projections. H3's `fp8-f32-accum` backend uses the same file. For INT8 ConvRot, use `--linear_type int8-convrot`.
- **[Video VAE decoder](../quantize_minimax_h3_vae.py).** The 216 attention and FFN matrices use weight qmax 448 for `fp8`. For `fp8-f16-accum`, both weight and activation qmax are 14. In both modes `proj_out` uses standard FP8, `proj_in` keeps its original precision and the 217 quantized layers use FP32 scales and FP16 biases.
- **Video VAE encoder.** Quantize the encoder separately. Start with the decoder script’s output. Preserve decoder tensors and metadata. Follow the [encoder policy](../../../../lightx2v/models/video_encoders/hf/minimax_h3/fp8_encoder_conv_policy.py) to quantize 27 of 33 Conv3D weights with `quantize_fp8_per_tensor`. Keep biases unchanged. Use qmax 448 for FP32 accumulation or 21 and the required encoder metadata for FP16 accumulation.
- **[Metal](../../../../lightx2v_kernel/apple/README.md).** Quantize the 300 main DiT projections only. Check both dimensions are divisible by 128. Use FP32 row scales and rebuild the index with the required metadata.

## Qwen and other models

- **[Qwen-Image-2.1](../../../../scripts/qwen_image_21/README.md).** Check 224 attention and image MLP projections for `qwen-image-21-fp8-f16-accum`. For the VAE use [is_fp8_decoder_conv](../../../../lightx2v/models/video_encoders/hf/qwen_image_21/fp8_conv.py) to select 32 Conv2D layers with qmax 21.
- **Qwen3-VL.** Read the BF16 index. The [H3 script](../quantize_minimax_h3_text.py) exports language layers 0–49 for the [H3 loader](../../../../lightx2v/models/input_encoders/hf/minimax_h3/qwen3vl.py). Qwen-Image-2.1 uses `text_config.num_hidden_layers`. Keep embeddings, input, post-attention and Q/K norms. Quantize seven attention and MLP projections per layer with `quantize_weight_per_channel` and FP32 scales.
- **Other DiTs.** Check both streams in earlier Qwen-Image and Hunyuan, including MLPs and modulation. Hunyuan may wrap tensors in `module`. For Z-Image inspect attention, feed-forward and AdaLN layers.
