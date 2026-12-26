# 各模型的量化要点

[English](models.md) · [量化](../SKILL_ZH.md) · [后端格式](backends_zh.md)

只查看目标组件。下列数量用于核对指定预设，实际选层以目标版本、加载器和权重文件头为准。

## Wan 与 SekoTalk

- **Wan2.1**　核对注意力、FFN 和 I2V 图像投影。Wan Animate 需单独检查人脸适配器。Self Forcing 先检查 `generator_ema`。
- **编码器**　UMT5 选择注意力与 FFN 矩阵。仅导出 CLIP 视觉塔时，选择视觉注意力和 MLP，排除文本塔。
- **SekoTalk**　R2V 蒸馏合并与音频适配器分开处理。对[音频投影](../../../../lightx2v/models/networks/wan/weights/audio/transformer_weights.py) `ca.N.to_q`、`to_kv`、`to_out` 使用 FP8 权重和 FP32 缩放值。其他音频张量保留 BF16，核对[适配器文件名](../../../../lightx2v/models/networks/wan/audio_model.py)。

## EdenLive 与 LingBot Fast

[EdenLive RTX 5090 预设](../../../../scripts/edenlive/README_zh.md)需要分别准备三个文件。

| 组件 | 目标 |
| --- | --- |
| DiT | `wan-ar-fp8-f16-accum` |
| UMT5 | 对 Q/K/V/O、FC1、FC2 和 gate 使用 `wan-t5-fp8-f16-accum`，激活 qmax 为 7。 |
| [ProxyDINO](../../../../lightx2v/models/input_encoders/hf/edenlive/proxy_dino.py) | [INT8 ConvRot](backends_zh.md#int8-convrot)，分组 256。记录 `quant_scheme=int8-convrot` 和 `group_size=256`。 |

ProxyDINO 先核对 `model.module.encoder.` 前缀。选择 `backbone.layer.N.attention.{q,k,v,o}_proj`、`mlp.{up,down}_proj` 和 `patch_projection`。这些层的权重、偏置先舍入为 BF16，再量化权重。仅当预设为 ProxyDINO 指定 FP8 时，使用 `edenlive-proxy-fp8-f16-accum` 和激活 qmax 7。

[LingBot Fast v2](../../../../configs/lingbot_fast/realtime_v2_fp8_f16_accum_sage_lighttae_5090_sp8.json) 检查 `transformers/`。40 个 Block 各有 10 个 Wan 投影和 `cam_injector_layer1/2`、`cam_scale_layer`、`cam_shift_layer`。另有 `patch_embedding_wancamctrl` 和 `c2ws_hidden_states_layer1/2`。确认共 563 个矩阵后，写入 `wan-ar-fp8-f16-accum`、`model_type=lingbot_fast` 和 `quantized_linears=563`。

## MiniMax-H3

- **DiT**　需要时先[合并 H3 LoRA](../../merge_lora/SKILL_ZH.md#minimax-h3-lora)。用 [H3 脚本](../quantize_minimax_h3_dit.py) 的 `--linear_type fp8-f16-accum` 写入 [`h3-fp8-f16-accum` 策略](../../../../lightx2v/common/checkpoint/quantized.py)。核对 300 个注意力和 FFN 投影的权重 qmax 为 14，50 个 AdaLN 投影为 448。推理端将注意力和 FFN 的激活 qmax 设为 7。H3 的 `fp8-f32-accum` 后端可复用同一份权重。[ConvRot 预设](../../../../configs/minimax_h3/distill/8steps/minimax_h3_int8_convrot_8step.json)使用 `--linear_type int8-convrot`。
- **[视频 VAE 解码器](../quantize_minimax_h3_vae.py)**　216 个注意力和 FFN 投影在 `fp8` 模式下使用权重 qmax 448，在 `fp8-f16-accum` 模式下权重和激活 qmax 均为 14。两种模式的 `proj_out` 都用标准 FP8，`proj_in` 保留原精度。217 个量化层的缩放值用 FP32，偏置用 FP16。
- **视频 VAE 编码器**　[5090 SLA 预设](../../../../configs/minimax_h3/distill/4steps/minimax_h3_fp8_4step_5090_vae_fp8_sla.json)需单独生成脚本。以解码器脚本的输出为输入，保留解码器权重和元数据。根据[编码器策略](../../../../lightx2v/models/video_encoders/hf/minimax_h3/fp8_encoder_conv_policy.py)用 `quantize_fp8_per_tensor` 量化 33 个 Conv3D 中的 27 个，偏置不变。FP32 累加时 qmax 为 448，FP16 累加时 qmax 为 21，并写入对应的编码器元数据。
- **[Metal](../../../../lightx2v_kernel/apple/README.md)**　仅量化 300 个 DiT 主干投影，两个维度均应能被 128 整除。按行保存 FP32 缩放值，并按要求写入元数据和重建索引。

## Qwen 和其他模型

- **[Qwen-Image-2.1](../../../../scripts/qwen_image_21/README_zh.md)**　`qwen-image-21-fp8-f16-accum` 核对 224 个注意力和图像 MLP 投影。VAE 用 [is_fp8_decoder_conv](../../../../lightx2v/models/video_encoders/hf/qwen_image_21/fp8_conv.py) 选取 32 个 Conv2D，qmax 为 21。
- **Qwen3-VL**　读取 BF16 索引。[H3 脚本](../quantize_minimax_h3_text.py)按[加载器要求](../../../../lightx2v/models/input_encoders/hf/minimax_h3/qwen3vl.py)导出语言层 0–49，Qwen-Image-2.1 按 `text_config.num_hidden_layers` 取层。保留词嵌入、输入归一化、注意力后的归一化和 Q/K 归一化。用 `quantize_weight_per_channel` 和 FP32 缩放值量化每层 7 个注意力和 MLP 投影。
- **其他 DiT**　早期 Qwen-Image 和 Hunyuan 分别核对两路权重，尤其是 MLP 和调制层。Hunyuan 权重可能包在 `module` 中。Z-Image 核对注意力、前馈和 AdaLN 层。
