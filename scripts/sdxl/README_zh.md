# SDXL base 1.0 文本生成图像

[English](README.md) | [简体中文](README_zh.md)

支持在单张 NVIDIA、寒武纪 MLU、沐曦或昇腾设备上根据提示词生成图像。下面的命令均从 LightX2V 仓库根目录执行。

## 环境与权重

完成 [LightX2V 环境准备](../../docs/ZH_CN/source/getting_started/quickstart.md)。NVIDIA A100 的环境为 PyTorch 2.6.0 / CUDA 12.4、Transformers 5.17.0 / Diffusers 0.40.0。
准备本地 [stabilityai/stable-diffusion-xl-base-1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)，保留 `unet`、`vae`、`text_encoder`、`text_encoder_2`、`tokenizer`、`tokenizer_2` 和 `scheduler` 子目录。已有权重可直接复用；FP16 权重文件在加载后转换到下面说明的推理精度。

## 选择设备

使用厂商提供的、支持原生 BF16 的 PyTorch 环境。寒武纪需要匹配的 torch_mlu，沐曦需要 MACA，昇腾需要 torch_npu 和 CANN。下列入口共用同一套权重与参数，默认选择一张卡，并将参数转交给统一的 SDXL 推理脚本。使用 Python API 时，请在导入 LightX2V 前设置 `PLATFORM` 和可见设备环境变量。

| 设备 | `PLATFORM` | 可见设备环境变量 | 启动脚本 |
| --- | --- | --- | --- |
| NVIDIA A100 | `cuda`（默认） | `CUDA_VISIBLE_DEVICES` | `scripts/sdxl/run_sdxl.sh` |
| 寒武纪 MLU590 | `cambricon_mlu` | `MLU_VISIBLE_DEVICES` | `scripts/platforms/mlu/run_sdxl.sh` |
| 沐曦 C500 | `metax_cuda` | `MACA_VISIBLE_DEVICES` 或 `CUDA_VISIBLE_DEVICES` | `scripts/platforms/metax/run_sdxl.sh` |
| 昇腾 NPU | `ascend_npu` | `ASCEND_RT_VISIBLE_DEVICES` | `scripts/platforms/ascend_npu/run_sdxl.sh` |

在 MLU590 上，安装提供 Flash Attention 和门控 GELU 的配套 `torch_mlu_ops` 后，1024 × 1024、进入 UNet 的批量为 2、文本长度为 77 的输入默认启用融合算子、channels-last 卷积和使用 FP32 参数的混合精度 LayerNorm。其他形状使用原有 UNet。两条路径均在单次请求内复用文本 K/V，并以压缩级别 1 和 RLE 无损保存 PNG。预排布权重会占用额外显存，融合算子可能改变输出像素。初始化模型前设置 `LIGHTX2V_SDXL_MLU_OPTIMIZE=0` 可恢复原有算子、显存占用和 PNG 编码方式。

MLU590 单图 CFG 在省略负提示词且模型使用零条件时默认启用 `SDXL_MLU_CFG=tensor`，仅计算正向交叉注意力，保留负向输出偏置。这可能改变像素，设置 `SDXL_MLU_CFG=off` 可恢复之前的 MLU 路径。可用 `bash lightx2v_platform/ops/sdxl/cambricon_mlu/build.sh` 构建可选的 BANG C 内核，再设置 `SDXL_MLU_CFG=bang`，缺少动态库时回退到张量实现。低分辨率特征复用是近似方法，默认 `SDXL_MLU_COARSE=off`。仅在上述零条件、1024 × 1024、标准 30 步调度下可选择 `six` 或 `ten` 复用六步或十步。

沐曦 C500 可使用 MACA 编译器运行 `bash lightx2v_platform/ops/sdxl/metax_cuda/build.sh`，随后在加载模型前设置 `LIGHTX2V_SDXL_METAX_OPTIMIZE=1`。该开关默认关闭。它为批量 2、1024 × 1024、77 个文本 token 的 BF16 UNet 启用 Wave64 GEGLU、残差与 FP32 LayerNorm 融合、文本 K/V 复用及单步图回放。其他形状沿用原路径。每个实例只支持在固定设备和流上串行推理，变更权重或流后请重建实例。

昇腾环境需先加载 CANN 的 `set_env.sh`。生成期间临时关闭卷积和矩阵乘法的 HF32，退出时恢复原设置。两项 UNet 优化默认关闭。设置 `LIGHTX2V_SDXL_ASCEND_BSH_ATTN=1` 可为头维度为 64 的 BF16 输入启用 BSH 融合注意力。设置 `LIGHTX2V_SDXL_ASCEND_MIXED_LN=1` 可为形状为 `[2, 1024, 1280]` 的连续 BF16 输入启用混合精度 LayerNorm，要求参数为 FP32 且 epsilon 为 `1e-5`。其余输入沿用默认计算路径。

在 Ascend 910B2C 上，启用 BSH 后，单图 1024 × 1024、CFG 开启、77 个文本 token 且模型以零向量填充省略的负提示词时，UNet 默认在一次请求内复用 K/V。它保留双行批量的文本投影，仅计算正向分支的交叉注意力，并把输出偏置加回负向分支。前馈层先按输出通道拆分权重，使 GEGLU 的两个输入连续，保留 GELU 后的 BF16 舍入。启用混合 LayerNorm 时，正向分支也可使用连续的 `[1, 1024, 1280]` 输入。显式负提示词（包括空字符串）、外部文本向量及其他形状沿用原路径。设置 `LIGHTX2V_SDXL_ASCEND_ZERO_CFG=0` 可单独关闭这组优化。

## 推理

启动脚本默认使用 [sdxl.json](../../configs/sdxl/sdxl.json)。直接运行 `python -m lightx2v.infer` 时请指定 `--config_json configs/sdxl/sdxl.json`。

```bash
MODEL_PATH=/path/to/stable-diffusion-xl-base-1.0 \
PROMPT="A red apple on a wooden table, studio photograph." \
SEED=42 SAVE_RESULT_PATH=save_results/sdxl/result.png \
bash scripts/sdxl/run_sdxl.sh --size 1024 1024
```

默认尺寸为 1024 × 1024，高、宽均须为 8 的正整数倍。默认使用 50 步 Euler 和 CFG 5.0。未指定种子时使用当前随机数状态。设置 `CONFIG_JSON` 可覆盖启动参数 `infer_steps` 和 `cfg_scale`，也可按请求传入 `--num_inference_steps` 和 `--guidance_scale`。

两个 CLIP 编码器默认使用相同文本，可通过 `--prompt_2` 和 `--negative_prompt_2` 指定第二组文本。官方权重下，省略 `--negative_prompt` 会使用零条件，显式传入 `--negative_prompt ""` 会编码空文本。多条提示词使用 JSON 数组，下例生成四张图片。

```bash
PROMPT='["A red apple", "A blue vase"]' SEED=42 bash scripts/sdxl/run_sdxl.sh \
    --prompt_2 '["Studio lighting", "Sunlight"]' --num_images_per_prompt 2 \
    --size 512 768 --original_size 768 1024 --crops_coords_top_left 0 32 --target_size 512 768
```

支持 `--clip_skip`、`--guidance_rescale`、`--denoising_end` 和自定义 `--timesteps` 或 `--sigmas`（二选一）。负向尺寸条件用 `--negative_original_size`、`--negative_target_size` 及 `--negative_crops_coords_top_left`。

单图保存在 `SAVE_RESULT_PATH`，多图按提示词顺序添加 `_000`、`_001` 等后缀。默认 `--output_type pil` 输出完整解码图片。选择 `np` 保存 NHWC 数组（.npy），`pt` 保存 NCHW 图像张量（.pt），`latent` 跳过 VAE 并保存潜变量（.pt）。后三种格式按整个批次保存。

[Python API](../../docs/ZH_CN/source/getting_started/python_api.md) 的 `generate` 还支持 `generator`（单个或每张图一个，和 `seed` 二选一）、`latents` 及预编码的 `prompt_embeds` 与 `pooled_prompt_embeds`，负向嵌入使用对应的 `negative_` 前缀。单图结果键为 `image`，多图为 `images`。

文本编码器和 UNet 使用 BF16，归一化、CFG、采样状态与 VAE 使用 FP32。参见[模型许可证](../../lightx2v/models/networks/sdxl/LICENSE)。
