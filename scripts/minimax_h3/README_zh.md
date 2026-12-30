# MiniMax-H3

[English](README.md) | [简体中文](README_zh.md)

运行前，设置所选脚本中的 `lightx2v_path`、`model_path` 和 `CUDA_VISIBLE_DEVICES`。

## 模型权重与任务

从官方 Hugging Face 仓库 [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) 下载 Diffusers 格式权重，`model_path` 指向本地模型目录。

| 任务 | 请求输入 | Transformer |
| --- | --- | --- |
| `t2av` | `prompt` | `transformer` |
| `i2av` | `prompt`、`image_path`（首帧） | `transformer` |
| `l2av` | `prompt`、`last_frame_path` | `transformer` |
| `fl2av` | `prompt`、`image_path`、`last_frame_path` | `transformer` |
| `ref2av` | `prompt`、参考图片和/或视频，以及可选的参考音频 | `transformer_ref` |

启动时须指定 `--model-variant`：`fl2av` 支持表中前四种任务，`ref2av` 支持参考任务。请求通过 `task` 选择任务，基础分支切换任务无需重新加载。两个分支可共用推理 JSON，LoRA 和量化权重须与分支匹配。

## 推理配置

| 配置 | 设备 | 步数与并行方式 | 适用任务 | 启动脚本 |
| --- | --- | --- | --- | --- |
| [默认单卡](../../configs/minimax_h3/minimax_h3.json) | 1 × H100 | 29 步 BF16，整模型卸载 | 上述五种任务 | [`run_minimax_h3_t2av.sh`](run_minimax_h3_t2av.sh) |
| [默认多卡](../../configs/minimax_h3/minimax_h3_sp.json) | 4 × H100 | 29 步 BF16，SP4 | 上述五种任务 | [`run_minimax_h3_t2av_parallel.sh`](run_minimax_h3_t2av_parallel.sh) |
| [I2AV](../../configs/minimax_h3/4090/minimax_h3_i2av_4090d.json) | 8 × 4090D | 8 步，SP8，LoRA `consumer` | `i2av`，`--model-variant fl2av` | [`run_minimax_h3_i2av_4090d.sh`](4090/run_minimax_h3_i2av_4090d.sh) |
| [Ref2AV](../../configs/minimax_h3/4090/minimax_h3_ref2av_4090d.json) | 8 × 4090D | 8 步，TP2 × SP4，LoRA `merge` | `ref2av`，`--model-variant ref2av` | [`run_minimax_h3_ref2av_4090d.sh`](4090/run_minimax_h3_ref2av_4090d.sh) |

两份 H100 默认配置都使用 LightX2V 自带的 `rmsnorm-triton`。单卡使用 SageAttention2，四卡使用 FlashAttention 3 和 CUDA IPC。同一台主机上的四张卡需支持显存互访。两份默认配置都生成 124 帧、544 × 960 的视频。

两份 RTX 4090D 配置都需要运行环境支持 `fp8-sgl` 和 `sgl-kernel`，默认生成 362 帧、分辨率为 768 × 1344 的视频。使用前将本地副本中的 `/path/to/` 换成实际的文本编码器、视频 VAE、LoRA 和缓存路径。两个分支的 LoRA 不同，分别生成缓存。用 `--config_json` 为缓存和推理指定同一份 JSON。

### Radeon 8060S 上的 ROCm 推理

[gfx1151 使用说明](rocm/README_zh.md)提供文＋首图、首尾帧和参考视频三种示例。两份实验配置均启用四步近似稀疏注意力，参考视频配置还会缩小动作参考。两项均可单独关闭。

#### 单独加速参考视频编码

在 Radeon 8060S（gfx1151）上，可在推理 JSON 中设置 `"vae_encoder_conv_mode": "rocm_wmma"`，为 H3 视频编码器启用 FP16 隐式 GEMM。该内核针对部分 17 帧视频分块及其下采样后的特征形状，避免将三维卷积的输入完整展开为列矩阵。默认值仍为 `"torch"`。

该路径使用 PyTorch 的 HIPRTC 内核编译接口，已在 PyTorch 2.11 和 ROCm 7.2.4 上测试。设备或编译接口不支持、输入形状不匹配、启用编码器编译时均沿用原卷积。建议使用标准 FP16 编码器权重和模型级卸载，关闭编码器编译。共享 CPU 权重时请使用默认模式。

## AdaLN 缓存

首次推理或启动服务前先生成匹配的缓存。已有匹配缓存时可跳过。

1. **确认缓存配置。** 推理 JSON 中保留以下字段（示例配置已包含）：

   ```json
   {
     "use_adaln_cache": true,
     "adaln_cache_dir": "~/.cache/lightx2v/adaln"
   }
   ```

2. **编辑[缓存生成脚本](../../tools/cache_minimax_h3_adaln/run_cache_minimax_h3_adaln.sh)。** 按下表设置参数：

   | 参数 | 如何设置 |
   | --- | --- |
   | `lightx2v_path`、`model_path` | 与推理脚本使用相同的仓库路径和模型路径。 |
   | `CUDA_VISIBLE_DEVICES` | 选择用于生成缓存的 GPU，例如 `0`；生成缓存只需单卡。 |
   | `--config_json` | 指向推理使用的 JSON。 |
   | `--model-variant` | `t2av`、`i2av`、`l2av`、`fl2av` 均填 `fl2av`；参考任务填 `ref2av`。 |

3. **生成缓存。** 在仓库根目录运行：

   ```bash
   bash tools/cache_minimax_h3_adaln/run_cache_minimax_h3_adaln.sh
   ```

   日志出现 `AdaLN cache saved to` 即表示完成，随后可运行下方的离线推理或启动服务。缓存保存在 `adaln_cache_dir` 下的子目录中，推理会自动读取，无需手动指定缓存文件。

> **缓存复用**：更换基座分支／权重、时间步序列，或更改影响 AdaLN／末层的 LoRA（含 strength、alpha、模式、`LORA_DTYPE`）时，需重新生成缓存。导出与推理使用相同设置；不修改调制层的 LoRA 可共用基座 cache。

## 离线推理

在仓库根目录运行表中对应的启动脚本。以下示例使用 H100 单卡默认配置。

```bash
bash scripts/minimax_h3/run_minimax_h3_t2av.sh
```

四卡运行 `bash scripts/minimax_h3/run_minimax_h3_t2av_parallel.sh`。

在推理 JSON 中添加 `video_codec_options` 设置 MP4 编码选项，例如：

```json
{
  "video_codec_options": {
    "preset": "ultrafast",
    "crf": "18"
  }
}
```

## Python API

生成器创建与配置优先级见 [Python API 指南](../../docs/ZH_CN/source/getting_started/python_api.md)。

## 视频编辑

四种编辑模式都使用 `ref2av`，输入一段驱动视频和一张或多张参考图。按需在本地创建对应的编辑配置。

| 模型 | 编辑效果 |
| --- | --- |
| `minimax_h3_animate` | 动作迁移。保留参考图中的人物和场景，跟随视频里的动作、节奏和互动。 |
| `minimax_h3_replace` | 人物替换。用参考图中的人物替换视频中的指定角色，保留视频的场景、运镜和表演。 |
| `minimax_h3_subject_replace` | **主体替换** 保留原片镜头，同时替换指定商品、衣服、配饰、人物或背景。 |
| `minimax_h3_remake` | **创意复刻** 用新素材重新设计画面和动作，参考原片的运镜、转场和节奏。 |

### 自备编辑配置

将下方示例保存为 `configs/minimax_h3/<model_cls>.json`。动作迁移的文件名为 `minimax_h3_animate.json`。切换模式时，同步修改文件名、`model_cls`、`request_defaults.prompt` 和下方命令中的 `model`，保留 `model_variant` 为 `ref2av`。

```json
{
  "model_cls": "minimax_h3_animate",
  "lora_mode": "merge",
  "model_variant": "ref2av",
  "infer_steps": 6,
  "fps": 24,
  "enable_cfg": false,
  "cpu_offload": false,
  "use_adaln_cache": true,
  "adaln_cache_dir": "adaln",
  "text_encoder_cpu_offload": true,
  "text_encoder_offload_granularity": "block",
  "reference_image_resize_mode": "match",
  "attn_type": "flash_attn3",
  "rms_type": "torch_native",
  "rope_type": "torch_real_rope",
  "feature_caching": "NoCaching",
  "video_flow_shift": 12.0,
  "audio_flow_shift": 3.0,
  "scheduler_type": "lcm",
  "distilled_sigma_values": [1.0, 0.75, 0.5, 0.25, 0.1, 0.04, 0.0],
  "request_defaults": {
    "seed": 42,
    "prompt": "Animate the subject and scene in <Picture 1> using the actions and timing in <Video 1>. Preserve the reference subject and background."
  },
  "text_encoder_load_on_init": false,
  "text_encoder_release_block_offload_buffers": false,
  "hybrid_checkpoint": "editing/minimax_h3_hybrid_fl2va_ref2va_b25-49-int8.safetensors",
  "dit_original_ckpt": "editing/character_swap_pika6_bf16.safetensors",
  "premerged_loras": [
    {"path": "loras/pika_h3_flex_ref2va_v1_bf16.safetensors", "strength": 1.0},
    {"path": "loras/h3_character_swap_v1.5.safetensors", "strength": 0.5}
  ]
}
```

### 编辑权重和 AdaLN 缓存

保留原生 H3 模型目录，并自行提供已转换的 BF16 权重和配套的 AdaLN 缓存。示例路径相对于 `H3_MODEL_PATH`。四种模式的权重、LoRA 和调度参数相同时，可共用这些文件。

| 配置项 | 默认路径 | 用途 |
| --- | --- | --- |
| `dit_original_ckpt` | `editing/character_swap_pika6_bf16.safetensors` | 已合并 LoRA 的 BF16 权重 |
| `adaln_cache_dir` | `adaln/` | 配套 AdaLN 缓存的根目录 |

[加载器](../../lightx2v/models/runners/minimax_h3/edit/config.py)会核对 safetensors 元数据中的两个字符串。`original` 填写 `hybrid_checkpoint` 的文件名，不含目录。`lora` 按 `premerged_loras` 的顺序，将 `(文件名, float(强度))` 组成列表后取 Python `repr`。未合并 LoRA 时填写 `[]`。

缓存匹配时会检查权重文件的绝对路径、大小和修改时间。任一项变化都会导致原缓存不再匹配。

### 离线推理

```bash
export H3_MODEL_PATH=/path/to/MiniMax-H3
export DTYPE=BF16 SENSITIVE_LAYER_DTYPE=BF16
model=minimax_h3_animate
config="configs/minimax_h3/$model.json"
python -m lightx2v.infer --model_cls "$model" --model-variant ref2av --task ref2av \
  --model_path "$H3_MODEL_PATH" --config_json "$config" \
  --video_path driving.mp4 --image_path character.png --save_result_path "$model.mp4"
```

默认按 24 fps 处理整段视频，保留原声，种子为 42。输出按驱动视频的宽高比选择 768p 画布，宽高对齐到 32 的倍数。可用 `--size 768 1344` 指定高、宽，或用 `--num_frames 240` 只处理前 10 秒。

剩余超过 141 帧时，每段处理 124 帧，向前推进 119 帧。下一段复用上一段末尾 5 帧对应的两个视频 latent。拼接时裁掉重复帧和尾段补帧。

多人场景可传 `--image_path first.png second.png`，在 `--prompt` 里用 `<Picture 1>` 和 `<Picture 2>` 指明角色。默认每段共用同一条提示词。要按段描述动作，可按顺序传入每段的完整提示词，例如 240 帧用 `--window_prompts "$(cat 01.txt)" "$(cat 02.txt)"`。参见[提示词编写指南](../../.agents/skills/h3-video-edit/SKILL.md)。

主体替换和创意复刻时，按图片顺序给 `--reference_roles` 传入每张图的角色，同一主体的不同视角使用相同名称。使用以 `subject_definitions:` 开头的完整提示词时，省略 `--reference_roles`。通过 `--guide_scale` 调整原视频提供的细节。局部主体替换使用全尺寸引导，例如 `--edit_range 48 120` 只编辑第 48 至 119 帧。

## 少步草片与 RGB 视频重生成

低成本抽卡的草片筛选、高清重生成与启动脚本，参见 [MiniMax-H3 Roll 文档](../minimax_h3_roll/README_zh.md)。

## LoRA

模式写在推理 JSON 的 `lora_mode` 中，不设置时默认 `merge`。RTX 4090D 的 I2AV 配置使用 `consumer`。

```json
{
  "lora_mode": "consumer"
}
```

精度仍使用环境变量，**导出 cache 和推理时保持一致**：

```bash
export LORA_DTYPE=BF16  # BF16、FP16、FP32；不设置时跟随 DTYPE
```

| DiT 权重 | `lora_mode` | 行为 |
| --- | --- | --- |
| 原始 BF16 | `merge`（默认）、`separate`、`consumer` | 分别表示加载时合并、独立分支计算、将分支相加融合进 H3 的激活/残差算子。 |
| 量化 FP8 或 INT8，包括 ConvRot | `separate`、`consumer` | 保留现有量化 GEMM 和浮点 LoRA 分支，不支持将 LoRA 合并进量化 DiT 权重。 |

`consumer` 目前只支持 CUDA 上的 `minimax_h3`，支持 eager 和 `use_compile: true`，可使用
序列并行和 model/block offload。融合算子保留中间 dtype 舍入，也支持 BF16 投影搭配 FP32
gate/residual。具体后端的数值一致性和速度需要实测，不承诺统一加速幅度。
编译可能改变 block 其他计算的舍入方式，因此不保证 eager/compile 逐位一致。
量化编译还要求所选 GEMM/attention 后端支持 tracing；consumer 不替换这些后端。

`separate` 和 `consumer` 都保留请求间切换 LoRA 的能力，不修改基座权重。
运行时切换能力与计算模式是两个概念。

启动前设置 `export LORA_DTYPE=FP32`（也可选 `BF16`／`FP16`）；未设置时跟随
`DTYPE`，不跟随 `SENSITIVE_LAYER_DTYPE`。它统一控制三种模式的 LoRA 权重和计算精度。
merge 最终转回基座权重 dtype；separate／consumer 在两路**相加后**转回基座投影输出
的 dtype，不改变基座精度和量化 GEMM。FP32 merge 仍有最终的权重舍入，不等价于独立分支。
旧 JSON 字段 `lora_merge_force_fp32` 已移除，不需要在 JSON 中增加 `lora_dtype`。

基础任务四步 v1.0 LoRA 示例：在 `minimax_h3.json` 的本地副本中添加或修改以下字段，`path` 填本地 LoRA 路径：

```json
{
  "lora_mode": "consumer",
  "infer_steps": 4,
  "video_flow_shift": 6.0,
  "audio_flow_shift": 3.0,
  "scheduler_type": "euler",
  "lora_configs": [
    {
      "path": "/path/to/minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors",
      "strength": 1.0,
      "alpha": 128
    }
  ]
}
```

支持 H3 Turbo 的原生（非 ComfyUI）LoRA。alpha 优先级：逐层 alpha tensor →
文件 metadata 的 alpha → `lora_configs[].alpha`；内嵌 alpha 存在时忽略配置值。
日志打印来源、数值和层数。rank 从权重形状读取，AdaLN 和 `norm_out.linear` 不用另配。

RTX 4090D 的 I2AV 配置使用 `minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16.safetensors`，8 步 Euler，shift 12/3，strength=1。alpha 直接读取权重中的逐层值。Ref2AV 使用独立的融合 LoRA，模式为 `merge`。
最早的 FL2V v0.1 没有内嵌 alpha，需要配置指定。仓库中的完整 FP8 transformer 不是 LoRA。

### 调度器与带 LoRA 的 AdaLN cache

统一字段为 `scheduler_type`：支持 `euler`、`lcm`，基座默认保留 `reference_blend`。
不兼容旧字段名。LCM 对齐 Pika H3 的“预测干净样本再加噪”更新，不是少跑几步的 Euler。
匹配的六步 LCM 权重使用：

```json
{
  "scheduler_type": "lcm",
  "infer_steps": 6,
  "distilled_sigma_values": [1.0, 0.75, 0.5, 0.25, 0.1, 0.04, 0.0],
  "video_flow_shift": 12.0,
  "audio_flow_shift": 3.0
}
```

这里是**未做 shift** 的基础 sigma，包含首尾端点，必须有 `infer_steps + 1` 个值，
从 1 严格递减到 0；视频和音频各自做一次 shift。不要随意将 Euler 权重改用 LCM。

使用**同一份推理 JSON（含 `lora_mode`）和相同的 `LORA_DTYPE` 环境变量**（含 LoRA、strength 和调度器配置）导出 cache：

```bash
PYTHONPATH=. python tools/cache_minimax_h3_adaln/cache_minimax_h3_adaln.py \
  --model_path /path/to/MiniMax-H3 --model-variant fl2av \
  --config_json /path/to/your_inference_config.json
```

Ref 基座改成 `--model-variant ref2av`。缓存标识包含基座、时间步、相关 LoRA、strength
及合并精度；`separate`/`consumer` 的调制计算相同，可共用 cache，`merge` 单独导出。
原有 H3 cache 需重新生成一次。推理时不会重复应用已写入缓存的 AdaLN／末层 LoRA。
运行时切换或移除 LoRA 前，先导出对应 cache；缺少 cache 时在更改当前 adapter 前报错。
没有调制层更新的旧版 LoRA 可以共用基座 cache。

### Pika-H3-Flex 六步 LoRA

[官方实现](https://github.com/Pika-Labs/Pika-H3-Flex)发布了独立的 FL2VA 和 Ref2VA adapter，
两者均为 rank/alpha=128/128、strength=1，使用上面的六步 LCM 时间表及 shift 12/3。
为两个分支分别复制 `minimax_h3.json` 到 `save_results/pika_fl2av.json` 和 `save_results/pika_ref2av.json`，应用上面的 LCM 参数，并按下例设置 LoRA。Ref2AV 使用 `ref2va/adapter.safetensors`，另设 `"reference_image_resize_mode": "match"`。

```json
{
  "lora_mode": "consumer",
  "lora_configs": [
    {"path": "/path/to/pika-h3-flex/fl2va/adapter.safetensors", "alpha": 128, "strength": 1.0}
  ],
  "offload_granularity": "block",
  "text_encoder_offload_granularity": "block",
  "request_defaults": {"num_frames": 124, "size": [768, 1344]}
}
```

```bash
hf download Pika-Labs/Pika-H3-Flex fl2va/adapter.safetensors ref2va/adapter.safetensors --local-dir /path/to/pika-h3-flex

export DTYPE=BF16
export LORA_DTYPE=BF16
export SENSITIVE_LAYER_DTYPE=FP32
export PYTHONPATH=.
model_path=/path/to/MiniMax-H3
config_path=save_results/pika_fl2av.json

python tools/cache_minimax_h3_adaln/cache_minimax_h3_adaln.py \
  --model_path "$model_path" --model-variant fl2av --config_json "$config_path"
python -m lightx2v.infer \
  --model_cls minimax_h3 --model-variant fl2av --task t2av \
  --model_path "$model_path" --config_json "$config_path" \
  --prompt 'integrated_multimodal_description: A fox walks through a snowy forest. overall_soundscape: Wind and crunching snow. non_diegetic_music: N/A' \
  --seed 42 --save_result_path output_pika_t2av.mp4
```

I2AV 增加 `--image_path`；L2AV 增加 `--last_frame_path`；FL2AV 同时传两张图，并对应修改 `--task`。
Ref2AV 使用独立配置和 cache：

```bash
config_path=save_results/pika_ref2av.json
python tools/cache_minimax_h3_adaln/cache_minimax_h3_adaln.py \
  --model_path "$model_path" --model-variant ref2av --config_json "$config_path"
python -m lightx2v.infer \
  --model_cls minimax_h3 --model-variant ref2av --task ref2av \
  --model_path "$model_path" --config_json "$config_path" \
  --image_path /path/to/reference.png \
  --prompt 'Animate the subject in <Picture 1>, preserving its appearance and setting. Natural motion and ambient sound, no music.' \
  --seed 42 --save_result_path output_pika_ref2av.mp4
```

示例默认 768×1344、124 帧、单卡 block offload，未量化；官方的 LoRA 分支使用 BF16，
因此显式设置 `LORA_DTYPE=BF16`。也可设置 `lora_mode: "separate"`；merge 的权重舍入不等价于独立分支。
Ref 示例统一使用 `reference_image_resize_mode: "match"`，按输出画布面积约束参考图、保留宽高比且不放大。
这是本项目选用的预处理，与 Pika 官方 768p 档位的参考图短边 2048 缩放不等价。
LightX2V 与官方使用的 attention/kernel 仍可能产生数值差异。

## 服务与 POST 请求

单卡和四卡服务都使用 `--model-variant fl2av`，支持 `t2av`、`i2av`、`l2av` 和 `fl2av`。准备好 AdaLN 缓存，在所选脚本中设置 `lightx2v_path`、`model_path` 和 `CUDA_VISIBLE_DEVICES`。在仓库根目录选一条命令启动服务。

| 设备 | 配置 | 启动命令 |
| --- | --- | --- |
| 1 × H100 | [`minimax_h3.json`](../../configs/minimax_h3/minimax_h3.json) | `bash scripts/minimax_h3/server/start_server.sh` |
| 4 × H100 · SP4 | [`minimax_h3_sp.json`](../../configs/minimax_h3/minimax_h3_sp.json) | `bash scripts/minimax_h3/server/start_server_parallel.sh` |

模型加载完成后，在另一终端运行请求脚本。单卡和四卡共用同一个脚本。

```bash
python scripts/minimax_h3/server/post_t2av.py
```

用返回的任务 ID 查询 `GET /v1/tasks/{task_id}/status`，完成后从 `GET /v1/tasks/{task_id}/result` 下载结果。

## 请求参数与启动配置

- **启动与请求**：启动时设置模型路径、分支、权重／LoRA、算子、卸载、并行、编译和预热；通过 Python、CLI 或 POST 传入 `prompt`、媒体路径、`seed` 和输出路径。
- **输出规格**：JSON 的 `request_defaults` 子字典提供 `num_frames`、`size` 的默认值，请求可覆盖。`size` 为 `[高度, 宽度]`，宽高须为 32 的倍数。普通 `minimax_h3` 生成的帧数向上对齐到 `17*n+5`（如 125 → 141），对齐后须在 22–362 帧之间。输出为 MP4，包含 24 FPS 视频和 32 kHz 立体声音频。
- **随机种子**：`seed` 省略或传 `null` 时使用 42；可指定包含 0 在内的非负整数。
- **结果保存**：CLI 不指定输出路径时跳过保存。服务的 `save_result_path` 建议使用 `./minimax_h3_t2av.mp4` 等相对路径，按服务输出目录解析；省略或传 `null` 时跳过保存，已保存的结果可下载。
