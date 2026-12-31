# LongCat-Video-Avatar 1.6

[English](README.md)

`longcat_video_avatar` 使用 `s2v` 任务生成单人或双人说话视频，默认每段 93 帧、25 fps。

## 准备

将两份权重放在同一父目录下。`model_path` 指向 `LongCat-Video-Avatar-1.6`。同级的 `LongCat-Video` 提供 `text_encoder/`、`tokenizer/` 和 `vae/`。[Avatar 权重](https://huggingface.co/meituan-longcat/LongCat-Video-Avatar-1.6) · [共享权重](https://huggingface.co/meituan-longcat/LongCat-Video)

H800 示例使用 BF16、FlashAttention 3 和 FFmpeg。在仓库根目录运行 `pip install -e '.[longcat-avatar]'` 安装音频依赖，并在所用 Bash 脚本顶部设置 `lightx2v_path`、`model_path` 和 `CUDA_VISIBLE_DEVICES`。

[H800 四卡配置](../../configs/longcat_video_avatar/h800/s2v_bf16_sp4.json) 通过 `parallel.seq_p_nvlink` 启用 Ulysses 直写，使用 Triton 和 PyTorch CUDA 对称显存，要求同机各卡支持显存互访。

[RTX 4090D 配置](../../configs/longcat_video_avatar/4090/s2v_bf16_4090d.json) 使用 8 张卡和 FlashAttention 2。填写 VAE、T5 和 tokenizer 路径，把四卡脚本的 `CUDA_VISIBLE_DEVICES` 和 `--nproc_per_node` 同步改为八卡，并将 `--config_json` 指向该文件。

开启 `audio_vocal_separation` 时需要 `onnxruntime-gpu` 的 CUDA provider。请选择与 PyTorch 的 CUDA 和 cuDNN 版本匹配的包。升级装有 CPU 版 `onnxruntime` 的旧环境时，先卸载 CPU 版，再安装上述依赖。

## HTTP 服务

启动服务（四卡用 [start_server_sp4.sh](server/start_server_sp4.sh)）。

```bash
bash scripts/longcat_video_avatar/server/start_server.sh
```

在另一终端发送单人请求（双人用 [post_s2v_multi.py](server/post_s2v_multi.py)）。

```bash
python scripts/longcat_video_avatar/server/post_s2v_single.py
```

## 命令行推理

从仓库根目录选择一个示例运行。

```bash
# 单人
bash scripts/longcat_video_avatar/run_longcat_video_avatar_single.sh
# 双人同框
bash scripts/longcat_video_avatar/run_longcat_video_avatar_multi.sh
# 四卡 Ulysses 序列并行
bash scripts/longcat_video_avatar/run_longcat_video_avatar_s2v_sp4.sh
```

## 共用参数

同一个参数在命令行中写作 `--num_segments 2`，在 HTTP 请求中写作 `"num_segments": 2`。

| 需求 | 参数 |
| --- | --- |
| 单人说话 | 提供提示词和一路音频。示例默认带参考图，省略 `image_path` 即可只用提示词和音频生成。 |
| 双人说话 | 提供一张合照，按默认的左、右人物顺序将两条音轨传入 `audio_path` 数组。`audio_type` 默认为 `para`，同时播放至较短音轨结束。`add` 按顺序播放。 |
| 续写 | 三种输入均可将 `num_segments` 设为 2。后续每段复用前段末尾 13 帧，默认两段共 173 帧（6.92 秒）。 |
| 按档位选尺寸 | `resolution` 可选 `480p`（默认）或 `720p`。有图时选档内最接近参考图宽高比的尺寸。无图时分别输出 832 × 480 或 1280 × 768（宽 × 高）。 |
| 指定高宽 | `--size 512 768` 或 HTTP 的 `"size": [512, 768]` 表示高 512、宽 768。高须能被 16 × 网格行数整除，宽须能被 16 × 网格列数整除。八卡时，高、宽分别按 32、64 对齐。 |

尺寸优先级为请求中的 `size`、请求中的 `resolution`、部署配置中的 `request_defaults`。[单卡配置](../../configs/longcat_video_avatar/h800/s2v_bf16.json) · [四卡配置](../../configs/longcat_video_avatar/h800/s2v_bf16_sp4.json)

## NAG 字幕抑制

如果生成的视频出现异常字幕，可尝试开启 NAG 重新生成。

在 `--config_json` 指定的文件顶层设置 `"enable_nag": true`，允许请求使用 NAG。`enable_nag` 与 `warmup` 不能同时开启。

**每次请求默认不使用 NAG。** 需要抑制字幕时，在 HTTP 请求中传入 `"use_nag": true`，或在 CLI 命令中添加 `--use_nag`。

使用单张 H800 时，可将 `--config_json` 指向 [NAG 示例配置](../../configs/longcat_video_avatar/h800/s2v_bf16_nag.json)。该文件已包含以下 LongCat-Video-Avatar 1.6 推荐参数。

```json
{
  "enable_nag": true,
  "nag": {
    "scale": 16,
    "tau": 3.5,
    "alpha": 0.65,
    "sigma_end": 0.9,
    "negative_prompt": {
      "single": "White Chinese subtitles appear at the bottom of the screen.",
      "multi": "Two people talking to each other. White Chinese subtitles appear at the bottom of the screen."
    }
  }
}
```

开启 NAG 后，`nag` 中未指定的参数使用默认值。

| `nag` 参数 | 默认值 | 取值范围 | 含义 |
| --- | --- | --- | --- |
| `scale` | 5 | `> 1` | 引导强度。 |
| `tau` | 2.5 | `>= 0` | 混合前，引导输出的幅度最多为原始输出的 `tau` 倍。 |
| `alpha` | 0.25 | `(0, 1]` | 引导输出在混合结果中的权重。 |
| `sigma_end` | 0 | `[0, 1]` | 噪声水平低于该值时停止引导。设为 0 时，所有去噪步骤都使用 NAG。 |

### 负向提示词

按音轨数分别设置负向提示词时，请在 `nag.negative_prompt` 中同时填写 `single` 和 `multi`。LongCat 根据 `audio_path` 中的路径数选择提示词。

- 一条路径使用 `single`。
- 两条路径使用 `multi`，即使两条音轨依次播放（`"audio_type": "add"`）。

如果单、双音轨共用同一条负向提示词，可直接将 `nag.negative_prompt` 设为字符串，例如 `"Subtitles."`。

省略 `nag.negative_prompt` 或将其设为 `null` 时，单、双音轨均使用默认提示词 `"Subtitles appear at the bottom of the screen."`。
