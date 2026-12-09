# HY-Motion-1.0 文本生成动作

[English](README.md) | [简体中文](README_zh.md)

在单张 NVIDIA A100 上以 BF16 推理，将文本描述转换为人体动作。下面的命令均在 LightX2V 仓库根目录执行。

## 环境与权重

完成 [LightX2V 环境准备](../../docs/ZH_CN/source/getting_started/quickstart.md)。已验证的运行环境为 PyTorch 2.6.0 / CUDA 12.4、Transformers 4.53.3。
准备以下本地模型目录，已有下载可以复用：

| 权重 | 本地目录 / 必需文件 |
| --- | --- |
| [HY-Motion-1.0](https://huggingface.co/tencent/HY-Motion-1.0) | `weights/hymotion/HY-Motion-1.0/{config.yml,latest.ckpt}` |
| [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | `weights/Qwen3-8B` |
| [CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14) | `weights/clip-vit-large-patch14` |

从[官方资源](https://github.com/Tencent-Hunyuan/HY-Motion-1.0/tree/master/scripts/gradio/static/assets/dump_wooden)取得五个骨骼文件。以下命令从固定版本下载实际的 Git LFS 二进制内容：

```bash
asset_dir=weights/hymotion/assets/dump_wooden
source_url=https://media.githubusercontent.com/media/Tencent-Hunyuan/HY-Motion-1.0
source_rev=c71ea6c694d8f221c742ff435d9447fa88f91707
mkdir -p "$asset_dir"
for name in v_template.bin j_template.bin skinWeights.bin skinIndice.bin kintree.bin; do
  curl --fail --location "$source_url/$source_rev/scripts/gradio/static/assets/dump_wooden/$name" \
    --output "$asset_dir/$name"
done
```

复用已有骨骼时，将 `HYMOTION_ASSETS_PATH` 指向包含 `dump_wooden` 的父目录。均值和方差直接读取 checkpoint。

## 推理

```bash
MODEL_PATH=weights/hymotion \
QWEN_MODEL_PATH=weights/Qwen3-8B \
CLIP_MODEL_PATH=weights/clip-vit-large-patch14 \
PROMPT="A person walks forward and raises both arms." \
SEED=42 SAVE_RESULT_PATH=save_results/hymotion/result.npz \
bash scripts/hymotion/run_hymotion.sh --num_frames 120
```

`MODEL_PATH` 也可以直接指向包含 `config.yml` 和 `latest.ckpt` 的目录。需要指定 Python 解释器时设置 `PYTHON_BIN`。
默认种子为 42、帧数为 120；原模型将输出长度截断到 20–360 帧。步数、CFG 和帧率默认值读取模型配置，需要覆盖固定采样参数时设置 `CONFIG_JSON`。

## 输出

默认输出为 `save_results/hymotion/result.npz`，包含 `poses`（F × 156 轴角）、`trans`（F × 3）、`mocap_framerate`、`num_frames` 和原生动作张量。

应用集成参考共用的 [Python API 指南](../../docs/ZH_CN/source/getting_started/python_api.md)。
原模型：[Tencent-Hunyuan/HY-Motion-1.0](https://github.com/Tencent-Hunyuan/HY-Motion-1.0)；许可见[模型许可证](../../lightx2v/models/networks/hymotion/LICENSE.txt)。
