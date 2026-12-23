# HY-Motion-1.0 文本生成动作

[English](README.md) | [简体中文](README_zh.md)

在单张 NVIDIA、寒武纪 MLU、沐曦（MetaX/Muxi）或昇腾 NPU 上以 BF16 推理，将文本描述转换为人体动作。下面的命令均在 LightX2V 仓库根目录执行。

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

## 其他加速平台

使用对应厂商的 PyTorch 和设备扩展环境，保留厂商提供的 torch、torchvision，
按上述方式准备 LightX2V 依赖及 `transformers==4.53.3`。
源码安装可使用 `pip install --no-deps -e .`，FBX 所需额外依赖为 `transforms3d` 和可选 Python FBX SDK。

| 平台 | `PLATFORM` | 启动入口 | 可见设备变量 |
| --- | --- | --- | --- |
| NVIDIA | `cuda`（默认） | `scripts/hymotion/run_hymotion.sh` | `CUDA_VISIBLE_DEVICES` |
| 寒武纪 MLU590 | `cambricon_mlu` | `scripts/platforms/mlu/run_hymotion.sh` | `MLU_VISIBLE_DEVICES` |
| 沐曦 C500 | `metax_cuda` | `scripts/platforms/metax/run_hymotion.sh` | `MACA_VISIBLE_DEVICES` / `CUDA_VISIBLE_DEVICES` |
| 昇腾 | `ascend_npu` | `scripts/platforms/ascend_npu/run_hymotion.sh` | `ASCEND_RT_VISIBLE_DEVICES` |

例如在上述推理命令中添加 `PLATFORM=cambricon_mlu MLU_VISIBLE_DEVICES=0`。
三个平台入口都调用同一个模型启动脚本，沿用当前 runner、权重加载、批量输入、
显式 seed 列表和 NPZ/HTML/可选 FBX 导出，不需要平台专用模型配置。
保留权重配置的 `random_generator_on_gpu: false`，即在 CPU 上使用 seed 42
生成初始噪声，再传到目标设备。矩阵和注意力计算使用 BF16，归一化、积分、
CFG 及几何运算保持 FP32；NPU 每次生成时额外关闭 HF32，并在返回或异常后恢复调用前设置。

可选本地提示词改写器沿用上游 bitsandbytes 4-bit 加载，其设备支持独立于动作模型。
若厂商环境不支持该加载方式，使用 `HYMOTION_PROMPT_HOST` 连接改写服务，
或在批量推理时传入 `--disable_rewrite --disable_duration_est`。
单条 prompt 默认关闭改写和时长估计。

## 输出

默认输出为 `save_results/hymotion/result.npz`，包含 `poses`（F × 156 轴角）、`trans`（F × 3）、`mocap_framerate`、`num_frames` 和原生动作张量。

应用集成参考共用的 [Python API 指南](../../docs/ZH_CN/source/getting_started/python_api.md)。
原模型：[Tencent-Hunyuan/HY-Motion-1.0](https://github.com/Tencent-Hunyuan/HY-Motion-1.0)；许可见[模型许可证](../../lightx2v/models/networks/hymotion/LICENSE.txt)。
