# HY-Motion-1.0 文本生成动作

在单张 NVIDIA A100 上，将文本描述转换为单个人体的三维动作。推理输出为 NPZ 文件，也可以通过 Python pipeline 获取动作张量。矩阵与注意力计算使用 BF16；采样、归一化和几何处理保留原模型的 FP32 路径。

## 准备输入

按[快速入门](../getting_started/quickstart.md)安装 LightX2V，并准备支持 BF16 的 CUDA 环境。已验证的环境为 Python 3.10、PyTorch 2.6.0 / CUDA 12.4、Transformers 4.53.3。启动脚本会设置运行参数；直接使用 Python 时，需要在导入 LightX2V 前设置 `PLATFORM=cuda`、`DTYPE=BF16`。

使用标准 1.0B 动作模型及两个文本编码器：[HY-Motion-1.0](https://huggingface.co/tencent/HY-Motion-1.0), [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B), [CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14)。将下面的 `/models` 替换为本地存储路径，已有下载可以直接复用。

```bash
export MODEL_PATH=/models/HY-Motion-1.0
export QWEN_MODEL_PATH=/models/Qwen3-8B
export CLIP_MODEL_PATH=/models/clip-vit-large-patch14
python - <<'PYCODE'
import os
from huggingface_hub import snapshot_download

snapshot_download("tencent/HY-Motion-1.0", local_dir=os.environ["MODEL_PATH"],
                  allow_patterns=["HY-Motion-1.0/*", "LICENSE*", "NOTICE*"])
files = ["*.json", "*.safetensors", "*.txt", "*.jinja", "LICENSE*", "NOTICE*"]
snapshot_download("Qwen/Qwen3-8B", local_dir=os.environ["QWEN_MODEL_PATH"], allow_patterns=files)
snapshot_download("openai/clip-vit-large-patch14", local_dir=os.environ["CLIP_MODEL_PATH"], allow_patterns=files)
PYCODE
```

五个骨骼文件来自[官方推理资源](https://github.com/Tencent-Hunyuan/HY-Motion-1.0/tree/master/scripts/gradio/static/assets/dump_wooden)，由 Git LFS 存储。下面从固定源码版本下载实际二进制内容，不能使用仅含文本的 LFS 指针文件。

```bash
source_url=https://media.githubusercontent.com/media/Tencent-Hunyuan/HY-Motion-1.0
source_rev=c71ea6c694d8f221c742ff435d9447fa88f91707
asset_path=scripts/gradio/static/assets/dump_wooden
mkdir -p "$MODEL_PATH/assets/dump_wooden"
for name in v_template.bin j_template.bin skinWeights.bin skinIndice.bin kintree.bin; do
  curl --fail --location "$source_url/$source_rev/$asset_path/$name" \
    --output "$MODEL_PATH/assets/dump_wooden/$name"
done
```

准备后的目录结构：

```text
$MODEL_PATH/
  HY-Motion-1.0/config.yml
  HY-Motion-1.0/latest.ckpt
  assets/dump_wooden/{v_template.bin,j_template.bin,skinWeights.bin,skinIndice.bin,kintree.bin}
```

也支持将 `MODEL_PATH` 直接指向同时包含 `config.yml` 和 `latest.ckpt` 的目录。均值、方差直接读取 checkpoint，不需要额外的统计量 NPY。骨骼放在其他位置时，将 `HYMOTION_ASSETS_PATH` 指向包含 `dump_wooden` 的父目录，或在部署配置中设置 `body_model_path`。模型资源不包含在推理代码中。

## 运行

在 LightX2V 仓库根目录执行，沿用上面导出的三个模型路径：

```bash
CUDA_VISIBLE_DEVICES=0 \
PROMPT="A person walks forward and raises both arms." \
SEED=42 SAVE_RESULT_PATH=save_results/hymotion/walk.npz \
bash scripts/hymotion/run_hymotion.sh --num_frames 120
```

默认种子为 42，默认生成 120 帧；原模型会将请求长度截断到 20–360 帧。帧率、步数和 CFG 默认值读取模型配置。需要覆盖采样参数时，可通过 `CONFIG_JSON` 指定含 `infer_steps`、`cfg_scale` 的部署配置；请求默认值放在 `request_defaults` 中。Python 解释器不叫 `python` 时，设置 `PYTHON_BIN`。

## Python 与服务接口

沿用上述模型路径，在启动 Python 前设置运行环境：

```bash
export PLATFORM=cuda DTYPE=BF16
```

```python
import os
from lightx2v import LightX2VPipeline

config = {
    "model_cls": "hymotion", "task": "t2m",
    "model_path": os.environ["MODEL_PATH"],
    "qwen_model_path": os.environ["QWEN_MODEL_PATH"],
    "clip_model_path": os.environ["CLIP_MODEL_PATH"],
}
with LightX2VPipeline(config) as pipe:
    result = pipe.generate(prompt="A person waves with the right hand.", seed=42,
                           num_frames=120, save_result_path="save_results/hymotion/wave.npz")
```

模型接入标准 runner 和请求 Spec，也可通过[统一任务服务](deploy_service.md)提交 `t2m` 请求，使用通用 `/v1/tasks/` 接口获取 `motion` 类型的 NPZ 文件。

## 输出与代码职责

NPZ 包含 `poses`（F × 156，52 个关节的轴角）、`trans`（F × 3）、`betas`、`gender`、`Rh`、`mocap_framerate`、`num_frames`。保留的原生字段还有 `latent_denorm`、`keypoints3d`、`rot6d`、`transl`、`root_rotations_mat`。

`weights/` 声明和加载与 checkpoint 对应的张量容器；`infer/` 显式读取权重，执行文本编码、Transformer 计算和后处理。模型继承 `BaseTransformerModel`，矩阵、归一化、注意力和 RoPE 复用 LightX2V 注册算子。

上游改编代码的 `LICENSE.txt`、`NOTICE` 保留在 `lightx2v/models/networks/hymotion/` 中。
