# HY-Motion-1.0 文本生成动作

[English](README.md) | [简体中文](README_zh.md)

输入英文动作描述，生成 30 FPS 的人体动作。默认单卡推理，支持批量生成和 FBX 导出。以下命令均在 LightX2V 根目录执行。

## 环境与权重

按[快速入门](../../docs/ZH_CN/source/getting_started/quickstart.md)配置环境。A100 可使用 PyTorch 2.6.0、CUDA 12.4 和 Transformers 4.53.3。按下表放置权重。

| 权重 | 本地路径 |
| --- | --- |
| [HY-Motion-1.0](https://huggingface.co/tencent/HY-Motion-1.0) | `weights/hymotion/HY-Motion-1.0/{config.yml,latest.ckpt}` |
| [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | `weights/hymotion/Qwen3-8B` |
| [CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14) | `weights/hymotion/clip-vit-large-patch14` |

已有权重可分别用 `MODEL_PATH`、`QWEN_MODEL_PATH`、`CLIP_MODEL_PATH` 指定。`MODEL_PATH` 默认为 `weights/hymotion`。

首次使用时下载官方旋转转换模块和骨骼文件。已有骨骼时，将 `HYMOTION_ASSETS_PATH` 指向 `dump_wooden` 的父目录。

```bash
src="$HOME/.local/share/lightx2v/hymotion-4e426f5a"
assets="${MODEL_PATH:-weights/hymotion}/assets/dump_wooden"
mkdir -p "$src/hymotion/utils" "$assets"
repo=Tencent-Hunyuan/HY-Motion-1.0
curl -fL -H 'Accept: application/vnd.github.raw+json' \
  "https://api.github.com/repos/$repo/contents/hymotion/utils/geometry.py?ref=4e426f5a1021cbcf7f375458c37b840ee7225229" \
  -o "$src/hymotion/utils/geometry.py"
rev=c71ea6c694d8f221c742ff435d9447fa88f91707
for name in v_template.bin j_template.bin skinWeights.bin skinIndice.bin kintree.bin; do
  curl -fL "https://media.githubusercontent.com/media/$repo/$rev/scripts/gradio/static/assets/dump_wooden/$name" \
    -o "$assets/$name"
done
```

## 单条推理

每次打开推理终端时先设置 `PYTHONPATH`。以下示例只生成动作数据和元数据，无需 FBX SDK。

```bash
export PYTHONPATH="$HOME/.local/share/lightx2v/hymotion-4e426f5a${PYTHONPATH:+:$PYTHONPATH}"
PROMPT="A person walks forward and raises both arms." \
SEED=42 SAVE_RESULT_PATH=save_results/hymotion/walk.npz \
bash scripts/hymotion/run_hymotion.sh --num_frames 120 --output_format dict
```

在 `save_results/hymotion/` 查看 `walk_000.npz` 和 `walk_meta.json`。NPZ 包含 `gender`、`Rh`、`trans`、`poses` 和 `betas`。默认 120 帧，输出限制为 20–360 帧。`--duration` 按秒指定时长，优先于 `--num_frames`。

### 导出 FBX

安装 Autodesk FBX Python SDK 和 `transforms3d`。从[官方资源](https://github.com/Tencent-Hunyuan/HY-Motion-1.0/tree/master/assets/wooden_models)下载模板和配套纹理，放入 `weights/hymotion/assets/wooden_models/`。也可用 `HYMOTION_FBX_TEMPLATE_PATH` 指定模板文件。

```bash
PROMPT="A person turns around." SAVE_RESULT_PATH=save_results/hymotion/turn.fbx \
bash scripts/hymotion/run_hymotion.sh --output_format fbx
```

默认格式 `fbx` 额外写入 `turn_000.fbx` 和 `turn_000.txt`。若无法导入 `fbx` 或找不到模板 `boy_Rigging_smplx_tex.fbx`，仍会保存 NPZ 和元数据。

## 批量推理

TXT 每行填写 `提示词#帧数#数字编号`。也可传入 JSON 文件或目录。JSON 按组名组织，如 `{"demo": ["A person jumps.#90#1"]}`。同一文件的组内编号须唯一。

```bash
mkdir -p save_results/hymotion
printf '%s\n' 'A person walks forward.#120#1' 'A person jumps.#90#2' > save_results/hymotion/prompts.txt
INPUT_TEXT_DIR=save_results/hymotion/prompts.txt OUTPUT_DIR=save_results/hymotion/batch \
bash scripts/hymotion/run_hymotion.sh --seeds 42 43 --disable_rewrite --disable_duration_est --output_format dict
```

每个种子生成一份动作。首条输入生成 `00000001_000.npz` 和 `00000001_001.npz`。批量结果和摘要保存在输出目录。

### 本地提示词改写与时长估计

单条输入默认关闭这两项功能，批量输入默认开启。使用前安装支持 4 位量化的 bitsandbytes，并将 [Text2MotionPrompter](https://huggingface.co/Text2MotionPrompter/Text2MotionPrompter) 放入 `weights/hymotion/Text2MotionPrompter`。已有权重可用 `HYMOTION_PROMPT_MODEL_PATH` 指定目录。

```bash
INPUT_TEXT_DIR=save_results/hymotion/prompts.txt OUTPUT_DIR=save_results/hymotion/rewrite \
bash scripts/hymotion/run_hymotion.sh --seeds 42 --output_format dict
```

## 编译与 CPU 卸载

[默认配置](../../configs/hymotion/hymotion.json)启用编译。要关闭编译，将 `CONFIG_JSON` 指向内容为 `{"use_compile": false}` 的文件。显存不足时可按 Transformer 块卸载到 CPU。

```bash
CONFIG_JSON=configs/hymotion/hymotion_offload.json bash scripts/hymotion/run_hymotion.sh
```

## 其他平台

使用厂商 PyTorch 环境，将单卡命令中的脚本换为 `scripts/platforms/<device>/run_hymotion.sh`。`device` 取 `mlu`、`metax` 或 `ascend_npu`。

可选图重放仅支持单卡、单流、单种子 CFG 推理。MLU 和 MetaX 先执行 `bash scripts/hymotion/build_rope.sh mlu` 或 `bash scripts/hymotion/build_rope.sh metax`。图重放时关闭编译和 CPU 卸载。

```bash
PROMPT="A person walks forward." CONFIG_JSON=configs/hymotion/hymotion_graph.json \
bash scripts/platforms/ascend_npu/run_hymotion.sh --num_frames 120
```

MLU590 可设置 `HYMOTION_MLU_SMOOTH=0` 关闭加速平滑。昇腾 910B2C 可加载 CANN 后运行 `bash scripts/platforms/ascend_npu/build_hymotion.sh` 编译融合算子。

[HY-Motion-1.0](https://github.com/Tencent-Hunyuan/HY-Motion-1.0) · [模型许可证](../../lightx2v/models/networks/hymotion/LICENSE.txt)
