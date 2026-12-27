# HY-Motion-1.0 文本生成动作

[English](README.md) | [简体中文](README_zh.md)

在单张 NVIDIA、寒武纪 MLU、沐曦（MetaX/Muxi）或昇腾 NPU 上以 BF16 推理，将文本描述转换为人体动作。下面的命令均在 LightX2V 仓库根目录执行。

## 环境与权重

完成 [LightX2V 环境准备](../../docs/ZH_CN/source/getting_started/quickstart.md)。已验证的运行环境为 PyTorch 2.6.0 / CUDA 12.4、Transformers 4.53.3。

动作解码直接使用官方的旋转转换函数。首次准备时下载以下模块。每次启动新的推理终端时，在该终端重新执行最后一行。

```bash
rev=4e426f5a1021cbcf7f375458c37b840ee7225229
src_dir="$HOME/.local/share/lightx2v/hymotion-4e426f5a"
mkdir -p "$src_dir/hymotion/utils"
curl -fL -H 'Accept: application/vnd.github.raw+json' \
  "https://api.github.com/repos/Tencent-Hunyuan/HY-Motion-1.0/contents/hymotion/utils/geometry.py?ref=$rev" \
  -o "$src_dir/hymotion/utils/geometry.py"
export PYTHONPATH="$HOME/.local/share/lightx2v/hymotion-4e426f5a${PYTHONPATH:+:$PYTHONPATH}"
```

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
export MODEL_PATH=weights/hymotion
export QWEN_MODEL_PATH=weights/Qwen3-8B
export CLIP_MODEL_PATH=weights/clip-vit-large-patch14
PROMPT="A person walks forward and raises both arms." \
SEED=42 SAVE_RESULT_PATH=save_results/hymotion/result.npz \
bash scripts/hymotion/run_hymotion.sh --num_frames 120
```

`MODEL_PATH` 也可以直接指向包含 `config.yml` 和 `latest.ckpt` 的目录。需要指定 Python 解释器时设置 `PYTHON_BIN`。
默认种子为 42、帧数为 120；原模型将输出长度截断到 20–360 帧。步数、CFG 和帧率默认值读取模型配置，需要覆盖固定采样参数时设置 `CONFIG_JSON`。

## 输出与批量推理

示例在 `save_results/hymotion` 下写入 `result_000.npz` 和 `result_meta.json`。每个种子对应一份编号 NPZ，包含 `gender`、`Rh`、`trans`（F × 3）、`poses`（F × 156）和 `betas`。单条输入未指定路径时，默认在 `output/gradio` 下用时间戳命名。

导出 FBX 和提示词 TXT 需要安装 `transforms3d` 和 Autodesk FBX Python SDK，并将 `HYMOTION_FBX_TEMPLATE_PATH` 指向绑定骨骼的模板，默认使用 `$MODEL_PATH/assets/wooden_models/boy_Rigging_smplx_tex.fbx`。传入 `--output_format dict` 可跳过 FBX。单条请求在内存中返回 HTML。浏览器需能访问 Three.js 和 WoodenModel 资源。

批量输入支持 TXT（每行 `提示词#帧数#编号`）、JSON（组名映射到同格式的字符串列表）或包含这些文件的目录。不同文件的输出重名时会追加文件序号，同一文件的同一组内编号须唯一。

```bash
INPUT_TEXT_DIR=prompts OUTPUT_DIR=save_results/hymotion bash scripts/hymotion/run_hymotion.sh --disable_rewrite --disable_duration_est --seeds 42 43
```

单条输入默认关闭提示词改写和时长估计。批量输入默认开启二者，可用上例的参数关闭。开启时用 `HYMOTION_PROMPT_HOST` 指定远程服务，或用 `HYMOTION_PROMPT_MODEL_PATH` 指定本地 Text2MotionPrompter 权重，后者需要 bitsandbytes 4 位支持。

## 运行方式

脚本默认使用 `configs/hymotion/hymotion.json`，开启编译。编译或双卡拆分 CFG 可能引入浮点舍入差异。复现单卡未编译结果或使用不支持编译的平台时，将 `CONFIG_JSON` 指向内容为 `{"use_compile": false}` 的文件。下列命令依次展示按块卸载到 CPU、双卡 CFG（引导系数须大于 1）、启动本地服务以及在另一终端提交请求。客户端会轮询任务并打印每个文件的下载链接。

```bash
CONFIG_JSON=configs/hymotion/hymotion_offload.json bash scripts/hymotion/run_hymotion.sh
CUDA_VISIBLE_DEVICES=0,1 bash scripts/hymotion/run_hymotion_t2m_cfg.sh
bash scripts/hymotion/server/start_server.sh
python scripts/hymotion/server/post_t2m.py
```

## 加速平台

使用各厂商提供的 PyTorch 和设备扩展。矩阵乘法和注意力使用 BF16，归一化、积分、CFG 和几何计算使用 FP32。昇腾在生成期间关闭 HF32，退出时恢复原设置。

| 平台 | `PLATFORM` | 启动入口 | 可见设备变量 |
| --- | --- | --- | --- |
| NVIDIA | `cuda`（默认） | `scripts/hymotion/run_hymotion.sh` | `CUDA_VISIBLE_DEVICES` |
| 寒武纪 MLU590 | `cambricon_mlu` | `scripts/platforms/mlu/run_hymotion.sh` | `MLU_VISIBLE_DEVICES` |
| 沐曦 C500 | `metax_cuda` | `scripts/platforms/metax/run_hymotion.sh` | `MACA_VISIBLE_DEVICES` / `CUDA_VISIBLE_DEVICES` |
| 昇腾 | `ascend_npu` | `scripts/platforms/ascend_npu/run_hymotion.sh` | `ASCEND_RT_VISIBLE_DEVICES` |

### 可选的单卡图重放

使用源码仓库、对应平台的运行环境及上述权重路径。原默认配置保持不变。连续处理单种子、启用 CFG 的请求时，可选用 `configs/hymotion/hymotion_graph.json`。在运行推理的源码目录和环境中，仅需为当前设备编译一次对应内核。

| 设备 | 编译方式 | 图捕获范围 |
| --- | --- | --- |
| 寒武纪 MLU590 | 使用 cncc 和 CNRT 执行 `bash scripts/hymotion/build_rope.sh mlu` | MLUGraph 捕获一次 Transformer 推理，含条件编码及输出投影 |
| 沐曦 C500 | 使用 mxcc 和 MACA 执行 `bash scripts/hymotion/build_rope.sh metax` | MACA 的 CUDAGraph 捕获 27 个 Transformer 块 |
| 昇腾 910B2C | 默认使用 torch_npu。可选加载 CANN 环境后运行 `bash scripts/platforms/ascend_npu/build_hymotion.sh`，为 360 个动作位置和 128 个文本位置启用融合注意力、Q/K 归一化与旋转、自适应归一化和门控残差 | NPUGraph 捕获 27 个块及输出投影 |

```bash
# device 取 mlu、metax 或 ascend_npu
device=ascend_npu
CONFIG_JSON=configs/hymotion/hymotion_graph.json bash scripts/platforms/$device/run_hymotion.sh --num_frames 120
```

首次满足条件时预热并建图。后续逐步更新输入及联合注意力掩码。交错旋转使用 FP32 计算并返回 BF16。CFG 和 Euler 积分保留在图外。请使用单流串行推理、权重常驻模式，不能同时启用编译、CPU 卸载或并行。输入形状或精度变化、切换执行流时，使用普通推理。

MLU590 的编译命令同时构建九帧四元数平滑内核。该内核在图外以 FP32 计算 22 个关节的 Markley 加权平均。主特征值间距过小、求解未收敛或未编译内核时，沿用 CPU 实现。设置 `HYMOTION_MLU_SMOOTH=0` 可单独关闭此优化。

[Tencent-Hunyuan/HY-Motion-1.0](https://github.com/Tencent-Hunyuan/HY-Motion-1.0) · [模型许可证](../../lightx2v/models/networks/hymotion/LICENSE.txt)
