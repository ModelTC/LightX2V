# VGGT-1B 三维重建

[English](README.md) | [简体中文](README_zh.md)

VGGT-1B 根据同一场景的图片预测相机参数、深度和三维点图。本实现复用 LightX2V 的 Runner 和注册算子，为 NVIDIA、MLU、MetaX、Ascend 提供统一的推理入口，由平台层选择设备对应的计算实现。

以下命令均在 LightX2V 仓库根目录执行。

## 环境与权重

先完成 [LightX2V 环境安装](../../docs/ZH_CN/source/getting_started/quickstart.md)。VGGT 使用 BF16 推理和 PyTorch SDPA，需要支持 BF16 的设备及配套的 PyTorch、torchvision 环境：

| 平台 | 运行环境要求 |
| --- | --- |
| NVIDIA | 与 CUDA 匹配的 PyTorch、torchvision |
| MLU | Neuware、配套 PyTorch/torchvision 和 `torch_mlu` |
| MetaX | MACA 及配套的 PyTorch、torchvision |
| Ascend | CANN、配套 PyTorch/torchvision 和 `torch_npu` |

国产平台使用与厂商驱动、SDK 匹配的 PyTorch 发行版，并按仓库环境文档安装 LightX2V 通用依赖。

下载官方 [VGGT-1B 权重](https://huggingface.co/facebook/VGGT-1B)：

```bash
hf download facebook/VGGT-1B --include model.pt --local-dir weights/vggt
```

加载器需要 `model.pt`。`MODEL_PATH` 指向包含该文件的目录，默认是 `weights/vggt`：

```text
weights/vggt/
└── model.pt
```

## 推理

`INPUT_PATH` 支持单张图片或图片目录。进行多视图重建时，使用同一场景中有重叠区域的图片。目录内按文件名排序读取 JPG、JPEG、PNG、WEBP 图片，并补齐为正方形、缩放至 518 × 518。无需提供相机参数或真值文件。

设置权重、输入和输出路径：

```bash
export MODEL_PATH="$PWD/weights/vggt"
export INPUT_PATH="/path/to/images"
export SAVE_RESULT_PATH="$PWD/save_results/vggt/reconstruction.npz"
```

根据平台选择对应命令：

```bash
# NVIDIA
CUDA_VISIBLE_DEVICES=0 bash scripts/vggt/run_vggt.sh

# MLU
MLU_VISIBLE_DEVICES=0 bash scripts/platforms/mlu/run_vggt.sh

# MetaX
CUDA_VISIBLE_DEVICES=0 MACA_VISIBLE_DEVICES=0 bash scripts/platforms/metax/run_vggt.sh

# Ascend
ASCEND_RT_VISIBLE_DEVICES=0 bash scripts/platforms/ascend_npu/run_vggt.sh
```

各启动脚本会选择对应的平台及配置：

| 平台 | 默认配置 |
| --- | --- |
| NVIDIA | `configs/vggt/vggt_recon_bf16.json` |
| MLU | `configs/platforms/mlu/vggt_recon_bf16.json` |
| MetaX | `configs/platforms/metax/vggt_recon_bf16.json` |
| Ascend | `configs/platforms/ascend_npu/vggt_recon_bf16.json` |

启动脚本支持以下环境变量：

| 变量 | 含义 |
| --- | --- |
| `MODEL_PATH` | 包含 `model.pt` 的权重目录 |
| `INPUT_PATH` | 输入图片或图片目录，必填 |
| `SAVE_RESULT_PATH` | 输出 NPZ 文件路径 |
| `CONFIG_JSON` | 覆盖默认配置文件路径 |
| `SEED` | 本次请求的随机种子，默认 42 |

JSON 中的 `preprocess_workers` 控制图片加载线程数；输入、输出和种子作为本次请求的参数，由启动脚本传入。

未设置 `SAVE_RESULT_PATH` 时，NVIDIA、MLU、MetaX 默认保存到 `save_results/vggt/reconstruction.npz`，Ascend 默认保存到 `../outputs/vggt/reconstruction.npz`。这两个路径均相对仓库根目录。

## HTTP 服务

服务复用 LightX2V 的任务队列、推理 Worker 和 Runner。环境安装时一并安装仓库声明的服务依赖。

启动服务，然后在另一终端提交请求：

```bash
MODEL_PATH="$PWD/weights/vggt" CUDA_VISIBLE_DEVICES=0 \
  bash scripts/vggt/server/start_server.sh
```

```bash
python scripts/vggt/server/post_reconstruction.py \
  --url http://localhost:8000 \
  --input_path /path/on/server/to/images \
  --save_result_path vggt/reconstruction.npz \
  --seed 42
```

启动脚本支持 `MODEL_PATH`、`CONFIG_JSON`、`PLATFORM`、`HOST`、`PORT`，默认使用 CUDA，监听 `0.0.0.0:8000`。其他平台设置对应的 `PLATFORM`、设备可见性变量，以及上表中的 `CONFIG_JSON`。

`input_path` 必须是服务器可访问的路径。JSON 接口也接受按顺序排列的服务器图片文件列表。输入目录时，与命令行推理一样按文件名排序。

| 方法 | 接口 | 用途 |
| --- | --- | --- |
| POST | `/v1/tasks/reconstruction/` | 提交请求，返回任务 ID |
| GET | `/v1/tasks/{task_id}/status` | 查询任务状态和错误信息 |
| GET | `/v1/tasks/{task_id}/result` | 下载已完成任务的 NPZ 文件 |

任务状态变为 `completed` 后下载结果：

```bash
TASK_ID="task-id-returned-by-the-server"
curl "http://localhost:8000/v1/tasks/${TASK_ID}/status"
curl --fail "http://localhost:8000/v1/tasks/${TASK_ID}/result" -o reconstruction.npz
```

相对输出路径保存在服务管理的输出目录下，默认为 `save_results/server_cache/outputs`。每次请求使用不同的输出路径，可以保留之前的结果。输出文件名使用 `.npz` 后缀；没有后缀时自动补齐。与其他任务接口一致，省略 `save_result_path` 或设为 `null` 时只运行推理，不保存可下载文件。NPZ 字段与命令行推理相同。

## 输出结果

NPZ 文件包含以下数组。`S` 表示输入图片数量，`H = W = 518`。

| 字段 | 形状 | 含义 |
| --- | --- | --- |
| `pose_enc` | `[1, S, 9]` | 平移、四元数和视场角 |
| `extrinsics` | `[1, S, 3, 4]` | 世界坐标到相机坐标的外参 |
| `intrinsics` | `[1, S, 3, 3]` | 对应缩放后图片的相机内参 |
| `depth` | `[1, S, H, W, 1]` | 深度图 |
| `world_points` | `[1, S, H, W, 3]` | 世界坐标系下的三维点图 |
| `depth_conf`、`world_points_conf` | `[1, S, H, W]` | 预测置信度 |
| `original_coords` | `[S, 6]` | 原图内容在缩放后图片中的边界框，以及原图宽、高 |

使用 NumPy 读取结果：

```python
import numpy as np

with np.load("save_results/vggt/reconstruction.npz") as result:
    depth = result["depth"][0]
    points = result["world_points"][0]
    cameras = result["extrinsics"][0]
    print(depth.shape, points.shape, cameras.shape)
```

上游项目：[facebookresearch/vggt](https://github.com/facebookresearch/vggt)。许可证见 [VGGT License](../../lightx2v/models/networks/vggt/LICENSE.txt)。
