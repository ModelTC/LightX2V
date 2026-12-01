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

`INPUT_PATH` 支持单张图片或图片目录。进行多视图重建时，使用同一场景中有重叠区域的图片。目录内按文件名排序读取 JPG、JPEG、PNG、WEBP 图片，默认采用官方 demo 的预处理：宽度缩放为 518，高度调整为 14 的倍数，超过 518 时居中裁剪；不同尺寸图片混合输入时用白色补齐。`--preprocess_mode pad` 使用官方正方形补齐模式，`square` 使用其独立的居中补齐辅助函数。无需提供相机参数或真值文件。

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

各启动脚本选择对应的设备后端。VGGT 的默认值定义在代码中，不接受配置文件。

| 平台 | `PLATFORM` | 设备可见性变量 |
| --- | --- | --- |
| NVIDIA | `cuda` | `CUDA_VISIBLE_DEVICES` |
| MLU | `cambricon_mlu` | `MLU_VISIBLE_DEVICES` |
| MetaX | `metax_cuda` | `CUDA_VISIBLE_DEVICES`、`MACA_VISIBLE_DEVICES` |
| Ascend | `ascend_npu` | `ASCEND_RT_VISIBLE_DEVICES` |

启动脚本支持以下环境变量：

| 变量 | 含义 |
| --- | --- |
| `MODEL_PATH` | 包含 `model.pt` 的权重目录 |
| `INPUT_PATH` | 输入图片或图片目录，必填 |
| `SAVE_RESULT_PATH` | 输出 NPZ 文件或 GLB 场景路径 |
| `SEED` | 本次请求的随机种子，默认 42 |

图片加载在 Runner 中固定使用 8 个线程；输入、输出和种子作为本次请求的参数，由启动脚本传入。

未设置 `SAVE_RESULT_PATH` 时，NVIDIA、MLU、MetaX 默认保存到 `save_results/vggt/reconstruction.npz`，Ascend 默认保存到 `../outputs/vggt/reconstruction.npz`。这两个路径均相对仓库根目录。

## 场景导出

将输出路径设为 `.glb`，即可导出带相机的彩色点云场景：

```bash
pip install trimesh matplotlib
SAVE_RESULT_PATH="$PWD/save_results/vggt/scene.glb" \
  CUDA_VISIBLE_DEVICES=0 bash scripts/vggt/run_vggt.sh \
  --prediction_mode "Depthmap and Camera Branch" --conf_thres 50 --mask_black_bg
```

导出过程沿用 VGGT 原版可视化处理：输入图片着色、按置信度百分位筛选、可选的背景与帧筛选、相机绘制，以及按第一台相机对齐场景。这些操作作用于 GLB 场景；NPZ 中的稠密预测保持未筛选状态。

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--prediction_mode` | `Depthmap and Camera Branch` | 与官方 GUI 一致：`Pointmap Branch` 或 `Depthmap and Camera Branch` |
| `--preprocess_mode` | `crop` | 官方 `crop`/`pad` 预处理，或其独立的 `square` 辅助函数 |
| `--query_points` | 未设置 | JSON `[N,2]` 或 `[B,N,2]` 查询点，坐标对应预处理后的第一帧像素 |
| `--conf_thres` | `50` | 去除低置信度点的百分比，取值 0–100 |
| `--filter_by_frames` | `all` | 所有帧、从 0 开始的帧编号，或 `编号:文件名` |
| `--mask_black_bg`、`--mask_white_bg` | 关闭 | 去除图片中的黑色、白色像素 |
| `--show_cam` / `--no-show_cam` | 开启 | 显示或隐藏相机模型 |
| `--mask_sky` | 关闭 | 使用原版可选天空分割模型去除天空 |

使用天空过滤时，显式准备其可选依赖和权重：

```bash
pip install onnxruntime
hf download JianyuanWang/skyseg skyseg.onnx --local-dir weights/skyseg
SAVE_RESULT_PATH="$PWD/save_results/vggt/scene.glb" \
  CUDA_VISIBLE_DEVICES=0 bash scripts/vggt/run_vggt.sh \
  --mask_sky --skyseg_model_path weights/skyseg/skyseg.onnx
```

`--skyseg_model_path` 是启动参数，在 CPU 上一次性加载天空模型；请求通过 `--mask_sky` 选择是否过滤天空，并复用同一会话。推理过程中不会自动下载权重。NPZ 输出沿用现有推理依赖，GLB 输出额外需要 `trimesh` 和 `matplotlib`。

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

启动脚本支持 `MODEL_PATH`、`PLATFORM`、`HOST`、`PORT`，默认使用 CUDA，监听 `0.0.0.0:8000`。其他平台按照上表设置 `PLATFORM` 和设备可见性变量。

`input_path` 必须是服务器可访问的路径。JSON 接口也接受按顺序排列的服务器图片文件列表。输入目录时，与命令行推理一样按文件名排序。

| 方法 | 接口 | 用途 |
| --- | --- | --- |
| POST | `/v1/tasks/` | 提交请求，返回任务 ID |
| GET | `/v1/tasks/{task_id}/status` | 查询任务状态和错误信息 |
| GET | `/v1/tasks/{task_id}/result` | 下载已完成任务的 NPZ 文件或 GLB 场景 |

任务状态变为 `completed` 后下载结果：

```bash
TASK_ID="task-id-returned-by-the-server"
curl "http://localhost:8000/v1/tasks/${TASK_ID}/status"
curl --fail "http://localhost:8000/v1/tasks/${TASK_ID}/result" -o reconstruction.npz
```

相对输出路径保存在服务管理的输出目录下，默认为 `save_results/server_cache/outputs`。每次请求使用不同的输出路径，可以保留之前的结果。输出文件名支持 `.npz` 或 `.glb`；没有后缀时自动补齐 `.npz`。省略 `save_result_path` 或设为 `null` 时，公共 HTTP Worker 会在本次请求的独立目录中保存可下载的 NPZ。NPZ 字段与官方 `demo_gradio.run_model` 返回一致，命令行推理使用相同格式。

VGGT 复用统一的 `POST /v1/tasks/` 接口和文件输出机制。CLI 与 HTTP 参数从同一份模型请求定义生成。导出 GLB 时使用 `--save_result_path vggt/scene.glb`；客户端和 JSON 接口支持上表中的场景导出参数，字段名与默认值相同。

如需在 HTTP 服务中启用天空过滤，使用 `bash scripts/vggt/server/start_server.sh --skyseg_model_path weights/skyseg/skyseg.onnx` 启动服务，再通过 `--mask_sky` 提交请求。天空模型路径在启动时固定，请求中不能传入该路径。

## 输出结果

`.glb` 产物包含筛选后的彩色点云和可选的相机模型。`.npz` 文件包含以下数组。`S` 表示输入图片数量，`H`、`W` 为预处理后的尺寸。NPZ 按官方 demo 移除批次维度，使用单数相机字段，并将 `pose_enc_list` 保存为 `None`；模型接口本身保留原版 `[B,S,...]` 张量及完整的相机迭代列表。默认深度 GLB 分支使用 `world_points_from_depth`，`world_points` 则保留直接预测的点图。

| 字段 | 形状 | 含义 |
| --- | --- | --- |
| `pose_enc` | `[S, 9]` | 平移、四元数和视场角 |
| `extrinsic` | `[S, 3, 4]` | 世界坐标到相机坐标的外参 |
| `intrinsic` | `[S, 3, 3]` | 对应缩放后图片的相机内参 |
| `depth` | `[S, H, W, 1]` | 深度图 |
| `world_points` | `[S, H, W, 3]` | 世界坐标系下的三维点图 |
| `world_points_from_depth` | `[S, H, W, 3]` | 根据预测相机参数，将深度反投影到世界坐标系的点图 |
| `images` | `[S, 3, H, W]` | 取值为 [0, 1] 的预处理 RGB 图片，用于点云着色 |
| `depth_conf`、`world_points_conf` | `[S, H, W]` | 预测置信度 |
| `pose_enc_list` | 标量 `None` | 官方 demo 的占位项；完整相机迭代结果通过模型接口获取 |
| `track` | `[S, N, 2]` | 提供查询点时返回的像素轨迹 |
| `vis`、`conf` | `[S, N]` | 提供查询点时返回的可见性和跟踪置信度 |

点跟踪时，在启动脚本或客户端命令后添加 `--query_points '[[128,128],[258,258]]'`。坐标对应预处理后的第一帧；跟踪沿用原版四次细化过程和 checkpoint 参数。

使用 NumPy 读取结果：

```python
import numpy as np

with np.load("save_results/vggt/reconstruction.npz") as result:
    depth = result["depth"]
    points = result["world_points"]
    depth_points = result["world_points_from_depth"]
    cameras = result["extrinsic"]
    print(depth.shape, points.shape, depth_points.shape, cameras.shape)
```

官方 `pose_enc_list=None` 条目是对象标量。读取这一项时，仅对可信的结果文件使用 `np.load(path, allow_pickle=True)`；其他数值数组不需要启用 pickle。

上游项目：[facebookresearch/vggt](https://github.com/facebookresearch/vggt)。许可证见 [VGGT License](../../lightx2v/models/networks/vggt/LICENSE.txt)。
