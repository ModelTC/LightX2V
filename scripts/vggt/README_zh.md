# VGGT-1B 三维重建

[English](README.md) | [简体中文](README_zh.md)

VGGT-1B 对同一场景的一张或多张图片进行编码，聚合各视图的特征，预测相机参数、深度和三维点。提供第一张图片中的查询点，还可以跟踪这些点在其他视图中的位置。

在 LightX2V 仓库根目录执行命令行推理或启动 HTTP 服务。

## 环境与权重

按 [LightX2V 安装指南](../../docs/ZH_CN/source/getting_started/quickstart.md) 准备环境。设备需支持 BF16，PyTorch 和 torchvision 需与平台运行环境匹配。在同一环境安装 VGGT 并下载 [VGGT-1B 权重](https://huggingface.co/facebook/VGGT-1B)。

```bash
python -m pip install --no-deps "vggt @ git+https://github.com/facebookresearch/vggt.git@a288dd0f14786c93483e45524328726ab7b1b4ce"
hf download facebook/VGGT-1B --include model.pt --local-dir weights/vggt
```

`MODEL_PATH` 默认为 `weights/vggt`。若权重存放在其他位置，将它设为包含 `model.pt` 的目录。

## 基础推理

### 三维重建

将 `INPUT_PATH` 设为单张图片或图片目录。多视图重建时，请选用同一场景中有重叠区域的图片。目录下的 JPG、JPEG、PNG 和 WEBP 图片按文件名排序读取。后续示例沿用此输入路径。

```bash
export INPUT_PATH="/path/to/images"
SAVE_RESULT_PATH="$PWD/save_results/vggt/reconstruction.npz" \
  CUDA_VISIBLE_DEVICES=0 bash scripts/vggt/run_vggt.sh
```

结果保存在 `save_results/vggt/reconstruction.npz`，包含相机参数、深度和三维点图。可通过 `SEED` 设置请求种子，默认为 `42`。

### 多平台运行

在其他平台上运行时，请按下表替换示例中的脚本路径和设备可见性变量。启动 HTTP 服务时，设置 `PLATFORM` 和设备可见性变量。

| 平台 | 运行环境 | 命令行脚本 | `PLATFORM` | 设备可见性变量 |
| --- | --- | --- | --- | --- |
| NVIDIA | CUDA | [`scripts/vggt/run_vggt.sh`](../../scripts/vggt/run_vggt.sh) | `cuda` | `CUDA_VISIBLE_DEVICES` |
| MLU | Neuware + `torch_mlu` | [`scripts/platforms/mlu/run_vggt.sh`](../../scripts/platforms/mlu/run_vggt.sh) | `cambricon_mlu` | `MLU_VISIBLE_DEVICES` |
| MetaX | MACA | [`scripts/platforms/metax/run_vggt.sh`](../../scripts/platforms/metax/run_vggt.sh) | `metax_cuda` | `CUDA_VISIBLE_DEVICES` / `MACA_VISIBLE_DEVICES` |
| Ascend | CANN + `torch_npu` | [`scripts/platforms/ascend_npu/run_vggt.sh`](../../scripts/platforms/ascend_npu/run_vggt.sh) | `ascend_npu` | `ASCEND_RT_VISIBLE_DEVICES` |

省略 `SAVE_RESULT_PATH` 时，Ascend 默认保存到仓库根目录的相对路径 `../outputs/vggt/reconstruction.npz`，其他平台使用示例中的输出路径。

## 重建、跟踪与导出

| 任务 | 用法 | 结果 |
| --- | --- | --- |
| 三维重建 | `--preprocess_mode crop`（默认）、`pad` 或 `square` | NPZ 中的相机参数、深度和三维点图 |
| 点跟踪 | `--query_points` | NPZ 中的 `track`、`vis` 和 `conf` |
| 导出彩色点云 | 将 `SAVE_RESULT_PATH` 设为 `.glb` 文件 | 可选显示相机的 GLB 场景 |
| 过滤背景 | `--mask_black_bg`、`--mask_white_bg` 或 `--mask_sky` | 过滤后的 GLB 场景 |

`crop` 将宽度缩放为 518，高度调整为 14 的倍数，超过 518 时居中裁剪。`pad` 将长边缩放为 518 后补白边。`square` 先居中补黑边成正方形，再缩放到 518 × 518。

### 点跟踪

输入多张图片，按 `(x, y)` 顺序提供预处理后第一张图片的像素坐标，格式为 JSON `[N, 2]`。以下示例在 518 × 518 的图像上选取两个点。

```bash
SAVE_RESULT_PATH="$PWD/save_results/vggt/tracks.npz" \
  bash scripts/vggt/run_vggt.sh --preprocess_mode square \
  --query_points '[[128,128],[258,258]]'
```

```python
import numpy as np

with np.load("save_results/vggt/tracks.npz") as result:
    print(result["track"][:, 0], result["vis"][:, 0], result["conf"][:, 0])
```

### 导出 GLB 场景

```bash
python -m pip install trimesh matplotlib
SAVE_RESULT_PATH="$PWD/save_results/vggt/scene.glb" \
  CUDA_VISIBLE_DEVICES=0 bash scripts/vggt/run_vggt.sh \
  --prediction_mode "Depthmap and Camera Branch" --conf_thres 50 --mask_black_bg
```

以下选项仅影响 GLB 导出，NPZ 保留未过滤的预测结果。

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--prediction_mode` | `Depthmap and Camera Branch` | `Pointmap Branch` 使用直接预测的三维点。`Depthmap and Camera Branch` 根据深度和相机参数重建三维点 |
| `--conf_thres` | `50` | 去除低置信度点的百分比，取值 0–100 |
| `--filter_by_frames` | `all` | 所有帧、从 0 开始的帧编号，或 `编号:文件名` |
| `--mask_black_bg`、`--mask_white_bg` | 关闭 | 过滤对应黑色、白色图片像素的三维点 |
| `--show_cam` / `--no-show_cam` | 开启 | 显示或隐藏相机模型 |
| `--mask_sky` | 关闭 | 使用天空分割模型过滤 GLB 中的天空点 |

## HTTP 服务

在第一个终端启动服务。`HOST` 和 `PORT` 默认分别为 `0.0.0.0` 和 `8000`。

```bash
MODEL_PATH="$PWD/weights/vggt" CUDA_VISIBLE_DEVICES=0 bash scripts/vggt/server/start_server.sh
```

在另一个终端提交任务。输入路径必须能从服务端访问，输出路径相对于服务端输出目录。

```bash
python scripts/vggt/server/post_reconstruction.py \
  --url http://localhost:8000 --input_path /path/on/server/images \
  --save_result_path vggt/reconstruction.npz --seed 42
```

将 `POST /v1/tasks/` 返回的 `task_id` 填入下方，先查询状态，等状态变为 `completed` 后再执行下载命令。

```bash
TASK_ID="your-task-id"
curl --fail "http://localhost:8000/v1/tasks/${TASK_ID}/status"
curl --fail "http://localhost:8000/v1/tasks/${TASK_ID}/result" -o reconstruction.npz
```

点跟踪时向客户端传入 `--query_points`。导出场景时使用 `--save_result_path vggt/scene.glb`，下载时将文件名改为 `scene.glb`。

## 进阶功能

### 天空过滤

先安装上面的 GLB 导出依赖，再准备天空分割模型。

```bash
python -m pip install onnxruntime
hf download JianyuanWang/skyseg skyseg.onnx --local-dir weights/skyseg
SAVE_RESULT_PATH="$PWD/save_results/vggt/scene.glb" \
  CUDA_VISIBLE_DEVICES=0 bash scripts/vggt/run_vggt.sh \
  --mask_sky --skyseg_model_path weights/skyseg/skyseg.onnx
```

使用 HTTP 服务时，给 `start_server.sh` 传入 `--skyseg_model_path weights/skyseg/skyseg.onnx`，客户端提交请求时传入 `--mask_sky`。

### 可选的平台加速

以下内核按需编译。请在启动推理或 HTTP 服务的同一终端中设置对应的环境变量，使用可信共享库的绝对路径。未设置时使用平台自带的算子。

**MLU590** 可使用二维 RoPE 内核。按 [MLU 编译说明](../../lightx2v_kernel/cambricon_mlu/vggt/README.md) 使用 `cncc` 编译并设置 `LIGHTX2V_VGGT_MLU_KERNEL`。

**MetaX C500** 支持 RoPE 和残差缩放加法。五视图、518 × 518 输入还可使用融合上采样和深度反投影。若 MACA 安装在其他目录，先设置 `MACA_PATH`。

```bash
bash lightx2v_kernel/metax_cuda/vggt/build.sh
export LIGHTX2V_VGGT_METAX_KERNEL="$PWD/lightx2v_kernel/metax_cuda/vggt/vggt_c500.so"
```

**Ascend** 在支持的五视图注意力布局下自动选择 `torch_npu` 融合注意力。Ascend 910B2C 还可编译 DPT 插值内核，支持 148 → 296 和 296 → 518 的方形特征图。将 `CANN_ENV` 指向 CANN 环境脚本。

```bash
CANN_ENV=/path/to/cann/set_env.sh bash lightx2v_kernel/ascend_npu/vggt/build.sh
export LIGHTX2V_VGGT_ASCEND_KERNEL="$PWD/lightx2v_kernel/ascend_npu/vggt/resize.so"
```

## 输出结果

NPZ 中，`S` 为视图数量，`H` 和 `W` 为预处理后的图像尺寸，`N` 为查询点数量。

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
| `track` | `[S, N, 2]` | 提供查询点时返回的像素轨迹 |
| `vis`、`conf` | `[S, N]` | 提供查询点时返回的可见性和跟踪置信度 |

使用 NumPy 读取重建结果。

```python
import numpy as np

with np.load("save_results/vggt/reconstruction.npz") as result:
    depth = result["depth"]
    points = result["world_points"]
    depth_points = result["world_points_from_depth"]
    cameras = result["extrinsic"]
    print(depth.shape, points.shape, depth_points.shape, cameras.shape)
```

`pose_enc_list` 在 NPZ 中为 `None`。可按上例通过字段名读取数值数组。

模型项目：[facebookresearch/vggt](https://github.com/facebookresearch/vggt)。许可证见 [VGGT License](../../lightx2v/models/networks/vggt/LICENSE.txt)。
