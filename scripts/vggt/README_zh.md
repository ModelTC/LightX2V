# VGGT-1B 三维重建

[English](README.md) | [简体中文](README_zh.md)

VGGT-1B 根据同一场景的图片预测相机参数、深度和三维点图，支持通过命令行或 HTTP 服务进行三维重建和点跟踪，可在 NVIDIA、MLU、MetaX、Ascend 上运行。

以下命令均在 LightX2V 仓库根目录执行。

## 环境与权重

先完成 [LightX2V 环境安装](../../docs/ZH_CN/source/getting_started/quickstart.md)。VGGT 使用 BF16 推理，默认注意力后端为 PyTorch SDPA，需要支持 BF16 的设备及配套的 PyTorch、torchvision 环境：

| 平台 | 运行环境要求 |
| --- | --- |
| NVIDIA | 与 CUDA 匹配的 PyTorch、torchvision |
| MLU | Neuware、配套 PyTorch/torchvision 和 `torch_mlu` |
| MetaX | MACA 及配套的 PyTorch、torchvision |
| Ascend | CANN、配套 PyTorch/torchvision 和 `torch_npu` |

国产平台使用与厂商驱动、SDK 匹配的 PyTorch 发行版，并按仓库环境文档安装 LightX2V 通用依赖。

在运行命令行或 HTTP 服务的 Python 环境中安装 VGGT，供预测头、点跟踪和相机参数转换使用。

```bash
python -m pip install --no-deps "vggt @ git+https://github.com/facebookresearch/vggt.git@a288dd0f14786c93483e45524328726ab7b1b4ce"
```

下载 [VGGT-1B 权重](https://huggingface.co/facebook/VGGT-1B)：

```bash
hf download facebook/VGGT-1B --include model.pt --local-dir weights/vggt
```

加载器需要 `model.pt`。`MODEL_PATH` 指向包含该文件的目录，默认是 `weights/vggt`：

```text
weights/vggt/
└── model.pt
```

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

## 推理

`INPUT_PATH` 支持单张图片或图片目录。进行多视图重建时，使用同一场景中有重叠区域的图片。目录内按文件名排序读取 JPG、JPEG、PNG、WEBP 图片，默认 `crop` 模式将宽度缩放为 518，高度调整为 14 的倍数，超过 518 时居中裁剪；不同尺寸图片混合输入时用白色补齐到相同尺寸。`--preprocess_mode pad` 将长边缩放为 518，再用白色补齐为正方形；`square` 先用黑色居中补齐为正方形，再缩放为 518 × 518。无需提供相机参数或真值文件。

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

图片加载使用 8 个线程；输入、输出和种子作为本次请求的参数，由启动脚本传入。

未设置 `SAVE_RESULT_PATH` 时，NVIDIA、MLU、MetaX 默认保存到 `save_results/vggt/reconstruction.npz`，Ascend 默认保存到 `../outputs/vggt/reconstruction.npz`。这两个路径均相对仓库根目录。

## 场景导出

将输出路径设为 `.glb`，即可导出带相机的彩色点云场景：

```bash
pip install trimesh matplotlib
SAVE_RESULT_PATH="$PWD/save_results/vggt/scene.glb" \
  CUDA_VISIBLE_DEVICES=0 bash scripts/vggt/run_vggt.sh \
  --prediction_mode "Depthmap and Camera Branch" --conf_thres 50 --mask_black_bg
```

GLB 导出使用预处理图片为点云着色，按置信度百分位筛选点，支持背景过滤、帧选择和相机模型显示，并根据第一台相机设置场景朝向。这些操作作用于 GLB 场景；NPZ 中的稠密预测保持未筛选状态。

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--prediction_mode` | `Depthmap and Camera Branch` | `Pointmap Branch` 使用直接预测的三维点；`Depthmap and Camera Branch` 根据深度和相机参数重建三维点 |
| `--preprocess_mode` | `crop` | `crop`：缩放后居中裁剪；`pad`：缩放后补白边；`square`：先补黑边再缩放 |
| `--query_points` | 未设置 | JSON `[N,2]` 或 `[B,N,2]` 查询点，坐标对应预处理后的第一帧像素 |
| `--conf_thres` | `50` | 去除低置信度点的百分比，取值 0–100 |
| `--filter_by_frames` | `all` | 所有帧、从 0 开始的帧编号，或 `编号:文件名` |
| `--mask_black_bg`、`--mask_white_bg` | 关闭 | 过滤对应黑色、白色图片像素的三维点 |
| `--show_cam` / `--no-show_cam` | 开启 | 显示或隐藏相机模型 |
| `--mask_sky` | 关闭 | 使用天空分割模型过滤 GLB 中的天空点 |

使用天空过滤时，显式准备其可选依赖和权重：

```bash
pip install onnxruntime
hf download JianyuanWang/skyseg skyseg.onnx --local-dir weights/skyseg
SAVE_RESULT_PATH="$PWD/save_results/vggt/scene.glb" \
  CUDA_VISIBLE_DEVICES=0 bash scripts/vggt/run_vggt.sh \
  --mask_sky --skyseg_model_path weights/skyseg/skyseg.onnx
```

`--skyseg_model_path` 是启动参数，在 CPU 上一次性加载天空模型；请求通过 `--mask_sky` 选择是否过滤天空，并复用同一会话。推理过程中不会自动下载权重。GLB 输出需要 `trimesh` 和 `matplotlib`。

## HTTP 服务

环境安装时一并安装仓库声明的 HTTP 服务依赖。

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

相对输出路径保存在服务管理的输出目录下，默认为 `save_results/server_cache/outputs`。每次请求使用不同的输出路径，可以保留之前的结果。输出文件名支持 `.npz` 或 `.glb`；没有后缀时自动补齐 `.npz`。省略 `save_result_path` 或设为 `null` 时，服务会在本次请求的独立目录中保存可下载的 NPZ。下载的 NPZ 包含下方“输出结果”列出的字段，与命令行推理使用相同格式。

导出 GLB 时使用 `--save_result_path vggt/scene.glb`；客户端和 JSON 接口支持上表中的场景导出参数，字段名与默认值相同。

如需在 HTTP 服务中启用天空过滤，使用 `bash scripts/vggt/server/start_server.sh --skyseg_model_path weights/skyseg/skyseg.onnx` 启动服务，再通过 `--mask_sky` 提交请求。天空模型路径在启动时固定，请求中不能传入该路径。

## 输出结果

`.glb` 产物包含筛选后的彩色点云和可选的相机模型。`.npz` 文件包含以下数组。`S` 表示输入图片数量，`H`、`W` 为预处理后的尺寸。NPZ 数组移除批次维度，`pose_enc_list` 保存为 `None`；模型接口返回带 `[B,S,...]` 批次维度的张量及完整的相机细化预测列表。默认深度 GLB 分支使用 `world_points_from_depth`，`world_points` 则保留直接预测的点图。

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
| `pose_enc_list` | 标量 `None` | NPZ 中不保存该结果；完整相机细化预测通过模型接口获取 |
| `track` | `[S, N, 2]` | 提供查询点时返回的像素轨迹 |
| `vis`、`conf` | `[S, N]` | 提供查询点时返回的可见性和跟踪置信度 |

点跟踪时，在启动脚本或客户端命令后添加 `--query_points '[[128,128],[258,258]]'`。坐标对应预处理后的第一帧；跟踪过程进行四次位置细化。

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

`pose_enc_list=None` 条目是对象标量。读取这一项时，仅对可信的结果文件使用 `np.load(path, allow_pickle=True)`；其他数值数组不需要启用 pickle。

模型项目：[facebookresearch/vggt](https://github.com/facebookresearch/vggt)。许可证见 [VGGT License](../../lightx2v/models/networks/vggt/LICENSE.txt)。
