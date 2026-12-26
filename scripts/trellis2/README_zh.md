# TRELLIS.2 图像生成三维模型

[English](README.md) | [简体中文](README_zh.md)

TRELLIS.2 从单张 RGB 或 RGBA 图片中提取并编码前景，依次生成稀疏结构、形状和纹理，解码得到三角网格与 PBR 材质体素。

在 LightX2V 仓库根目录执行命令行推理或启动 HTTP 服务。

## 环境与权重

### 安装依赖

按 [LightX2V 安装指南](../../docs/ZH_CN/source/getting_started/quickstart.md) 准备环境，使用 `python -m pip install -e .` 安装仓库。设备需支持 BF16，PyTorch 和 torchvision 需匹配平台运行环境。

所有平台都需要 TRELLIS.2 的 Python 模块。首次使用时下载源码，在每个启动推理或 HTTP 服务的终端中设置 `PYTHONPATH`。

```bash
git clone https://github.com/microsoft/TRELLIS.2.git ../TRELLIS.2
git -C ../TRELLIS.2 checkout --detach 75fbf0183001ed9876c8dbb35de6b68552ee08bd
export TRELLIS2_ROOT="$(cd ../TRELLIS.2 && pwd)"
export PYTHONPATH="${TRELLIS2_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
```

**NVIDIA** 需要 FlashAttention 2、FlexGEMM 和 CuMesh。请使用与 PyTorch 匹配的 CUDA 工具包编译。

```bash
python -m pip install ninja
(cd "$TRELLIS2_ROOT" && bash setup.sh --flash-attn --flexgemm --cumesh)
```

**MLU** 需要编译并安装[网格补洞扩展](../../lightx2v_kernel/cambricon_mlu/README.md)。

### 下载权重

启动时会加载 512 和 1024 两组权重。即使只运行 512，也请下载以下四组资源。

```bash
hf download microsoft/TRELLIS.2-4B --local-dir weights/trellis2 \
  --include pipeline.json 'ckpts/ss_flow_img_dit_1_3B_64_bf16.*' \
    'ckpts/slat_flow_img2shape_dit_1_3B_*_bf16.*' \
    'ckpts/slat_flow_imgshape2tex_dit_1_3B_*_bf16.*' \
    'ckpts/shape_dec_next_dc_f16c32_fp16.*' 'ckpts/tex_dec_next_dc_f16c32_fp16.*'
hf download microsoft/TRELLIS-image-large --local-dir weights/trellis2/base \
  --include 'ckpts/ss_dec_conv3d_16l8_fp16.*'
hf download camenduru/dinov3-vitl16-pretrain-lvd1689m --local-dir weights/trellis2/dinov3
hf download ZhengPeng7/BiRefNet --local-dir weights/trellis2/rembg
```

DINOv3 使用社区副本。请遵循各组件的许可条款。Transformers 会执行 BiRefNet 的模型代码，请从可信来源下载并将 Python 文件与权重放在一起。

`MODEL_PATH` 默认为 `weights/trellis2`，包含 `pipeline.json`、`ckpts/`、`base/ckpts/`、`dinov3/` 和 `rembg/`。每个 checkpoint 的 JSON 和 safetensors 文件需放在一起。若分开存储组件，在启动推理或服务时使用 `--base_model_path`、`--dino_model_path` 或 `--rembg_model_path` 指定目录。

## 基础推理

### 生成网格与材质体素

将 `INPUT_PATH` 设为单张图片路径，后续示例沿用该输入。可通过 `SEED` 设置种子，默认为 `42`。

```bash
export INPUT_PATH="/path/to/object.png"
SAVE_RESULT_PATH="$PWD/save_results/trellis2/result.npz" \
  bash scripts/trellis2/run_trellis2.sh --pipeline_type 512
```

各平台均可生成示例中的 `save_results/trellis2/result.npz`。建议显式指定输出后缀。省略 `SAVE_RESULT_PATH` 时，NVIDIA 启动脚本默认导出 GLB，需安装下文的导出扩展，其他平台脚本默认保存 NPZ。

### 多平台运行

在其他平台上运行时，请按下表替换示例中的脚本路径和设备可见性变量。启动 HTTP 服务时，设置 `PLATFORM` 和设备可见性变量。

| 平台 | 运行环境 | 命令行脚本 | `PLATFORM` | 设备可见性变量 |
| --- | --- | --- | --- | --- |
| NVIDIA | CUDA | [`scripts/trellis2/run_trellis2.sh`](../../scripts/trellis2/run_trellis2.sh) | `cuda` | `CUDA_VISIBLE_DEVICES` |
| MLU | Neuware + `torch_mlu` | [`scripts/platforms/mlu/run_trellis2.sh`](../../scripts/platforms/mlu/run_trellis2.sh) | `cambricon_mlu` | `MLU_VISIBLE_DEVICES` |
| MetaX | MACA | [`scripts/platforms/metax/run_trellis2.sh`](../../scripts/platforms/metax/run_trellis2.sh) | `metax_cuda` | `MACA_VISIBLE_DEVICES` |
| Ascend | CANN + `torch_npu` | [`scripts/platforms/ascend_npu/run_trellis2.sh`](../../scripts/platforms/ascend_npu/run_trellis2.sh) | `ascend_npu` | `ASCEND_RT_VISIBLE_DEVICES` |

## 生成模式与导出

### 选择分辨率

| `--pipeline_type` | 形状生成方式 |
| --- | --- |
| `512` | 直接生成 512 分辨率形状 |
| `1024` | 直接生成 1024 分辨率形状 |
| `1024_cascade` | 从 512 形状细化至 1024 |
| `1536_cascade` | 从 512 形状细化至最高 1536，根据坐标数量调整分辨率 |

省略 `--pipeline_type` 时使用 `pipeline.json` 中的默认值，通常为 `1024_cascade`。高分辨率生成可任选以下一条命令。

```bash
SAVE_RESULT_PATH="$PWD/save_results/trellis2/1024.npz" \
  bash scripts/trellis2/run_trellis2.sh --pipeline_type 1024

SAVE_RESULT_PATH="$PWD/save_results/trellis2/1024_cascade.npz" \
  bash scripts/trellis2/run_trellis2.sh --pipeline_type 1024_cascade

SAVE_RESULT_PATH="$PWD/save_results/trellis2/1536_cascade.npz" \
  bash scripts/trellis2/run_trellis2.sh --pipeline_type 1536_cascade --max_num_tokens 49152
```

`1536_cascade` 按 128 的步长降低分辨率，直到稀疏坐标数低于 `--max_num_tokens`（默认 `49152`）或分辨率降至 1024。达到 1024 时仍可能超过目标，实际分辨率见 NPZ 的 `resolution` 字段。

### 导出 PLY 网格

仅需顶点和三角面时，使用 PLY 导出几何网格。

```bash
SAVE_RESULT_PATH="$PWD/save_results/trellis2/mesh.ply" \
  bash scripts/trellis2/run_trellis2.sh --pipeline_type 512
```

### 在 NVIDIA 上导出带纹理的 GLB

首次使用时在推理环境中安装 O-Voxel 和 nvdiffrast。导出时会简化网格、展开 UV 并烘焙 PBR 纹理。

```bash
git -C "$TRELLIS2_ROOT" submodule update --init --recursive
(cd "$TRELLIS2_ROOT" && bash setup.sh --o-voxel --nvdiffrast)

SAVE_RESULT_PATH="$PWD/save_results/trellis2/result.glb" \
  bash scripts/trellis2/run_trellis2.sh --pipeline_type 512 \
  --decimation_target 1000000 --texture_size 2048
```

`--decimation_target` 设置目标三角面数，`--texture_size` 设置纹理尺寸。添加 `--remesh` 可在烘焙前重建网格拓扑。这些选项仅影响 GLB 导出。即使种子相同，简化和烘焙也可能产生不同的 GLB 文件。要保留简化前的几何与材质体素，请使用 NPZ。

## HTTP 服务

在第一个终端启动服务。`HOST` 和 `PORT` 默认分别为 `0.0.0.0` 和 `8000`。

```bash
MODEL_PATH="$PWD/weights/trellis2" CUDA_VISIBLE_DEVICES=0 bash scripts/trellis2/server/start_server.sh
```

在另一个终端提交任务。输入路径必须能从服务端访问，输出路径相对于服务端输出目录。

```bash
python scripts/trellis2/server/post_reconstruction.py \
  --url http://localhost:8000 --image_path /path/on/server/object.png --pipeline_type 512 \
  --save_result_path trellis2/result.npz --seed 42
```

将 `POST /v1/tasks/` 返回的 `task_id` 填入下方，先查询状态，等状态变为 `completed` 后再执行下载命令。

```bash
TASK_ID="your-task-id"
curl --fail "http://localhost:8000/v1/tasks/${TASK_ID}/status"
curl --fail "http://localhost:8000/v1/tasks/${TASK_ID}/result" -o result.npz
```

## 进阶功能

### 预处理与采样

默认开启背景移除和前景裁剪。对于已裁剪好的图片，可使用 `--no-preprocess_image`。关闭预处理后，编码器将输入转为 RGB，忽略 alpha 通道。

可用 `--sparse_structure_sampler_params`、`--shape_slat_sampler_params`、`--tex_slat_sampler_params` 传入 JSON 格式的采样参数。例如，追加 `--shape_slat_sampler_params '{"steps":12,"guidance_strength":7.5}'` 设置形状采样参数，级联模式下两轮都生效。其余参数沿用 `pipeline.json`。

### 512 模式推理加速

Ascend、MLU 和 MetaX 在 `512` 模式下默认启用采样与解码优化。在启动推理或服务时传入 `--no-trellis2_optimize` 可关闭这些优化。

Ascend 无需额外编译。MLU590 和沐曦 C500 可从仓库根目录运行对应平台的命令，编译可选内核。缺少对应动态库时使用 PyTorch 实现。MLU 网格补洞仍需安装上文所列扩展。

- MLU590 邻域查找需要将 Neuware 的 `cncc` 加入 PATH，运行 `bash lightx2v_kernel/cambricon_mlu/trellis2/build.sh`。
- 沐曦 C500 注意力预处理使用 `MACA_PATH`（默认 `/opt/maca`），运行 `bash lightx2v_kernel/metax_cuda/trellis2/build.sh`。

## 读取 NPZ 结果

下表中，`V` 为顶点数，`F` 为三角面数，`N` 为材质体素数。查看级联结果时，将 `result.npz` 换为对应文件名，例如 `1536_cascade.npz`。

```python
import numpy as np

with np.load("save_results/trellis2/result.npz") as result:
    print("Resolution:", result["resolution"].item())
    print("Mesh:", result["vertices"].shape, result["faces"].shape)
    print("PBR voxels:", result["texture_coords"].shape, result["texture_attrs"].shape)
```

| 字段 | 形状 | 含义 |
| --- | --- | --- |
| `vertices` | `[V,3]` | 完成补洞后的网格顶点 |
| `faces` | `[F,3]` | 三角面索引 |
| `texture_coords` | `[N,4]` | 稀疏体素坐标，首列为 batch 编号 |
| `texture_attrs` | `[N,6]` | 依次为 RGB、metallic、roughness、alpha |
| `resolution` | 标量 | 实际生成分辨率 |
| `voxel_size` | 标量 | 世界坐标下的体素边长 |
| `origin` | `[3]` | 体素原点，`[-0.5,-0.5,-0.5]` |
| `voxel_shape` | `[5]` | batch、属性通道及三个空间维度 |
| `pbr_layout` | `[4,2]` | RGB、metallic、roughness、alpha 的左闭右开通道区间 |
