# Stable Fast 3D 单图推理

[English](README.md) | [简体中文](README_zh.md)

使用单张加速卡将一张图片转换为带纹理的 GLB，可选择 NVIDIA GPU、寒武纪 MLU、沐曦 GPU 或昇腾 NPU。下面的命令均从 LightX2V 仓库根目录执行。

## 环境与模型输入

完成 [LightX2V 环境准备](../../docs/ZH_CN/source/getting_started/quickstart.md)。NVIDIA A100 已验证的环境为 PyTorch 2.6.0 / CUDA 12.4、torchvision 0.21.0、NumPy 1.26.4。
在该环境中安装图像与网格依赖：

```bash
python -m pip install omegaconf==2.3.0 jaxtyping==0.2.31 trimesh==4.4.1 rembg==2.0.57 onnxruntime==1.23.2 pillow-heif
```

寒武纪 MLU 还需安装以下两个依赖。启动时会将同一份 U2Net 权重转换为 PyTorch 计算图，背景去除在 MLU 上以 FP32 运行。请保留厂商提供的 PyTorch 和 torchvision。

```bash
python -m pip install onnx==1.17.0 onnx2torch==1.5.15
```

从 [SF3D 官方源码](https://github.com/Stability-AI/stable-fast-3d)编译两个几何扩展。已有兼容版本可复用。非 NVIDIA 平台请先准备对应厂商的 PyTorch 和 torchvision，安装上述依赖时保留厂商版本。

```bash
git clone https://github.com/Stability-AI/stable-fast-3d.git /tmp/sf3d-geometry-build
git -C /tmp/sf3d-geometry-build checkout ff21fc491b4dc5314bf6734c7c0dabd86b5f5bb2
```

推理还会导入官方的相机和几何函数。即使已经安装扩展，也需要从上述版本提取两个 Python 模块。每次启动新的推理终端时，在该终端重新执行最后一行。

```bash
src_dir="$HOME/.local/share/lightx2v/sf3d-ff21fc49"
mkdir -p "$src_dir"
git -C /tmp/sf3d-geometry-build archive ff21fc491b4dc5314bf6734c7c0dabd86b5f5bb2 sf3d/utils.py sf3d/models/utils.py | tar -x -C "$src_dir"
export PYTHONPATH="$HOME/.local/share/lightx2v/sf3d-ff21fc49${PYTHONPATH:+:$PYTHONPATH}"
```

NVIDIA A100 使用 CUDA 工具链和 C++ 编译器。

```bash
(cd /tmp/sf3d-geometry-build/texture_baker && TORCH_CUDA_ARCH_LIST=8.0 python -m pip install --no-build-isolation .)
(cd /tmp/sf3d-geometry-build/uv_unwrapper && python -m pip install --no-build-isolation .)
```

寒武纪、沐曦和昇腾使用官方 CPU 扩展进行 UV 处理和纹理烘焙。模型前向和材质解码仍在加速卡上运行。请使用干净的扩展源码目录，并确保已安装 GCC 和 G++。

```bash
python -m pip install setuptools wheel packaging ninja
builder="$PWD/scripts/sf3d/build_cpu_extension.py"
for extension in texture_baker uv_unwrapper; do
  (cd "/tmp/sf3d-geometry-build/$extension" && python "$builder" && python -m pip install --no-deps dist/*.whl) || break
done
```

准备本地 [stabilityai/stable-fast-3d](https://huggingface.co/stabilityai/stable-fast-3d)，保留 `config.yaml`、`model.safetensors`。checkpoint 已包含 DINOv2 和 OpenCLIP 图像权重。
将官方四面体网格放到 `MODEL_PATH/assets/160_tets.npz`，已有文件可以复用，也可下载：

```bash
mkdir -p /path/to/stable-fast-3d/assets
curl --fail --location https://raw.githubusercontent.com/Stability-AI/stable-fast-3d/ff21fc491b4dc5314bf6734c7c0dabd86b5f5bb2/load/tets/160_tets.npz --output /path/to/stable-fast-3d/assets/160_tets.npz
```

背景去除需要 rembg 的 `u2net.onnx`，离线运行前应放入 `~/.u2net`。

## 推理

四个平台共用 [sf3d.json](../../configs/sf3d/sf3d.json)。启动脚本自动传入该配置。直接运行 `python -m lightx2v.infer` 时请指定 `--config_json configs/sf3d/sf3d.json`。

```bash
MODEL_PATH=/path/to/stable-fast-3d \
INPUT_PATH=/path/to/one-image.png \
SEED=42 SAVE_RESULT_PATH=save_results/sf3d/result.glb \
bash scripts/sf3d/run_sf3d.sh
```

其他平台沿用相同的输入、权重、配置和输出参数。保留上例中的环境变量，按平台选择一条命令替换最后一行。

```bash
MLU_VISIBLE_DEVICES=0 bash scripts/platforms/mlu/run_sf3d.sh
MACA_VISIBLE_DEVICES=0 bash scripts/platforms/metax/run_sf3d.sh
ASCEND_RT_VISIBLE_DEVICES=0 bash scripts/platforms/ascend_npu/run_sf3d.sh
```

在导入 LightX2V 前设置开关。可选扩展需在推理所用源码目录内编译。缺少对应动态库时，该步骤沿用原实现。

- **昇腾 910B2C** 自动保留逐角点 UV，使用 FP32 池化和有序累加完成纹理扩边。`LIGHTX2V_SF3D_ASCEND_FAST=0` 关闭两项优化，其他昇腾型号可设为 1 手动启用。
- **寒武纪 MLU590** 自动启用固定输入的 MLUGraph、边和角点几何优化。1024² 贴图可选主机光栅化和 BANG C 打包。每个推理实例串行处理请求。`SF3D_MLU_FAST=0` 恢复此前的 MLU 路径。也可以分别将 `SF3D_MLU_GRAPH`、`SF3D_MLU_CORNERS`、`SF3D_MLU_RASTER`、`SF3D_MLU_PACK` 或 `SF3D_MLU_OVERLAP` 设为 0 关闭对应步骤。
- **沐曦 C500** 在 64 线程波前、默认确定性设置、前景比例 0.85 和 1024² 贴图下，使用 MACA 扩展执行六轮 FP32 扩边和纹理打包。`SF3D_METAX_PACK=0` 关闭该路径。

启动推理前只需运行对应平台的编译命令。

```bash
# MLU590 (G++/OpenMP and cncc)
SF3D_NATIVE=/tmp/sf3d-geometry-build bash lightx2v_platform/ops/sf3d/cambricon_mlu/host/build.sh
bash lightx2v_platform/ops/sf3d/cambricon_mlu/build.sh

# MetaX C500 (mxcc)
MACA_PATH=/opt/maca bash lightx2v_platform/ops/sf3d/metax_cuda/build.sh
```

使用 Python API 时，在导入 LightX2V 前将 `PLATFORM` 设为 `cambricon_mlu`、`metax_cuda` 或 `ascend_npu`。昇腾推理期间关闭卷积和矩阵乘法的 HF32，结束后恢复原设置。

输入可以是 RGB 或 RGBA，已有透明区域会保留，不透明图片执行背景去除。默认前景比例为 0.85、纹理尺寸为 1024。设置 `PYTHON_BIN` 选择解释器，通过可选的 `CONFIG_JSON` 覆盖 `foreground_ratio`、`bake_resolution` 或 `tets_path`。
输出包含几何、UV、颜色纹理、法线纹理、roughness 和 metallic。神经特征使用 BF16，归一化、材质分布、场解码和几何处理保留 FP32。

默认种子为 42，开启确定性 CUDA 归约。NVIDIA 和沐曦启动脚本设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8`；使用共用 [Python API](../../docs/ZH_CN/source/getting_started/python_api.md) 时，应在启动 Python 前设置该环境变量。
许可：[SF3D 许可证](../../lightx2v/models/networks/sf3d/LICENSE.md)、[第三方声明](../../lightx2v/models/networks/sf3d/THIRD_PARTY_LICENSES.txt)。
