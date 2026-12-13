# Stable Fast 3D 单图推理

[English](README.md) | [简体中文](README_zh.md)

在单张 NVIDIA A100 上将一张图片转换为带纹理的 GLB。下面的命令均从 LightX2V 仓库根目录执行。

## 环境与模型输入

完成 [LightX2V 环境准备](../../docs/ZH_CN/source/getting_started/quickstart.md)。已验证的环境为 PyTorch 2.6.0 / CUDA 12.4、torchvision 0.21.0、NumPy 1.26.4。
在该环境中安装图像与网格依赖：

```bash
python -m pip install omegaconf==2.3.0 jaxtyping==0.2.31 trimesh==4.4.1 rembg==2.0.57 onnxruntime==1.23.2 pillow-heif
```

需要 CUDA toolkit 和 C++ 编译器，从 [SF3D 官方源码](https://github.com/Stability-AI/stable-fast-3d)编译两个几何扩展；已有安装可以复用：

```bash
git clone https://github.com/Stability-AI/stable-fast-3d.git /tmp/sf3d-geometry-build
git -C /tmp/sf3d-geometry-build checkout ff21fc491b4dc5314bf6734c7c0dabd86b5f5bb2
(cd /tmp/sf3d-geometry-build/texture_baker && TORCH_CUDA_ARCH_LIST=8.0 python -m pip install --no-build-isolation .)
(cd /tmp/sf3d-geometry-build/uv_unwrapper && python -m pip install --no-build-isolation .)
```

准备本地 [stabilityai/stable-fast-3d](https://huggingface.co/stabilityai/stable-fast-3d)，保留 `config.yaml`、`model.safetensors`。checkpoint 已包含 DINOv2 和 OpenCLIP 图像权重。
将官方四面体网格放到 `MODEL_PATH/assets/160_tets.npz`，已有文件可以复用，也可下载：

```bash
mkdir -p /path/to/stable-fast-3d/assets
curl --fail --location https://raw.githubusercontent.com/Stability-AI/stable-fast-3d/ff21fc491b4dc5314bf6734c7c0dabd86b5f5bb2/load/tets/160_tets.npz --output /path/to/stable-fast-3d/assets/160_tets.npz
```

背景去除需要 rembg 的 `u2net.onnx`，离线运行前应放入 `~/.u2net`。

## 推理

```bash
MODEL_PATH=/path/to/stable-fast-3d \
INPUT_PATH=/path/to/one-image.png \
SEED=42 SAVE_RESULT_PATH=save_results/sf3d/result.glb \
bash scripts/sf3d/run_sf3d.sh
```

输入可以是 RGB 或 RGBA，已有透明区域会保留，不透明图片执行背景去除。默认前景比例为 0.85、纹理尺寸为 1024。设置 `PYTHON_BIN` 选择解释器，通过可选的 `CONFIG_JSON` 覆盖 `foreground_ratio`、`bake_resolution` 或 `tets_path`。
输出包含几何、UV、颜色纹理、法线纹理、roughness 和 metallic。神经特征使用 BF16，归一化、材质分布、场解码和几何处理保留 FP32。

默认种子为 42，开启确定性 CUDA 归约。启动脚本设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8`；使用共用 [Python API](../../docs/ZH_CN/source/getting_started/python_api.md) 时，应在启动 Python 前设置该环境变量。
许可：[SF3D 许可证](../../lightx2v/models/networks/sf3d/LICENSE.md)、[第三方声明](../../lightx2v/models/networks/sf3d/THIRD_PARTY_LICENSES.txt)。
