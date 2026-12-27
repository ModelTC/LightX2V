# Stable Fast 3D 单图生成三维模型

[English](README.md) | [简体中文](README_zh.md)

在单张加速卡上将一张 RGB 或 RGBA 图片转换为带纹理的 GLB。图片含透明区域时保留原蒙版，否则自动去除背景。以下命令均在 LightX2V 根目录执行。

## 环境与权重

按[快速入门](../../docs/ZH_CN/source/getting_started/quickstart.md)配置环境。A100 可使用 PyTorch 2.6.0、torchvision 0.21.0、CUDA 12.4 和 NumPy 1.26.4。其他设备请保留厂商提供的 PyTorch 和 torchvision。

```bash
python -m pip install omegaconf==2.3.0 jaxtyping==0.2.31 trimesh==4.4.1 rembg==2.0.57 onnxruntime==1.23.2 pillow-heif
```

| 资源 | 默认位置 |
| --- | --- |
| [Stable Fast 3D](https://huggingface.co/stabilityai/stable-fast-3d) | `weights/sf3d/config.yaml`、`weights/sf3d/model.safetensors` |
| 四面体网格 | `weights/sf3d/assets/160_tets.npz` |
| [rembg](https://github.com/danielgatis/rembg) 去背景权重 | `~/.u2net/u2net.onnx`，离线运行前准备 |

### 安装几何扩展

从官方源码提取相机和几何函数，并复制四面体网格。使用其他权重目录时，先设置 `MODEL_PATH`。

```bash
repo=/tmp/sf3d-geometry-build
git clone https://github.com/Stability-AI/stable-fast-3d.git "$repo"
git -C "$repo" checkout ff21fc491b4dc5314bf6734c7c0dabd86b5f5bb2
src="$HOME/.local/share/lightx2v/sf3d-ff21fc49"
assets="${MODEL_PATH:-weights/sf3d}/assets"
mkdir -p "$src" "$assets"
git -C "$repo" archive HEAD sf3d/utils.py sf3d/models/utils.py | tar -x -C "$src"
test -f "$assets/160_tets.npz" || cp "$repo/load/tets/160_tets.npz" "$assets/"
```

在同一终端按设备选择一种编译方式。已安装兼容扩展时可跳过编译。

**NVIDIA A100** 需要 CUDA 工具链和 C++ 编译器。其他 NVIDIA 型号请调整 `TORCH_CUDA_ARCH_LIST`。

```bash
(cd "$repo/texture_baker" && TORCH_CUDA_ARCH_LIST=8.0 python -m pip install --no-build-isolation .)
(cd "$repo/uv_unwrapper" && python -m pip install --no-build-isolation .)
```

**MLU、MetaX、Ascend** 使用 GCC 和 G++ 编译 CPU 扩展。MLU 还需安装 `onnx==1.17.0` 和 `onnx2torch==1.5.15`。

```bash
python -m pip install setuptools wheel packaging ninja
builder="$PWD/scripts/sf3d/build_cpu_extension.py"
for extension in texture_baker uv_unwrapper; do
  (cd "$repo/$extension" && python "$builder" && python -m pip install --no-deps dist/*.whl) || break
done
```

## 单图推理

当前仅支持单卡推理，不支持 CPU 卸载、框架级编译或启动预热。

在每个推理终端设置 `PYTHONPATH`，将 `INPUT_PATH` 换成自己的图片路径。

```bash
export PYTHONPATH="$HOME/.local/share/lightx2v/sf3d-ff21fc49${PYTHONPATH:+:$PYTHONPATH}"
export INPUT_PATH=/path/to/object.png
SEED=42 SAVE_RESULT_PATH=save_results/sf3d/result.glb bash scripts/sf3d/run_sf3d.sh
```

用支持 PBR 的三维查看器打开 `save_results/sf3d/result.glb`。文件包含网格、UV、颜色和法线贴图、粗糙度及金属度。输出路径必须以 `.glb` 结尾。

### 调整前景比例和纹理分辨率

[默认配置](../../configs/sf3d/sf3d.json)使用前景比例 0.85、纹理分辨率 1024 和种子 42。下例将比例改为 0.9，生成 512 × 512 贴图。可用 `tets_path` 指定其他网格路径。

```bash
mkdir -p save_results/sf3d
echo '{"foreground_ratio": 0.9, "bake_resolution": 512}' > save_results/sf3d/custom.json
CONFIG_JSON=save_results/sf3d/custom.json SAVE_RESULT_PATH=save_results/sf3d/small.glb \
bash scripts/sf3d/run_sf3d.sh
```

## 其他平台

保留上述输入和权重设置，按设备选择启动脚本。可选加速开关在启动前设置。

| 设备 | 启动命令 | 关闭可选加速 |
| --- | --- | --- |
| MLU590 | `bash scripts/platforms/mlu/run_sf3d.sh` | `SF3D_MLU_FAST=0` |
| MetaX C500 | `bash scripts/platforms/metax/run_sf3d.sh` | `SF3D_METAX_PACK=0` |
| Ascend 910B2C | `bash scripts/platforms/ascend_npu/run_sf3d.sh` | `LIGHTX2V_SF3D_ASCEND_FAST=0` |

编译 MLU590 的 [CPU 光栅化](../../lightx2v_platform/ops/sf3d/cambricon_mlu/host/build.sh) 时先执行 `export SF3D_NATIVE=/tmp/sf3d-geometry-build`。另可编译 [BANG C](../../lightx2v_platform/ops/sf3d/cambricon_mlu/build.sh) 或 C500 的 [MACA](../../lightx2v_platform/ops/sf3d/metax_cuda/build.sh)。

[模型许可证](../../lightx2v/models/networks/sf3d/LICENSE.md) · [第三方声明](../../lightx2v/models/networks/sf3d/THIRD_PARTY_LICENSES.txt)
