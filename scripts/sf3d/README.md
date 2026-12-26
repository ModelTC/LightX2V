# Stable Fast 3D single-image inference

[English](README.md) | [简体中文](README_zh.md)

Convert one image into a textured GLB on one NVIDIA, Cambricon MLU, MetaX or Ascend NPU device. Run commands from the LightX2V repository root.

## Environment and model inputs

Complete the [LightX2V environment setup](../../docs/EN/source/getting_started/quickstart.md). The validated NVIDIA A100 runtime uses PyTorch 2.6.0 / CUDA 12.4, torchvision 0.21.0 and NumPy 1.26.4.
Install the image/mesh dependencies in that environment:

```bash
python -m pip install omegaconf==2.3.0 jaxtyping==0.2.31 trimesh==4.4.1 rembg==2.0.57 onnxruntime==1.23.2 pillow-heif
```

On Cambricon MLU, install the two additional packages below. The runner converts the same U2Net weights to a PyTorch graph once at startup and runs background removal in FP32 on the MLU. Keep the vendor PyTorch and torchvision packages installed.

```bash
python -m pip install onnx==1.17.0 onnx2torch==1.5.15
```

Build both geometry extensions from the [official SF3D source](https://github.com/Stability-AI/stable-fast-3d). Reuse compatible builds if available. For MLU, MetaX and Ascend, keep the vendor builds of PyTorch and torchvision when installing the dependencies above.

```bash
git clone https://github.com/Stability-AI/stable-fast-3d.git /tmp/sf3d-geometry-build
git -C /tmp/sf3d-geometry-build checkout ff21fc491b4dc5314bf6734c7c0dabd86b5f5bb2
```

Inference imports camera and geometry helpers from two upstream modules. Extract them from the pinned checkout even if the extensions are already installed. Repeat the last line in each new inference shell.

```bash
src_dir="$HOME/.local/share/lightx2v/sf3d-ff21fc49"
mkdir -p "$src_dir"
git -C /tmp/sf3d-geometry-build archive ff21fc491b4dc5314bf6734c7c0dabd86b5f5bb2 sf3d/utils.py sf3d/models/utils.py | tar -x -C "$src_dir"
export PYTHONPATH="$HOME/.local/share/lightx2v/sf3d-ff21fc49${PYTHONPATH:+:$PYTHONPATH}"
```

On NVIDIA A100, use a CUDA toolkit and a C++ compiler.

```bash
(cd /tmp/sf3d-geometry-build/texture_baker && TORCH_CUDA_ARCH_LIST=8.0 python -m pip install --no-build-isolation .)
(cd /tmp/sf3d-geometry-build/uv_unwrapper && python -m pip install --no-build-isolation .)
```

MLU, MetaX and Ascend use the official CPU extensions for UV processing and texture baking. Neural inference and material decoding stay on the accelerator. Use a clean source tree with GCC and G++ installed.

```bash
python -m pip install setuptools wheel packaging ninja
builder="$PWD/scripts/sf3d/build_cpu_extension.py"
for extension in texture_baker uv_unwrapper; do
  (cd "/tmp/sf3d-geometry-build/$extension" && python "$builder" && python -m pip install --no-deps dist/*.whl) || break
done
```

Prepare [stabilityai/stable-fast-3d](https://huggingface.co/stabilityai/stable-fast-3d) locally with `config.yaml` and `model.safetensors`. The checkpoint includes DINOv2 and OpenCLIP image weights.
Supply the official tetrahedral grid at `MODEL_PATH/assets/160_tets.npz`; reuse an existing copy or download it:

```bash
mkdir -p /path/to/stable-fast-3d/assets
curl --fail --location https://raw.githubusercontent.com/Stability-AI/stable-fast-3d/ff21fc491b4dc5314bf6734c7c0dabd86b5f5bb2/load/tets/160_tets.npz --output /path/to/stable-fast-3d/assets/160_tets.npz
```

For background removal, rembg needs its `u2net.onnx` model in `~/.u2net`; prepare it before running offline.

## Inference

All four launchers pass [sf3d.json](../../configs/sf3d/sf3d.json) by default. When calling `python -m lightx2v.infer` directly, pass `--config_json configs/sf3d/sf3d.json`.

```bash
MODEL_PATH=/path/to/stable-fast-3d \
INPUT_PATH=/path/to/one-image.png \
SEED=42 SAVE_RESULT_PATH=save_results/sf3d/result.glb \
bash scripts/sf3d/run_sf3d.sh
```

Keep the input, model, seed and output variables from the example. Replace the last line with the command for your device.

```bash
MLU_VISIBLE_DEVICES=0 bash scripts/platforms/mlu/run_sf3d.sh
MACA_VISIBLE_DEVICES=0 bash scripts/platforms/metax/run_sf3d.sh
ASCEND_RT_VISIBLE_DEVICES=0 bash scripts/platforms/ascend_npu/run_sf3d.sh
```

Set the following options before importing LightX2V. Build optional libraries next to the Python modules in the checkout used for inference. Missing libraries leave the corresponding original operation in place.

- **Ascend 910B2C** automatically keeps UVs in face-corner order and uses ordered FP32 pooling and accumulation for texture padding. Set `LIGHTX2V_SF3D_ASCEND_FAST=0` to disable both or `=1` to opt in on another Ascend device.
- **MLU590** enables MLUGraph for fixed inputs, edge and corner geometry optimizations, and optional 1024² host rasterization and BANG C packing. Use one serial request per runner. Set `SF3D_MLU_FAST=0` to restore the previous MLU path. Set any of `SF3D_MLU_GRAPH`, `SF3D_MLU_CORNERS`, `SF3D_MLU_RASTER`, `SF3D_MLU_PACK` or `SF3D_MLU_OVERLAP` to 0 to disable that component.
- **MetaX C500** with 64-lane waves uses the MACA library for six FP32 padding iterations and texture packing with the default deterministic settings, foreground ratio 0.85 and 1024² textures. Set `SF3D_METAX_PACK=0` to disable it.

Run only the commands for your platform before launching inference.

```bash
# MLU590 (G++/OpenMP and cncc)
SF3D_NATIVE=/tmp/sf3d-geometry-build bash lightx2v_platform/ops/sf3d/cambricon_mlu/host/build.sh
bash lightx2v_platform/ops/sf3d/cambricon_mlu/build.sh

# MetaX C500 (mxcc)
MACA_PATH=/opt/maca bash lightx2v_platform/ops/sf3d/metax_cuda/build.sh
```

For the Python API, set `PLATFORM` to `cambricon_mlu`, `metax_cuda` or `ascend_npu` before importing LightX2V. Ascend inference temporarily disables HF32 for convolutions and matrix multiplication and restores both settings on exit.

The input can be RGB or RGBA. Existing alpha is preserved; opaque inputs use background removal. The default foreground ratio is 0.85 and texture resolution is 1024. Use `PYTHON_BIN` to select the interpreter, or `CONFIG_JSON` to override `foreground_ratio`, `bake_resolution` or `tets_path`.
Output includes mesh geometry, UVs, base color and normal textures, roughness and metallic factors. Neural features use BF16; normalization, material distributions, field decoding and geometry keep FP32.

The default seed is 42 and deterministic CUDA reductions are enabled. The NVIDIA and MetaX launchers set `CUBLAS_WORKSPACE_CONFIG=:4096:8`; set it before starting Python when using the shared [Python API](../../docs/EN/source/getting_started/python_api.md).
Licensing: [SF3D license](../../lightx2v/models/networks/sf3d/LICENSE.md), [third-party notices](../../lightx2v/models/networks/sf3d/THIRD_PARTY_LICENSES.txt).
