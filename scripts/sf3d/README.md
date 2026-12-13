# Stable Fast 3D single-image inference

[English](README.md) | [简体中文](README_zh.md)

Convert one image into a textured GLB on one NVIDIA A100. Run commands from the LightX2V repository root.

## Environment and model inputs

Complete the [LightX2V environment setup](../../docs/EN/source/getting_started/quickstart.md). The validated runtime uses PyTorch 2.6.0 / CUDA 12.4, torchvision 0.21.0 and NumPy 1.26.4.
Install the image/mesh dependencies in that environment:

```bash
python -m pip install omegaconf==2.3.0 jaxtyping==0.2.31 trimesh==4.4.1 rembg==2.0.57 onnxruntime==1.23.2 pillow-heif
```

Build the two geometry extensions from the [official SF3D source](https://github.com/Stability-AI/stable-fast-3d), using a CUDA toolkit and C++ compiler. Existing installations can be reused:

```bash
git clone https://github.com/Stability-AI/stable-fast-3d.git /tmp/sf3d-geometry-build
git -C /tmp/sf3d-geometry-build checkout ff21fc491b4dc5314bf6734c7c0dabd86b5f5bb2
(cd /tmp/sf3d-geometry-build/texture_baker && TORCH_CUDA_ARCH_LIST=8.0 python -m pip install --no-build-isolation .)
(cd /tmp/sf3d-geometry-build/uv_unwrapper && python -m pip install --no-build-isolation .)
```

Prepare [stabilityai/stable-fast-3d](https://huggingface.co/stabilityai/stable-fast-3d) locally with `config.yaml` and `model.safetensors`. The checkpoint includes DINOv2 and OpenCLIP image weights.
Supply the official tetrahedral grid at `MODEL_PATH/assets/160_tets.npz`; reuse an existing copy or download it:

```bash
mkdir -p /path/to/stable-fast-3d/assets
curl --fail --location https://raw.githubusercontent.com/Stability-AI/stable-fast-3d/ff21fc491b4dc5314bf6734c7c0dabd86b5f5bb2/load/tets/160_tets.npz --output /path/to/stable-fast-3d/assets/160_tets.npz
```

For background removal, rembg needs its `u2net.onnx` model in `~/.u2net`; prepare it before running offline.

## Inference

```bash
MODEL_PATH=/path/to/stable-fast-3d \
INPUT_PATH=/path/to/one-image.png \
SEED=42 SAVE_RESULT_PATH=save_results/sf3d/result.glb \
bash scripts/sf3d/run_sf3d.sh
```

The input can be RGB or RGBA. Existing alpha is preserved; opaque inputs use background removal. The default foreground ratio is 0.85 and texture resolution is 1024. Use `PYTHON_BIN` to select the interpreter, or `CONFIG_JSON` to override `foreground_ratio`, `bake_resolution` or `tets_path`.
Output includes mesh geometry, UVs, base color and normal textures, roughness and metallic factors. Neural features use BF16; normalization, material distributions, field decoding and geometry keep FP32.

The default seed is 42 and deterministic CUDA reductions are enabled. The launcher sets `CUBLAS_WORKSPACE_CONFIG=:4096:8`; set it before starting Python when using the shared [Python API](../../docs/EN/source/getting_started/python_api.md).
Licensing: [SF3D license](../../lightx2v/models/networks/sf3d/LICENSE.md), [third-party notices](../../lightx2v/models/networks/sf3d/THIRD_PARTY_LICENSES.txt).
