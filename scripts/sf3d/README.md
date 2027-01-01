# Stable Fast 3D image to 3D

[English](README.md) | [简体中文](README_zh.md)

Turn one RGB or RGBA image into a textured GLB on a single device. SF3D keeps an existing transparency mask and removes the background from opaque images. Run all commands from the LightX2V root.

## Setup and weights

Follow the [quickstart](../../docs/EN/source/getting_started/quickstart.md). On A100, use PyTorch 2.6.0, torchvision 0.21.0, CUDA 12.4 and NumPy 1.26.4. On other devices, keep the vendor builds of PyTorch and torchvision.

```bash
python -m pip install omegaconf==2.3.0 jaxtyping==0.2.31 trimesh==4.4.1 rembg==2.0.57 onnxruntime==1.23.2 pillow-heif
```

| Resource | Default location |
| --- | --- |
| [Stable Fast 3D](https://huggingface.co/stabilityai/stable-fast-3d) | `weights/sf3d/config.yaml` and `weights/sf3d/model.safetensors` |
| Tetrahedral grid | `weights/sf3d/assets/160_tets.npz` |
| [rembg](https://github.com/danielgatis/rembg) background model | `~/.u2net/u2net.onnx`, required before running offline |

### Install the geometry extensions

Extract the camera and geometry functions and copy the grid from the upstream source. Set `MODEL_PATH` first if your weights are elsewhere.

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

In the same shell, choose one build below. Skip compilation if compatible extensions are already installed.

**NVIDIA A100** requires the CUDA toolkit and a C++ compiler. Adjust `TORCH_CUDA_ARCH_LIST` for other NVIDIA devices.

```bash
(cd "$repo/texture_baker" && TORCH_CUDA_ARCH_LIST=8.0 python -m pip install --no-build-isolation .)
(cd "$repo/uv_unwrapper" && python -m pip install --no-build-isolation .)
```

**MLU, MetaX and Ascend** use CPU extensions built with GCC and G++. MLU also requires `onnx==1.17.0` and `onnx2torch==1.5.15`.

```bash
python -m pip install setuptools wheel packaging ninja
builder="$PWD/scripts/sf3d/build_cpu_extension.py"
for extension in texture_baker uv_unwrapper; do
  (cd "$repo/$extension" && python "$builder" && python -m pip install --no-deps dist/*.whl) || break
done
```

## Generate a mesh

This single-device runner does not support CPU offload, framework-level compilation or startup warmup.

Set `PYTHONPATH` in each inference shell and replace `INPUT_PATH` with your image path.

```bash
export PYTHONPATH="$HOME/.local/share/lightx2v/sf3d-ff21fc49${PYTHONPATH:+:$PYTHONPATH}"
export INPUT_PATH=/path/to/object.png
SEED=42 SAVE_RESULT_PATH=save_results/sf3d/result.glb bash scripts/sf3d/run_sf3d.sh
```

Open `save_results/sf3d/result.glb` in a PBR viewer. It contains the mesh, UVs, base color and normal textures, roughness and metallic values. The output path must end in `.glb`.

### Adjust foreground size and texture resolution

The [default configuration](../../configs/sf3d/sf3d.json) uses a foreground ratio of 0.85, a texture resolution of 1024 and seed 42. This example sets the ratio to 0.9 and bakes 512 × 512 textures. Use `tets_path` to override the grid path.

```bash
mkdir -p save_results/sf3d
echo '{"foreground_ratio": 0.9, "bake_resolution": 512}' > save_results/sf3d/custom.json
CONFIG_JSON=save_results/sf3d/custom.json SAVE_RESULT_PATH=save_results/sf3d/small.glb \
bash scripts/sf3d/run_sf3d.sh
```

## Other devices

Keep the same input and weight paths. Choose the launcher for your device and set any overrides before startup.

| Device | Command | Disable optional acceleration |
| --- | --- | --- |
| MLU590 | `bash scripts/platforms/mlu/run_sf3d.sh` | `SF3D_MLU_FAST=0` |
| MetaX C500 | `bash scripts/platforms/metax/run_sf3d.sh` | `SF3D_METAX_PACK=0` |
| Ascend 910B2C | `bash scripts/platforms/ascend_npu/run_sf3d.sh` | `LIGHTX2V_SF3D_ASCEND_FAST=0` |

Run `export SF3D_NATIVE=/tmp/sf3d-geometry-build` when building [host rasterization](../../lightx2v_platform/ops/sf3d/cambricon_mlu/host/build.sh) on MLU590. Other optional builds include [BANG C](../../lightx2v_platform/ops/sf3d/cambricon_mlu/build.sh) on MLU590 and [MACA](../../lightx2v_platform/ops/sf3d/metax_cuda/build.sh) on C500.

[License](../../lightx2v/models/networks/sf3d/LICENSE.md) · [Third-party notices](../../lightx2v/models/networks/sf3d/THIRD_PARTY_LICENSES.txt)
