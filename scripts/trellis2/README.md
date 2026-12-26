# TRELLIS.2 image-to-3D

[English](README.md) | [简体中文](README_zh.md)

TRELLIS.2 removes the background from a single RGB or RGBA image and encodes the foreground. It samples a sparse structure, shape and texture in sequence, then decodes them into a mesh and PBR material voxels.

Run the CLI or start the HTTP service from the LightX2V repository root.

## Environment and weights

### Install dependencies

Follow the [LightX2V installation guide](../../docs/EN/source/getting_started/quickstart.md) and install the repository with `python -m pip install -e .`. Use a BF16-capable device and compatible PyTorch and torchvision builds.

All platforms use the TRELLIS.2 Python modules. Clone the source once and set `PYTHONPATH` in each shell that runs inference or starts the HTTP server.

```bash
git clone https://github.com/microsoft/TRELLIS.2.git ../TRELLIS.2
git -C ../TRELLIS.2 checkout --detach 75fbf0183001ed9876c8dbb35de6b68552ee08bd
export TRELLIS2_ROOT="$(cd ../TRELLIS.2 && pwd)"
export PYTHONPATH="${TRELLIS2_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
```

**NVIDIA** requires FlashAttention 2, FlexGEMM and CuMesh. Build them with the CUDA toolkit matching PyTorch.

```bash
python -m pip install ninja
(cd "$TRELLIS2_ROOT" && bash setup.sh --flash-attn --flexgemm --cumesh)
```

**MLU** requires the [mesh hole-filling extension](../../lightx2v_kernel/cambricon_mlu/README.md).

### Download weights

The runner loads both 512 and 1024 checkpoints at startup. Download all four components even for a 512 run.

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

The DINOv3 download is a community copy. Follow each component's license. Transformers runs the BiRefNet model code, so use a trusted source and keep the Python files alongside the weights.

`MODEL_PATH` defaults to `weights/trellis2`, which contains `pipeline.json`, `ckpts/`, `base/ckpts/`, `dinov3/` and `rembg/`. Keep the JSON and safetensors files for each checkpoint together. To use separate directories, pass `--base_model_path`, `--dino_model_path` or `--rembg_model_path` at CLI or server startup.

## Basic inference

### Generate a mesh and material voxels

Set `INPUT_PATH` to one image. The following examples reuse this path. Set `SEED` to change the seed (default `42`).

```bash
export INPUT_PATH="/path/to/object.png"
SAVE_RESULT_PATH="$PWD/save_results/trellis2/result.npz" \
  bash scripts/trellis2/run_trellis2.sh --pipeline_type 512
```

The example writes `save_results/trellis2/result.npz` on all supported platforms. Set the output suffix explicitly. If `SAVE_RESULT_PATH` is unset, the NVIDIA launcher defaults to GLB and requires the export extensions below. The other launchers default to NPZ.

### Platform launchers

For another device, use the corresponding script and device variable below. For HTTP, set `PLATFORM` and the device variable before starting the server.

| Platform | Runtime | CLI script | `PLATFORM` | Device visibility |
| --- | --- | --- | --- | --- |
| NVIDIA | CUDA | [`scripts/trellis2/run_trellis2.sh`](../../scripts/trellis2/run_trellis2.sh) | `cuda` | `CUDA_VISIBLE_DEVICES` |
| MLU | Neuware + `torch_mlu` | [`scripts/platforms/mlu/run_trellis2.sh`](../../scripts/platforms/mlu/run_trellis2.sh) | `cambricon_mlu` | `MLU_VISIBLE_DEVICES` |
| MetaX | MACA | [`scripts/platforms/metax/run_trellis2.sh`](../../scripts/platforms/metax/run_trellis2.sh) | `metax_cuda` | `MACA_VISIBLE_DEVICES` |
| Ascend | CANN + `torch_npu` | [`scripts/platforms/ascend_npu/run_trellis2.sh`](../../scripts/platforms/ascend_npu/run_trellis2.sh) | `ascend_npu` | `ASCEND_RT_VISIBLE_DEVICES` |

## Generation modes and export

### Choose a resolution

| `--pipeline_type` | Shape generation |
| --- | --- |
| `512` | Generate directly at 512 |
| `1024` | Generate directly at 1024 |
| `1024_cascade` | Refine a 512 shape at 1024 |
| `1536_cascade` | Refine a 512 shape at up to 1536, adjusting the resolution based on the coordinate count |

If omitted, `--pipeline_type` follows `pipeline.json` (typically `1024_cascade`). For high-resolution generation, choose one of these commands.

```bash
SAVE_RESULT_PATH="$PWD/save_results/trellis2/1024.npz" \
  bash scripts/trellis2/run_trellis2.sh --pipeline_type 1024

SAVE_RESULT_PATH="$PWD/save_results/trellis2/1024_cascade.npz" \
  bash scripts/trellis2/run_trellis2.sh --pipeline_type 1024_cascade

SAVE_RESULT_PATH="$PWD/save_results/trellis2/1536_cascade.npz" \
  bash scripts/trellis2/run_trellis2.sh --pipeline_type 1536_cascade --max_num_tokens 49152
```

In `1536_cascade`, the resolution drops in steps of 128 until the sparse coordinate count falls below `--max_num_tokens` (default `49152`) or the resolution reaches 1024. At 1024 the count can still exceed the target. Read `resolution` from the NPZ to check the actual size.

### Save geometry as PLY

Use PLY for vertices and triangle faces without baked textures.

```bash
SAVE_RESULT_PATH="$PWD/save_results/trellis2/mesh.ply" \
  bash scripts/trellis2/run_trellis2.sh --pipeline_type 512
```

### Export a textured GLB on NVIDIA

Install O-Voxel and nvdiffrast once in the inference environment. The exporter simplifies the mesh, unwraps UVs and bakes PBR textures.

```bash
git -C "$TRELLIS2_ROOT" submodule update --init --recursive
(cd "$TRELLIS2_ROOT" && bash setup.sh --o-voxel --nvdiffrast)

SAVE_RESULT_PATH="$PWD/save_results/trellis2/result.glb" \
  bash scripts/trellis2/run_trellis2.sh --pipeline_type 512 \
  --decimation_target 1000000 --texture_size 2048
```

`--decimation_target` sets the target triangle count and `--texture_size` sets the texture resolution. Add `--remesh` to rebuild the mesh topology before baking. These options only affect GLB export. Simplification and baking can yield different GLB files even with the same seed. Use NPZ to keep the original geometry and material voxels.

## HTTP service

Start the server in one terminal. `HOST` and `PORT` default to `0.0.0.0` and `8000`.

```bash
MODEL_PATH="$PWD/weights/trellis2" CUDA_VISIBLE_DEVICES=0 bash scripts/trellis2/server/start_server.sh
```

In another terminal, submit a path the server can read. The output path is relative to the server's output directory.

```bash
python scripts/trellis2/server/post_reconstruction.py \
  --url http://localhost:8000 --image_path /path/on/server/object.png --pipeline_type 512 \
  --save_result_path trellis2/result.npz --seed 42
```

Copy the `task_id` returned by `POST /v1/tasks/`. Check the status and run the download command once it is `completed`.

```bash
TASK_ID="your-task-id"
curl --fail "http://localhost:8000/v1/tasks/${TASK_ID}/status"
curl --fail "http://localhost:8000/v1/tasks/${TASK_ID}/result" -o result.npz
```

## Advanced features

### Preprocessing and sampling

Background removal and cropping are enabled by default. Use `--no-preprocess_image` for an already cropped image. The encoder converts it to RGB and ignores alpha when preprocessing is disabled.

Pass sampler settings as JSON with `--sparse_structure_sampler_params`, `--shape_slat_sampler_params` or `--tex_slat_sampler_params`. For example, append `--shape_slat_sampler_params '{"steps":12,"guidance_strength":7.5}'` to set shape sampling for both cascade passes. Other settings follow `pipeline.json`.

### Acceleration for 512 inference

Ascend, MLU and MetaX enable sampler and decoder optimizations by default in `512` mode. To disable them, pass `--no-trellis2_optimize` when launching inference or starting the server.

Ascend needs no additional build. MLU590 and MetaX C500 can optionally use native kernels. Run only the command for your device from the repository root. Without the corresponding shared library these operations use PyTorch. MLU mesh hole filling still requires the extension listed above.

- MLU590 neighbor lookup with Neuware `cncc` on PATH — `bash lightx2v_kernel/cambricon_mlu/trellis2/build.sh`
- MetaX C500 attention preparation with `MACA_PATH` (default `/opt/maca`) — `bash lightx2v_kernel/metax_cuda/trellis2/build.sh`

## Read the NPZ output

The arrays below describe a mesh with `V` vertices, `F` triangles and `N` material voxels. To check a cascade run, replace `result.npz` with the corresponding filename, such as `1536_cascade.npz`.

```python
import numpy as np

with np.load("save_results/trellis2/result.npz") as result:
    print("Resolution:", result["resolution"].item())
    print("Mesh:", result["vertices"].shape, result["faces"].shape)
    print("PBR voxels:", result["texture_coords"].shape, result["texture_attrs"].shape)
```

| Field | Shape | Meaning |
| --- | --- | --- |
| `vertices` | `[V,3]` | Mesh vertices after hole filling |
| `faces` | `[F,3]` | Triangle indices |
| `texture_coords` | `[N,4]` | Sparse voxel coordinates, including the leading batch index |
| `texture_attrs` | `[N,6]` | Base RGB, metallic, roughness and alpha, in that order |
| `resolution` | scalar | Actual generated resolution |
| `voxel_size` | scalar | Voxel edge length in world coordinates |
| `origin` | `[3]` | Voxel origin, `[-0.5,-0.5,-0.5]` |
| `voxel_shape` | `[5]` | Batch, attribute channels and three spatial extents |
| `pbr_layout` | `[4,2]` | Half-open channel ranges for RGB, metallic, roughness and alpha |
