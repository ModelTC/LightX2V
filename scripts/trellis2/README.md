# TRELLIS.2 image-to-3D

[English](README.md) | [简体中文](README_zh.md)

Generate a mesh and PBR material voxels from one RGB/RGBA image. Run generation through the command line or HTTP service, and save geometry, material voxels, or a textured 3D asset.

Supported modes are `512`, `1024`, `1024_cascade` and `1536_cascade`. Run the following commands from the LightX2V repository root.

## Environment and weights

Install the [LightX2V environment](../../docs/EN/source/getting_started/quickstart.md) for your device, then install this repository with `pip install -e .`. Use the matching PyTorch/torchvision and vendor runtime: CUDA for NVIDIA, Neuware/torch_mlu for MLU, MACA for MetaX, or CANN/torch_npu for Ascend.

All platforms use the TRELLIS.2 Python modules. Clone the source once and set `PYTHONPATH` in each shell that runs inference or starts the HTTP server.

```bash
git clone https://github.com/microsoft/TRELLIS.2.git ../TRELLIS.2
git -C ../TRELLIS.2 checkout --detach 75fbf0183001ed9876c8dbb35de6b68552ee08bd
export TRELLIS2_ROOT="$(cd ../TRELLIS.2 && pwd)"
export PYTHONPATH="${TRELLIS2_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
```

NVIDIA requires FlashAttention 2, FlexGEMM and CuMesh. Textured GLB export additionally requires O-Voxel and nvdiffrast. Install these extensions in the same Python environment, using the CUDA compiler matching PyTorch:

```bash
pip install ninja
git -C "$TRELLIS2_ROOT" submodule update --init --recursive
(cd "$TRELLIS2_ROOT" && bash setup.sh --flash-attn --flexgemm --cumesh --o-voxel --nvdiffrast)
```

MLU mesh hole filling requires the package in [lightx2v_kernel/cambricon_mlu](../../lightx2v_kernel/cambricon_mlu/README.md). Textured GLB baking requires the CUDA export extensions; all platforms can save complete geometry/PBR voxels as NPZ and geometry as PLY.

Download the released model components once. Inference reads local files and does not download weights:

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

The DINOv3 download above is a community copy. Observe each component's model license and retain BiRefNet's Python files alongside its weights. The Transformers loader uses that model code.

The weight root contains `pipeline.json`, `ckpts/`, `base/ckpts/`, `dinov3/` and `rembg/`. Each checkpoint prefix in `ckpts/` needs both its JSON and safetensors file. `pipeline.json` defines the model component paths, sampling defaults and latent normalization; the checkpoint JSON files describe each component's architecture.

For separately stored components, pass `--base_model_path`, `--dino_model_path` or `--rembg_model_path` at CLI/server startup. These resource paths are not request fields.

## Run inference

```bash
export MODEL_PATH="$PWD/weights/trellis2"
export INPUT_PATH="/path/to/object.png"
export SAVE_RESULT_PATH="$PWD/save_results/trellis2/result.glb"
CUDA_VISIBLE_DEVICES=0 bash scripts/trellis2/run_trellis2.sh --pipeline_type 512
```

Select `1024`, `1024_cascade` or `1536_cascade` with the same argument. If omitted, the mode follows `pipeline.json`, normally `1024_cascade`. Cascades sample a 512 shape, predict subdivision coordinates, then sample the high-resolution shape and texture. For `1536_cascade`, `--max_num_tokens` sets the target sparse-coordinate count. The final resolution is reduced in 128-pixel increments until the count is below the target or the resolution reaches 1024; the count may still exceed the target at 1024. The actual resolution is included in NPZ output.

| Platform | Launcher | Visibility variable |
| --- | --- | --- |
| NVIDIA | `scripts/trellis2/run_trellis2.sh` | `CUDA_VISIBLE_DEVICES` |
| MLU | `scripts/platforms/mlu/run_trellis2.sh` | `MLU_VISIBLE_DEVICES` |
| MetaX | `scripts/platforms/metax/run_trellis2.sh` | `MACA_VISIBLE_DEVICES` |
| Ascend | `scripts/platforms/ascend_npu/run_trellis2.sh` | `ASCEND_RT_VISIBLE_DEVICES` |

MLU, MetaX and Ascend launchers save NPZ by default; the NVIDIA launcher defaults to textured GLB. Use `SEED` to change the request seed (default 42). A visible BF16-capable device is required; decoder precision follows the released checkpoint.

Additional request controls:

| Argument | Default | Meaning |
| --- | --- | --- |
| `--max_num_tokens` | `49152` | Sparse-coordinate target used to reduce the resolution of `1536_cascade`; resolution stops decreasing at 1024 |
| `--preprocess_image` / `--no-preprocess_image` | Enabled | Background removal and foreground crop |
| `--sparse_structure_sampler_params` | `{}` | Sparse-structure sampler overrides |
| `--shape_slat_sampler_params` | `{}` | Shape sampler overrides, applied to both cascade passes |
| `--tex_slat_sampler_params` | `{}` | Texture sampler overrides |
| `--decimation_target` | `1000000` | GLB target triangle count |
| `--texture_size` | `2048` | GLB texture-atlas resolution |
| `--remesh` / `--no-remesh` | Disabled | Rebuild mesh topology before texture baking |

Sampler overrides use JSON, for example `--shape_slat_sampler_params '{"steps":12,"guidance_strength":7.5}'`. Omitted values follow `pipeline.json`. With preprocessing disabled, prepare an appropriately cropped input. The image feature encoder converts its input to RGB and ignores alpha. `decimation_target`, `texture_size` and `remesh` affect GLB export only.

## Optional acceleration for 512 inference

Ascend, MLU and MetaX enable request-local acceleration for `pipeline_type="512"` by default. Compatible BF16 SDPA samplers cache image keys and values separately for each condition. The shape and texture decoders reuse sparse neighborhoods when coordinates match. Pass `--no-trellis2_optimize` when launching CLI inference or the HTTP server to disable both optimizations.

Ascend needs no additional build. MLU590 and MetaX C500 can optionally use native kernels. Run only the command for your device from the repository root. Without the corresponding shared library these operations use PyTorch. MLU mesh hole filling still requires the extension listed above.

- MLU590 neighbor lookup with Neuware `cncc` on PATH — `bash lightx2v_kernel/cambricon_mlu/trellis2/build.sh`
- MetaX C500 attention preparation with `MACA_PATH` (default `/opt/maca`) — `bash lightx2v_kernel/metax_cuda/trellis2/build.sh`

## Outputs

- `.glb`: mesh cleaning, decimation, UV unwrapping and PBR texture baking with O-Voxel. Requires the NVIDIA export extensions.
- `.npz`: full, unfiltered geometry and PBR attribute voxels, with their coordinate metadata.
- `.ply`: mesh geometry without texture baking.

Mesh simplification and texture baking can produce different GLB meshes or files across runs, even with the same generation seed. Use NPZ to retain the full geometry and material voxels before simplification and baking.

NPZ fields and in-memory CPU tensors:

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

## HTTP service

Start the HTTP service:

```bash
MODEL_PATH="$PWD/weights/trellis2" CUDA_VISIBLE_DEVICES=0 \
  bash scripts/trellis2/server/start_server.sh
```

Submit a server-local image from another terminal:

```bash
python scripts/trellis2/server/post_reconstruction.py \
  --url http://localhost:8000 --image_path /path/on/server/object.png \
  --pipeline_type 1024_cascade --save_result_path trellis2/result.glb --seed 42
```

Use `POST /v1/tasks/` to submit, `GET /v1/tasks/{task_id}/status` to poll, and `GET /v1/tasks/{task_id}/result` to download the NPZ, PLY or GLB file. Relative output paths are managed by the server. Set `HOST`/`PORT` for the startup script; set `PLATFORM` and the visibility variable for another device.
