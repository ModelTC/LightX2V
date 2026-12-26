# VGGT-1B reconstruction

[English](README.md) | [简体中文](README_zh.md)

VGGT-1B encodes one or more views of a scene and combines their features to predict camera parameters, depth and 3D points. Supply points in the first view to track them across the other views.

Run the CLI or start the HTTP service from the LightX2V repository root.

## Environment and weights

Follow the [LightX2V installation guide](../../docs/EN/source/getting_started/quickstart.md). Use a BF16-capable device and a PyTorch/torchvision build that matches its runtime. Install VGGT in the same environment and download the [VGGT-1B checkpoint](https://huggingface.co/facebook/VGGT-1B).

```bash
python -m pip install --no-deps "vggt @ git+https://github.com/facebookresearch/vggt.git@a288dd0f14786c93483e45524328726ab7b1b4ce"
hf download facebook/VGGT-1B --include model.pt --local-dir weights/vggt
```

`MODEL_PATH` defaults to `weights/vggt`. If you store the weights elsewhere, set it to the directory containing `model.pt`.

## Basic inference

### Reconstruct a scene

Set `INPUT_PATH` to an image or a directory of overlapping views. The directory reader loads JPG, JPEG, PNG and WEBP files in filename order. The examples below reuse this path.

```bash
export INPUT_PATH="/path/to/images"
SAVE_RESULT_PATH="$PWD/save_results/vggt/reconstruction.npz" \
  CUDA_VISIBLE_DEVICES=0 bash scripts/vggt/run_vggt.sh
```

The example saves camera parameters, depth and point maps to `save_results/vggt/reconstruction.npz`. Set `SEED` to change the request seed (default `42`).

### Platform launchers

For another device, use the corresponding script and device variable below. For HTTP, set `PLATFORM` and the device variable before starting the server.

| Platform | Runtime | CLI script | `PLATFORM` | Device visibility |
| --- | --- | --- | --- | --- |
| NVIDIA | CUDA | [`scripts/vggt/run_vggt.sh`](../../scripts/vggt/run_vggt.sh) | `cuda` | `CUDA_VISIBLE_DEVICES` |
| MLU | Neuware + `torch_mlu` | [`scripts/platforms/mlu/run_vggt.sh`](../../scripts/platforms/mlu/run_vggt.sh) | `cambricon_mlu` | `MLU_VISIBLE_DEVICES` |
| MetaX | MACA | [`scripts/platforms/metax/run_vggt.sh`](../../scripts/platforms/metax/run_vggt.sh) | `metax_cuda` | `CUDA_VISIBLE_DEVICES` / `MACA_VISIBLE_DEVICES` |
| Ascend | CANN + `torch_npu` | [`scripts/platforms/ascend_npu/run_vggt.sh`](../../scripts/platforms/ascend_npu/run_vggt.sh) | `ascend_npu` | `ASCEND_RT_VISIBLE_DEVICES` |

Without `SAVE_RESULT_PATH`, Ascend writes to `../outputs/vggt/reconstruction.npz` relative to the repository root. Other platforms use the path shown above.

## Reconstruction, tracking and export

| Task | Option | Result |
| --- | --- | --- |
| Reconstruct a scene | `--preprocess_mode crop` (default), `pad` or `square` | Camera parameters, depth and point maps in NPZ |
| Track points | `--query_points` | `track`, `vis` and `conf` in NPZ |
| Export a colored point cloud | Set `SAVE_RESULT_PATH` to a `.glb` file | GLB scene with optional cameras |
| Filter the background | `--mask_black_bg`, `--mask_white_bg` or `--mask_sky` | Filtered GLB scene |

`crop` resizes the width to 518, rounds the height to a multiple of 14 and center-crops heights above 518. `pad` resizes the longer side to 518 and adds white padding. `square` centers the image on a black square before resizing to 518 × 518.

### Track points

Use multiple views. Specify pixel coordinates in the first preprocessed image as JSON `[N, 2]` in `(x, y)` order. This example tracks two points on a 518 × 518 image.

```bash
SAVE_RESULT_PATH="$PWD/save_results/vggt/tracks.npz" \
  bash scripts/vggt/run_vggt.sh --preprocess_mode square \
  --query_points '[[128,128],[258,258]]'
```

```python
import numpy as np

with np.load("save_results/vggt/tracks.npz") as result:
    print(result["track"][:, 0], result["vis"][:, 0], result["conf"][:, 0])
```

### Export a GLB scene

```bash
python -m pip install trimesh matplotlib
SAVE_RESULT_PATH="$PWD/save_results/vggt/scene.glb" \
  CUDA_VISIBLE_DEVICES=0 bash scripts/vggt/run_vggt.sh \
  --prediction_mode "Depthmap and Camera Branch" --conf_thres 50 --mask_black_bg
```

These options only affect GLB export. The NPZ keeps unfiltered predictions.

| Option | Default | Meaning |
| --- | --- | --- |
| `--prediction_mode` | `Depthmap and Camera Branch` | `Pointmap Branch` uses directly predicted 3D points. `Depthmap and Camera Branch` reconstructs points from depth and camera parameters |
| `--conf_thres` | `50` | Percentage of low-confidence points to remove, from 0 to 100 |
| `--filter_by_frames` | `all` | All frames, a zero-based index, or `index:filename` |
| `--mask_black_bg`, `--mask_white_bg` | Off | Filter points corresponding to black/white image pixels |
| `--show_cam` / `--no-show_cam` | On | Include or hide camera meshes |
| `--mask_sky` | Off | Filter sky points from the GLB scene using a sky segmentation model |

## HTTP service

Start the server in one terminal. `HOST` and `PORT` default to `0.0.0.0` and `8000`.

```bash
MODEL_PATH="$PWD/weights/vggt" CUDA_VISIBLE_DEVICES=0 bash scripts/vggt/server/start_server.sh
```

In another terminal, submit a path the server can read. The output path is relative to the server's output directory.

```bash
python scripts/vggt/server/post_reconstruction.py \
  --url http://localhost:8000 --input_path /path/on/server/images \
  --save_result_path vggt/reconstruction.npz --seed 42
```

Copy the `task_id` returned by `POST /v1/tasks/`. Check the status and run the download command once it is `completed`.

```bash
TASK_ID="your-task-id"
curl --fail "http://localhost:8000/v1/tasks/${TASK_ID}/status"
curl --fail "http://localhost:8000/v1/tasks/${TASK_ID}/result" -o reconstruction.npz
```

For tracking, pass `--query_points` to the client. For a GLB scene, use `--save_result_path vggt/scene.glb` and download the result as `scene.glb`.

## Advanced features

### Sky filtering

Install the GLB dependencies above, then prepare the sky segmentation model.

```bash
python -m pip install onnxruntime
hf download JianyuanWang/skyseg skyseg.onnx --local-dir weights/skyseg
SAVE_RESULT_PATH="$PWD/save_results/vggt/scene.glb" \
  CUDA_VISIBLE_DEVICES=0 bash scripts/vggt/run_vggt.sh \
  --mask_sky --skyseg_model_path weights/skyseg/skyseg.onnx
```

For HTTP, pass `--skyseg_model_path weights/skyseg/skyseg.onnx` to `start_server.sh` and `--mask_sky` to the client.

### Optional platform acceleration

Build only the kernels you need. Set the variables in the terminal that launches inference or the HTTP server. Use absolute paths to trusted shared libraries. With these variables unset, VGGT uses the platform's built-in operations.

**MLU590** supports a 2D RoPE kernel. Follow the [MLU build instructions](../../lightx2v_kernel/cambricon_mlu/vggt/README.md) to compile it with `cncc` and set `LIGHTX2V_VGGT_MLU_KERNEL`.

**MetaX C500** supports RoPE and scaled residual addition. Five 518 × 518 views also support fused upsampling and depth unprojection. Set `MACA_PATH` first if MACA is installed outside its default directory.

```bash
bash lightx2v_kernel/metax_cuda/vggt/build.sh
export LIGHTX2V_VGGT_METAX_KERNEL="$PWD/lightx2v_kernel/metax_cuda/vggt/vggt_c500.so"
```

**Ascend** selects `torch_npu` fused attention automatically for supported five-view layouts. On Ascend 910B2C, you can also build a DPT interpolation kernel for square feature maps of sizes 148 → 296 and 296 → 518. Set `CANN_ENV` to your CANN environment script.

```bash
CANN_ENV=/path/to/cann/set_env.sh bash lightx2v_kernel/ascend_npu/vggt/build.sh
export LIGHTX2V_VGGT_ASCEND_KERNEL="$PWD/lightx2v_kernel/ascend_npu/vggt/resize.so"
```

## Outputs

In an NPZ file, `S` is the number of views, `H` and `W` are the preprocessed image dimensions, and `N` is the number of query points.

| Field | Shape | Meaning |
| --- | --- | --- |
| `pose_enc` | `[S, 9]` | Translation, quaternion, and field of view |
| `extrinsic` | `[S, 3, 4]` | World-to-camera matrices |
| `intrinsic` | `[S, 3, 3]` | Camera intrinsics for the resized images |
| `depth` | `[S, H, W, 1]` | Depth maps |
| `world_points` | `[S, H, W, 3]` | 3D point maps in world coordinates |
| `world_points_from_depth` | `[S, H, W, 3]` | Depth unprojected into world coordinates with the predicted cameras |
| `images` | `[S, 3, H, W]` | Preprocessed RGB images in [0, 1], used to color the point cloud |
| `depth_conf`, `world_points_conf` | `[S, H, W]` | Prediction confidence |
| `track` | `[S, N, 2]` | Point trajectories, present only when query points are supplied |
| `vis`, `conf` | `[S, N]` | Tracking visibility and confidence, present only with query points |

Read the reconstruction with NumPy.

```python
import numpy as np

with np.load("save_results/vggt/reconstruction.npz") as result:
    depth = result["depth"]
    points = result["world_points"]
    depth_points = result["world_points_from_depth"]
    cameras = result["extrinsic"]
    print(depth.shape, points.shape, depth_points.shape, cameras.shape)
```

The `pose_enc_list` entry stores `None`. Read numeric arrays by name as shown above.

Model project: [facebookresearch/vggt](https://github.com/facebookresearch/vggt). See the [VGGT license](../../lightx2v/models/networks/vggt/LICENSE.txt).
