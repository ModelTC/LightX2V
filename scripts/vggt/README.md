# VGGT-1B reconstruction

[English](README.md) | [简体中文](README_zh.md)

VGGT-1B predicts camera parameters, depth, and 3D point maps from images of the same scene. Run reconstruction and point tracking through the command line or HTTP service on NVIDIA, MLU, MetaX, and Ascend.

Run the commands below from the LightX2V repository root.

## Environment and weights

Complete the [LightX2V environment setup](../../docs/EN/source/getting_started/quickstart.md). VGGT uses BF16 inference and defaults to PyTorch SDPA. Prepare a BF16-capable device and a matching PyTorch/torchvision environment:

| Platform | Runtime prerequisites |
| --- | --- |
| NVIDIA | CUDA-compatible PyTorch and torchvision |
| MLU | Neuware, matching PyTorch/torchvision, and `torch_mlu` |
| MetaX | MACA and its matching PyTorch/torchvision distribution |
| Ascend | CANN, matching PyTorch/torchvision, and `torch_npu` |

Use the vendor-provided PyTorch stack for non-NVIDIA platforms, and install the shared LightX2V dependencies according to the environment guide.

Install VGGT in the Python environment used by the CLI or HTTP server for prediction heads, point tracking, and camera conversion.

```bash
python -m pip install --no-deps "vggt @ git+https://github.com/facebookresearch/vggt.git@a288dd0f14786c93483e45524328726ab7b1b4ce"
```

Download the [VGGT-1B checkpoint](https://huggingface.co/facebook/VGGT-1B):

```bash
hf download facebook/VGGT-1B --include model.pt --local-dir weights/vggt
```

The loader requires `model.pt`. `MODEL_PATH` points to its containing directory, which defaults to `weights/vggt`:

```text
weights/vggt/
└── model.pt
```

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

## Inference

`INPUT_PATH` accepts a single image or an image directory. For multi-view reconstruction, use overlapping views of the same scene. Directory inputs are sorted by filename; supported directory extensions are JPG, JPEG, PNG, and WEBP. The default `crop` mode resizes images to width 518, rounds the height to a multiple of 14, and center-crops heights above 518. Mixed image sizes are padded with white to a common size. `--preprocess_mode pad` resizes the longer side to 518 and pads with white to a square; `square` adds black padding to make the input square before resizing to 518 × 518. No camera parameters or ground-truth files are required.

Set the model, input, and output paths:

```bash
export MODEL_PATH="$PWD/weights/vggt"
export INPUT_PATH="/path/to/images"
export SAVE_RESULT_PATH="$PWD/save_results/vggt/reconstruction.npz"
```

Run the command for your platform:

```bash
# NVIDIA
CUDA_VISIBLE_DEVICES=0 bash scripts/vggt/run_vggt.sh

# MLU
MLU_VISIBLE_DEVICES=0 bash scripts/platforms/mlu/run_vggt.sh

# MetaX
CUDA_VISIBLE_DEVICES=0 MACA_VISIBLE_DEVICES=0 bash scripts/platforms/metax/run_vggt.sh

# Ascend
ASCEND_RT_VISIBLE_DEVICES=0 bash scripts/platforms/ascend_npu/run_vggt.sh
```

| Platform | `PLATFORM` | Device visibility |
| --- | --- | --- |
| NVIDIA | `cuda` | `CUDA_VISIBLE_DEVICES` |
| MLU | `cambricon_mlu` | `MLU_VISIBLE_DEVICES` |
| MetaX | `metax_cuda` | `CUDA_VISIBLE_DEVICES`, `MACA_VISIBLE_DEVICES` |
| Ascend | `ascend_npu` | `ASCEND_RT_VISIBLE_DEVICES` |

The launchers accept these environment variables:

| Variable | Meaning |
| --- | --- |
| `MODEL_PATH` | Directory containing `model.pt` |
| `INPUT_PATH` | Input image or image directory; required |
| `SAVE_RESULT_PATH` | Output NPZ file or GLB scene |
| `SEED` | Request seed; defaults to 42 |

Images are loaded using eight worker threads. The input, output, and seed are request parameters passed by the launcher.

When `SAVE_RESULT_PATH` is unset, NVIDIA, MLU, and MetaX write `save_results/vggt/reconstruction.npz`; Ascend writes `../outputs/vggt/reconstruction.npz`. These paths are relative to the repository root.

## Scene export

Use a `.glb` output path to export a colored point cloud with cameras:

```bash
pip install trimesh matplotlib
SAVE_RESULT_PATH="$PWD/save_results/vggt/scene.glb" \
  CUDA_VISIBLE_DEVICES=0 bash scripts/vggt/run_vggt.sh \
  --prediction_mode "Depthmap and Camera Branch" --conf_thres 50 --mask_black_bg
```

GLB export colors points with the preprocessed images, filters them by confidence percentile and optional background/frame settings, and optionally includes camera meshes. The scene orientation is set using the first camera. These operations affect the GLB scene; the dense predictions in NPZ remain unfiltered.

| Option | Default | Meaning |
| --- | --- | --- |
| `--prediction_mode` | `Depthmap and Camera Branch` | `Pointmap Branch` uses directly predicted 3D points; `Depthmap and Camera Branch` reconstructs points from depth and camera parameters |
| `--preprocess_mode` | `crop` | `crop`: resize and center-crop; `pad`: resize and pad with white; `square`: pad with black before resizing |
| `--query_points` | Unset | Optional JSON `[N,2]` or `[B,N,2]` tracking queries in preprocessed first-frame pixel coordinates |
| `--conf_thres` | `50` | Percentage of low-confidence points to remove, from 0 to 100 |
| `--filter_by_frames` | `all` | All frames, a zero-based index, or `index:filename` |
| `--mask_black_bg`, `--mask_white_bg` | Off | Filter points corresponding to black/white image pixels |
| `--show_cam` / `--no-show_cam` | On | Include or hide camera meshes |
| `--mask_sky` | Off | Filter sky points from the GLB scene using a sky segmentation model |

For sky filtering, prepare its optional dependency and weights explicitly:

```bash
pip install onnxruntime
hf download JianyuanWang/skyseg skyseg.onnx --local-dir weights/skyseg
SAVE_RESULT_PATH="$PWD/save_results/vggt/scene.glb" \
  CUDA_VISIBLE_DEVICES=0 bash scripts/vggt/run_vggt.sh \
  --mask_sky --skyseg_model_path weights/skyseg/skyseg.onnx
```

`--skyseg_model_path` is a startup parameter: it loads the optional sky model once on CPU. Requests select sky filtering with `--mask_sky` and reuse that session. No weights are downloaded during inference. GLB output requires `trimesh` and `matplotlib`.

## HTTP service

Install the repository's HTTP service dependencies as part of environment setup.

Start the server, then submit a request from another terminal:

```bash
MODEL_PATH="$PWD/weights/vggt" CUDA_VISIBLE_DEVICES=0 \
  bash scripts/vggt/server/start_server.sh
```

```bash
python scripts/vggt/server/post_reconstruction.py \
  --url http://localhost:8000 \
  --input_path /path/on/server/to/images \
  --save_result_path vggt/reconstruction.npz \
  --seed 42
```

The launcher accepts `MODEL_PATH`, `PLATFORM`, `HOST`, and `PORT`. It defaults to CUDA, host `0.0.0.0`, and port `8000`. For another platform, set `PLATFORM` and the device visibility variables from the table above.

`input_path` must be accessible to the server. The JSON API also accepts an ordered list of server-local image files. Directory inputs are sorted by filename, as in command-line inference.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| POST | `/v1/tasks/` | Submit a request and receive a task ID |
| GET | `/v1/tasks/{task_id}/status` | Query task status and errors |
| GET | `/v1/tasks/{task_id}/result` | Download the completed NPZ file or GLB scene |

After the task status becomes `completed`, download its result:

```bash
TASK_ID="task-id-returned-by-the-server"
curl "http://localhost:8000/v1/tasks/${TASK_ID}/status"
curl --fail "http://localhost:8000/v1/tasks/${TASK_ID}/result" -o reconstruction.npz
```

Relative output paths are resolved under the server's managed output directory, which defaults to `save_results/server_cache/outputs`. Use a different output path for each request to retain previous results. Specify `.npz` or `.glb`; omitting the suffix adds `.npz`. If `save_result_path` is omitted or `null`, the service saves an NPZ in a unique request directory and makes it downloadable. The downloaded NPZ uses the fields listed under Outputs, with the same format as command-line inference.

For a GLB result, use `--save_result_path vggt/scene.glb`; the client and JSON API accept the scene export options above with the same names and defaults.

To enable sky filtering, start the server with `bash scripts/vggt/server/start_server.sh --skyseg_model_path weights/skyseg/skyseg.onnx`, then submit requests with `--mask_sky`. The model path is fixed at startup and is not accepted in requests.

## Outputs

A `.glb` result contains the filtered colored point cloud and optional camera meshes. A `.npz` result contains the following arrays. `S` is the number of input images; `H` and `W` are the preprocessed dimensions. Saved NPZ arrays omit the batch dimension, and `pose_enc_list` is set to `None`. The model API returns batched `[B,S,...]` tensors and the full list of camera refinement predictions. The default depth GLB branch uses `world_points_from_depth`; `world_points` remains the direct pointmap prediction.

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
| `pose_enc_list` | Scalar `None` | Unset in NPZ; camera refinement predictions are available from the model API |
| `track` | `[S, N, 2]` | Point trajectories, present only when query points are supplied |
| `vis`, `conf` | `[S, N]` | Tracking visibility and confidence, present only with query points |

For point tracking, add `--query_points '[[128,128],[258,258]]'` to the launcher or client. Coordinates refer to the first preprocessed frame. The tracker refines point positions over four iterations.

Read the results with NumPy:

```python
import numpy as np

with np.load("save_results/vggt/reconstruction.npz") as result:
    depth = result["depth"]
    points = result["world_points"]
    depth_points = result["world_points_from_depth"]
    cameras = result["extrinsic"]
    print(depth.shape, points.shape, depth_points.shape, cameras.shape)
```

The `pose_enc_list=None` NPZ entry is an object scalar. If reading that entry, use `np.load(path, allow_pickle=True)` only for trusted results. Other numeric arrays can be read without enabling pickle.

Model project: [facebookresearch/vggt](https://github.com/facebookresearch/vggt). See the [VGGT license](../../lightx2v/models/networks/vggt/LICENSE.txt).
