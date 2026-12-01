# VGGT-1B reconstruction

[English](README.md) | [简体中文](README_zh.md)

VGGT-1B predicts camera parameters, depth, and 3D point maps from images of the same scene. This integration uses LightX2V's runner and registered operators to provide a common inference entry for NVIDIA, MLU, MetaX, and Ascend, with device-specific implementations selected by the platform layer.

Run the commands below from the LightX2V repository root.

## Environment and weights

Complete the [LightX2V environment setup](../../docs/EN/source/getting_started/quickstart.md). VGGT runs BF16 inference with PyTorch SDPA. Prepare a BF16-capable device and a matching PyTorch/torchvision environment:

| Platform | Runtime prerequisites |
| --- | --- |
| NVIDIA | CUDA-compatible PyTorch and torchvision |
| MLU | Neuware, matching PyTorch/torchvision, and `torch_mlu` |
| MetaX | MACA and its matching PyTorch/torchvision distribution |
| Ascend | CANN, matching PyTorch/torchvision, and `torch_npu` |

Use the vendor-provided PyTorch stack for non-NVIDIA platforms, and install the shared LightX2V dependencies according to the environment guide.

Download the official [VGGT-1B checkpoint](https://huggingface.co/facebook/VGGT-1B):

```bash
hf download facebook/VGGT-1B --include model.pt --local-dir weights/vggt
```

The loader requires `model.pt`. `MODEL_PATH` points to its containing directory, which defaults to `weights/vggt`:

```text
weights/vggt/
└── model.pt
```

## Inference

`INPUT_PATH` accepts a single image or an image directory. For multi-view reconstruction, use overlapping views of the same scene. Directory inputs are sorted by filename; supported directory extensions are JPG, JPEG, PNG, and WEBP. The default preprocessing matches the official demo: resize to width 518 with height divisible by 14, center-crop heights above 518, and pad mixed image sizes with white. `--preprocess_mode pad` selects the official square padding mode; `square` selects its separate center-padding helper. No camera parameters or ground-truth files are required.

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

Each launcher selects its device backend. VGGT uses defaults defined in code and does not accept a configuration file.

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

Image loading uses eight worker threads, fixed in the runner. The input, output, and seed are request parameters passed by the launcher.

When `SAVE_RESULT_PATH` is unset, NVIDIA, MLU, and MetaX write `save_results/vggt/reconstruction.npz`; Ascend writes `../outputs/vggt/reconstruction.npz`. These paths are relative to the repository root.

## Scene export

Use a `.glb` output path to export a colored point cloud with cameras:

```bash
pip install trimesh matplotlib
SAVE_RESULT_PATH="$PWD/save_results/vggt/scene.glb" \
  CUDA_VISIBLE_DEVICES=0 bash scripts/vggt/run_vggt.sh \
  --prediction_mode "Depthmap and Camera Branch" --conf_thres 50 --mask_black_bg
```

The export follows VGGT's visualization: RGB colors from the preprocessed images, confidence percentile filtering, optional background/frame filtering, camera meshes, and alignment to the first camera. These operations affect the GLB scene; the dense predictions in NPZ remain unfiltered.

| Option | Default | Meaning |
| --- | --- | --- |
| `--prediction_mode` | `Depthmap and Camera Branch` | Official GUI choices: `Pointmap Branch` or `Depthmap and Camera Branch` |
| `--preprocess_mode` | `crop` | Official `crop`/`pad` preprocessing, or its separate `square` helper |
| `--query_points` | Unset | Optional JSON `[N,2]` or `[B,N,2]` tracking queries in preprocessed first-frame pixel coordinates |
| `--conf_thres` | `50` | Percentage of low-confidence points to remove, from 0 to 100 |
| `--filter_by_frames` | `all` | All frames, a zero-based index, or `index:filename` |
| `--mask_black_bg`, `--mask_white_bg` | Off | Remove black/white image pixels |
| `--show_cam` / `--no-show_cam` | On | Include or hide camera meshes |
| `--mask_sky` | Off | Remove sky using the original optional sky segmentation model |

For sky filtering, prepare its optional dependency and weights explicitly:

```bash
pip install onnxruntime
hf download JianyuanWang/skyseg skyseg.onnx --local-dir weights/skyseg
SAVE_RESULT_PATH="$PWD/save_results/vggt/scene.glb" \
  CUDA_VISIBLE_DEVICES=0 bash scripts/vggt/run_vggt.sh \
  --mask_sky --skyseg_model_path weights/skyseg/skyseg.onnx
```

`--skyseg_model_path` is a startup parameter: it loads the optional sky model once on CPU. Requests select sky filtering with `--mask_sky` and reuse that session. No weights are downloaded during inference. NPZ output only needs the existing inference dependencies; GLB output additionally needs `trimesh` and `matplotlib`.

## HTTP service

The service reuses LightX2V's task queue, inference worker, and runner. Install the repository's server dependencies as part of environment setup.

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

Relative output paths are resolved under the server's managed output directory, which defaults to `save_results/server_cache/outputs`. Use a different output path for each request to retain previous results. Specify `.npz` or `.glb`; omitting the suffix adds `.npz`. If `save_result_path` is omitted or `null`, the shared HTTP worker saves an NPZ in a unique request directory and makes it downloadable. The NPZ fields match the official `demo_gradio.run_model` result and are the same as in command-line inference.

VGGT uses the shared `POST /v1/tasks/` endpoint and file-output handling. CLI and HTTP fields are generated from the same model request definition. For a GLB result, use `--save_result_path vggt/scene.glb`; the client and JSON API accept the scene export options above with the same names and defaults.

To enable sky filtering, start the server with `bash scripts/vggt/server/start_server.sh --skyseg_model_path weights/skyseg/skyseg.onnx`, then submit requests with `--mask_sky`. The model path is fixed at startup and is not accepted in requests.

## Outputs

A `.glb` result contains the filtered colored point cloud and optional camera meshes. A `.npz` result contains the following arrays. `S` is the number of input images; `H` and `W` are the preprocessed dimensions. NPZ follows the official demo: tensors lose the batch dimension, camera keys are singular, and `pose_enc_list` is saved as `None`. The model API itself retains the original `[B,S,...]` tensors and the full camera iteration list. The default depth GLB branch uses `world_points_from_depth`; `world_points` remains the direct pointmap prediction.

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
| `pose_enc_list` | Scalar `None` | Official demo placeholder; camera iterations are available from the model API |
| `track` | `[S, N, 2]` | Point trajectories, present only when query points are supplied |
| `vis`, `conf` | `[S, N]` | Tracking visibility and confidence, present only with query points |

For point tracking, add `--query_points '[[128,128],[258,258]]'` to the launcher or client. Coordinates refer to the first preprocessed frame. Tracking uses the original four refinement iterations and checkpoint parameters.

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

The official `pose_enc_list=None` NPZ entry is an object scalar. If reading that entry, use `np.load(path, allow_pickle=True)` only for trusted results. Other numeric arrays can be read without enabling pickle.

Upstream: [facebookresearch/vggt](https://github.com/facebookresearch/vggt). See the [VGGT license](../../lightx2v/models/networks/vggt/LICENSE.txt).
