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

`INPUT_PATH` accepts a single image or an image directory. For multi-view reconstruction, use overlapping views of the same scene. Directory inputs are sorted by filename; supported directory extensions are JPG, JPEG, PNG, and WEBP. Images are padded to square and resized to 518 × 518. No camera parameters or ground-truth files are required.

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

Each launcher selects its platform and configuration:

| Platform | Default configuration |
| --- | --- |
| NVIDIA | `configs/vggt/vggt_recon_bf16.json` |
| MLU | `configs/platforms/mlu/vggt_recon_bf16.json` |
| MetaX | `configs/platforms/metax/vggt_recon_bf16.json` |
| Ascend | `configs/platforms/ascend_npu/vggt_recon_bf16.json` |

The launchers accept these environment variables:

| Variable | Meaning |
| --- | --- |
| `MODEL_PATH` | Directory containing `model.pt` |
| `INPUT_PATH` | Input image or image directory; required |
| `SAVE_RESULT_PATH` | Output NPZ file |
| `CONFIG_JSON` | Override the default configuration path |
| `SEED` | Request seed; defaults to 42 |

The JSON field `preprocess_workers` controls image-loading threads. The input, output, and seed are request parameters passed by the launcher.

When `SAVE_RESULT_PATH` is unset, NVIDIA, MLU, and MetaX write `save_results/vggt/reconstruction.npz`; Ascend writes `../outputs/vggt/reconstruction.npz`. These paths are relative to the repository root.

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

The launcher accepts `MODEL_PATH`, `CONFIG_JSON`, `PLATFORM`, `HOST`, and `PORT`. It defaults to CUDA, host `0.0.0.0`, and port `8000`. For another platform, set `PLATFORM`, its device visibility variable, and the corresponding `CONFIG_JSON` from the table above.

`input_path` must be accessible to the server. The JSON API also accepts an ordered list of server-local image files. Directory inputs are sorted by filename, as in command-line inference.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| POST | `/v1/tasks/reconstruction/` | Submit a request and receive a task ID |
| GET | `/v1/tasks/{task_id}/status` | Query task status and errors |
| GET | `/v1/tasks/{task_id}/result` | Download the completed NPZ file |

After the task status becomes `completed`, download its result:

```bash
TASK_ID="task-id-returned-by-the-server"
curl "http://localhost:8000/v1/tasks/${TASK_ID}/status"
curl --fail "http://localhost:8000/v1/tasks/${TASK_ID}/result" -o reconstruction.npz
```

Relative output paths are resolved under the server's managed output directory, which defaults to `save_results/server_cache/outputs`. Use a different output path for each request to retain previous results. Specify a `.npz` filename or omit the suffix to have it added. As with other task APIs, omitting `save_result_path` or setting it to `null` runs inference without saving a downloadable file. The NPZ fields are the same as in command-line inference.

## Outputs

The NPZ file contains the following arrays. `S` is the number of input images; `H = W = 518`.

| Field | Shape | Meaning |
| --- | --- | --- |
| `pose_enc` | `[1, S, 9]` | Translation, quaternion, and field of view |
| `extrinsics` | `[1, S, 3, 4]` | World-to-camera matrices |
| `intrinsics` | `[1, S, 3, 3]` | Camera intrinsics for the resized images |
| `depth` | `[1, S, H, W, 1]` | Depth maps |
| `world_points` | `[1, S, H, W, 3]` | 3D point maps in world coordinates |
| `depth_conf`, `world_points_conf` | `[1, S, H, W]` | Prediction confidence |
| `original_coords` | `[S, 6]` | Content box in the resized image, followed by original width and height |

Read the results with NumPy:

```python
import numpy as np

with np.load("save_results/vggt/reconstruction.npz") as result:
    depth = result["depth"][0]
    points = result["world_points"][0]
    cameras = result["extrinsics"][0]
    print(depth.shape, points.shape, cameras.shape)
```

Upstream: [facebookresearch/vggt](https://github.com/facebookresearch/vggt). See the [VGGT license](../../lightx2v/models/networks/vggt/LICENSE.txt).
