# RelayVSR video super-resolution

[English](README.md) | [简体中文](README_zh.md)

## Model downloads

[Official RelayVSR GitHub repository](https://github.com/kopperx/RelayVSR)

- Original 4× model: [kopper/RelayVSR](https://huggingface.co/kopper/RelayVSR)
- Native 2× model trained by LightX2V: [lightx2v/RelayVSR_X2](https://huggingface.co/lightx2v/RelayVSR_X2)

Download both checkpoint files for the selected variant, listed below, into the same model directory.

## Model variants

| `model_cls` | Checkpoints | Default `sr_ratio` | Output contract |
| --- | --- | --- | --- |
| `relayvsr_x4` | RelayVSR HF `wan.safetensors`, `flash.safetensors` | `2.0` | Compute 4x; accept any floating-point `sr_ratio` in `[1, 4]` |
| `relayvsr_x2` | LightX2V HF `wan_x2.safetensors`, `flash_x2.safetensors` | `2.0` | Compute 2x; accept any floating-point `sr_ratio` in `[1, 2]` |

Both entries validate checkpoint formats, scale and architecture, and reject mixed 2x/4x weights.
Both entries reject `size`; output dimensions are determined by the input dimensions and `sr_ratio`.
For ratios below the native scale, the model first performs native inference, then applies the existing bicubic resize with antialiasing. Width and height are rounded down to integer pixels; video dimensions are further rounded down to even values (minimum 2 pixels) for YUV420 encoding.

Configuration filenames distinguish `_x4` from `_x2`; choose the one matching `model_cls`.

## 4× usage

Set the paths in the script, then run from the repository root:

```bash
bash scripts/relayvsr/run_relayvsr_x4_sr.sh
```

The x4 model also supports 2× output: change `--sr_ratio 4` to `--sr_ratio 2` in the script. It computes at 4× internally, then downsizes the result to 2×.

### Single-GPU offload (RTX 4090 series)

In [run_relayvsr_x4_offload.sh](run_relayvsr_x4_offload.sh), set `lightx2v_path` to the repository root, `model_path` to the weights directory and `video_path` to the input video. Adjust `CUDA_VISIBLE_DEVICES` as needed. Run the following command from the repository root.

```bash
bash scripts/relayvsr/run_relayvsr_x4_offload.sh
```

The script uses [configs/relayvsr/4090/relayvsr_x4_offload.json](../../configs/relayvsr/4090/relayvsr_x4_offload.json).

## 2× usage

Set the paths in the script, then run from the repository root:

```bash
bash scripts/relayvsr/run_relayvsr_x2_sr.sh
```

## Execution modes

| Config | Behavior |
| --- | --- |
| `relayvsr_x4.json`, `relayvsr_x2.json` | Weights remain on GPU |
| `4090/relayvsr_x4_offload.json`, `4090/relayvsr_x2_offload.json` | Single GPU with Wan block weight offload and asynchronous double buffering for all Wan self-attention KV layers |
| `relayvsr_x4_sp.json`, `relayvsr_x2_sp.json` | Two-GPU sequence parallelism |

Select the configuration matching `model_cls` through `--config_json` in the script.

All configurations enable compilation and warmup by default. Set `use_compile` and `warmup` to `false` in the selected configuration to disable them.

With `PROFILING_DEBUG_LEVEL=1` or `2`, RelayVSR logs the full `run_pipeline` duration, excluding model loading and startup warmup.

## Serving and requests

Set the repository and model paths, then start a single-GPU server:

```bash
lightx2v_path=/path/to/LightX2V
model_path=/models/RelayVSR

export CUDA_VISIBLE_DEVICES=0
source "${lightx2v_path}/scripts/base/base.sh"

python -m lightx2v.server \
  --model_cls relayvsr_x4 --task sr \
  --model_path "${model_path}" \
  --config_json "${lightx2v_path}/configs/relayvsr/relayvsr_x4.json" \
  --host 0.0.0.0 --port 8000
```

The startup configuration enables compilation and warmup. After model loading and warmup finish, check the service status and submit a 4× request from another terminal. Both input and output paths must be absolute paths accessible on the server:

```bash
curl -fsS http://127.0.0.1:8000/v1/service/status

curl -fsS -X POST http://127.0.0.1:8000/v1/tasks/video/ \
  -H 'Content-Type: application/json' \
  -d '{
    "video_path": "/videos/input.mp4",
    "sr_ratio": 4,
    "save_result_path": "/videos/output_x4.mp4",
    "seed": 42
  }'
```

Submit further requests to the resident server to reuse the loaded model, setting the input path, output path and `seed` for each request. Set `sr_ratio` to `2` for 2× output.
