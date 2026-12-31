# Wan2.2

[English](README.md) | [简体中文](README_zh.md)

Set `lightx2v_path`, `model_path`, and `CUDA_VISIBLE_DEVICES` in the selected script. Commands below use repository-relative paths; absolute script paths also work.

## Environment and weights

Complete the [environment setup](../../docs/EN/source/getting_started/quickstart.md).
Download only the models and additional weights needed for the selected task:

```bash
hf download Wan-AI/Wan2.2-T2V-A14B --local-dir Wan-AI/Wan2.2-T2V-A14B
hf download Wan-AI/Wan2.2-I2V-A14B --local-dir Wan-AI/Wan2.2-I2V-A14B

hf download lightx2v/Wan2.2-Distill-Models --local-dir lightx2v/Wan2.2-Distill-Models
hf download lightx2v/Wan2.2-Distill-Loras --local-dir lightx2v/Wan2.2-Distill-Loras
```

Keep `model_path` pointed at the complete base model directory. Set the checkpoint
and LoRA paths in the selected JSON to the downloaded local files.

## Basic tasks

| Task | Script | Model weights |
| --- | --- | --- |
| MoE text-to-video | `run_wan22_t2v.sh` | Wan2.2-T2V-A14B |
| MoE image-to-video | `run_wan22_i2v.sh` | Wan2.2-I2V-A14B |
| MoE first/last-frame-to-video | `run_wan22_flf2v.sh` | Wan2.2-I2V-A14B |
| TI2V text-to-video | `run_wan22_ti2v_t2v.sh` | Wan2.2-TI2V-5B |
| TI2V image-to-video | `run_wan22_ti2v_i2v.sh` | Wan2.2-TI2V-5B |
| Image + audio-to-video | `run_wan22_s2v.sh` | Wan2.2-S2V-14B |
| Animate2 | `run_wan22_animate2_distill.sh` | Wan2.2-Animate-2-14B distilled weights |

```bash
bash scripts/wan22/run_wan22_t2v.sh
```

Edit inputs, prompts, seed, and output paths in the script; edit inference settings in the JSON selected by `--config_json`. Request defaults belong in the JSON `request_defaults` object; `size` uses `[height, width]`.

When switching to a preset with `enable_cfg: false`, remove `--negative_prompt` from the script. Also omit `negative_prompt` from service requests, including empty strings.

MoE T2V and I2V use different weights. Both TI2V tasks share [wan22_ti2v.json](../../configs/wan22/wan22_ti2v.json). For an RTX 4090, set `cpu_offload` and `vae_offload_cache` to `true` and set both `self_attn_1_type` and `cross_attn_1_type` to `"flash_attn2"`.

### MIOpen Conv3D tuning on AMD ROCm

Wan2.2 I2V can tune its VAE convolutions into a reusable MIOpen user database. Use the same `MIOPEN_USER_DB_PATH` for both runs. The first run performs exhaustive search and is expected to be much slower; later runs reuse the generated database:

```bash
export model_path=/path/to/Wan2.2-I2V-A14B
export MIOPEN_USER_DB_PATH="$HOME/.cache/lightx2v/miopen/wan22_moe_i2v"

bash scripts/platforms/amd_rocm/run_wan22_moe_i2v_miopen.sh tune
bash scripts/platforms/amd_rocm/run_wan22_moe_i2v_miopen.sh run
```

Both modes enable PyTorch's cuDNN-compatible backend, which dispatches to MIOpen on ROCm. Only `tune` sets `MIOPEN_FIND_ENFORCE=3`; `run` explicitly clears it. Remove the database directory before `tune` to force a clean retune after changing the GPU architecture, MIOpen build, frame count, or resolution.

Animate2 accepts a reference image and a driving video. Set the component paths in the [single-GPU config](../../configs/wan22/animate/wan22_animate2_distill.json).

## Server

Choose a MoE T2V service; both use port 8000. Single-GPU and TP4 services share `server/post_t2v.py`:

| GPUs | Startup script |
| --- | --- |
| Single GPU | `server/start_server_t2v.sh` |
| TP4 | `server/start_server_t2v_tp.sh` |

```bash
# Terminal 1: start the service
bash scripts/wan22/server/start_server_t2v.sh
```

```bash
# Terminal 2: send a request after the model loads
python scripts/wan22/server/post_t2v.py
```

For MoE I2V or FLF2V, update the single-GPU service's `model_path`, `--task`, and `--config_json` to match the corresponding offline script, then use `scripts/wan/server/post_i2v.py` or `post_flf2v.py`. MoE tasks are selected at service startup. For TI2V, use `--model_cls wan2.2`, its weights and shared JSON, omit startup `--task`, and include `"task": "t2v"` or `"task": "i2v"` in every native request. One TI2V service handles both tasks.

Edit `url` and `message` in the client. Images accept Base64 or server-accessible absolute paths; set `save_result_path` for output.

### Reuse

Add `"enable_reuse": true` and `"reuse_cache_path": "save_results/reuse_cache/wan22_moe_i2v"` to the MoE T2V or I2V base config. Set a separate cache directory for each task. Restart the single-GPU server and add `reuse` to the client request.

Use `reuse=False` for the first request and `reuse=True` to reuse input encodings. Keep prompts, frame count, dimensions, and I2V image path/content unchanged; seed may change. Use `False` when changing inputs.

## Multiple GPUs

The four-GPU TP example uses [wan22_t2v_tp.json](../../configs/wan22/wan22_t2v_tp.json):

```bash
bash scripts/wan22/run_wan22_t2v_tp.sh
```

Match `CUDA_VISIBLE_DEVICES` and `torchrun --nproc_per_node` to the selected JSON. For TP/CFG/SP combinations, the process count is `tensor_p_size × cfg_p_size × seq_p_size`; omitted dimensions count as 1. Ulysses group size must divide the model's attention head count.

The [eight-GPU Animate2 script](inference/run_wan22_animate2_distill_8gpu.sh) uses the [SP8 config](../../configs/wan22/animate/wan22_animate2_distill_8gpu.json).

## Advanced features

Advanced scripts are in `inference/`; select other presets with `--config_json`. Configure matching local distilled, LoRA, or quantized weights in the selected JSON.

### Compile

Add `"use_compile": true` to the MoE T2V or I2V base config for compilation and `"warmup": true` for startup warmup. Restart the server after changing its config.

### Distillation

Use the [offline distillation configs](../../configs/distill/wan22/) with scripts in [inference/distill/](inference/distill/). By default, `run_wan22_t2v_distill.sh` uses LoRA and `run_wan22_i2v_distill.sh` uses full distilled weights. To switch weight types, change `--config_json` in the script.

| Weights | T2V preset | I2V preset |
| --- | --- | --- |
| Full distilled weights | [wan22_t2v_distill.json](../../configs/distill/wan22/wan22_t2v_distill.json) | [wan22_i2v_distill_model.json](../../configs/distill/wan22/wan22_i2v_distill_model.json) |
| LoRA | [wan22_t2v_distill_lora.json](../../configs/distill/wan22/wan22_t2v_distill_lora.json) | [wan22_i2v_distill_with_lora.json](../../configs/distill/wan22/wan22_i2v_distill_with_lora.json) |
| NVFP4 + sparse attention | [wan22_t2v_distill_nvfp4_sparse_attn.json](../../configs/wan22/nvfp4/wan22_t2v_distill_nvfp4_sparse_attn.json) | [wan22_i2v_distill_nvfp4_sparse_attn.json](../../configs/wan22/nvfp4/wan22_i2v_distill_nvfp4_sparse_attn.json) |

For single-GPU NVFP4 inference, select the sparse attention config above in the T2V or I2V distillation script. Set both high- and low-noise NVFP4 checkpoint paths and install the [CUDA extension](../../lightx2v_kernel/nvidia/cuda/README.md) with SM120 NVFP4 support.

Other distillation scripts are also in `inference/distill/`:

| Task / weights | Script |
| --- | --- |
| [FLF2V full distilled weights](../../configs/distill/wan22/wan22_flf2v_distill.json) | `run_wan22_flf2v_distill.sh` |
| T2V LoRA, CFG2 × SP4 | `run_wan22_t2v_distill_lora_4step_cfg_ulysses.sh` |

To run I2V full weights or LoRA with CFG2 × SP4, update the corresponding single-GPU JSON with:

```json
{
  "enable_cfg": true,
  "parallel": {
    "seq_p_size": 4,
    "seq_p_attn_type": "ulysses",
    "cfg_p_size": 2
  }
}
```

Set eight GPUs and replace `python -m lightx2v.infer` with `torchrun --nproc_per_node=8 -m lightx2v.infer`. This enables CFG as well as parallel inference; keep the selected model's weights and sampling settings.

### RTX 4090D configs

Set `--config_json` and the local weight paths in the matching script. Use the corresponding high-noise and low-noise checkpoints for distilled MoE. The [4090D script](run_wan22_animate.sh) for the original Animate model uses Wan2.2-Animate-14B and a four-step LoRA. It [prepares the conditioning videos](../../tools/preprocess/wan_animate/SKILL.md) with `--mode retarget` and passes the original reference image to inference.

| Task | Config | GPUs | Steps |
| --- | --- | --- | --- |
| Animate | [wan22_animate_4090d.json](../../configs/wan22/4090/wan22_animate_4090d.json) | 1 | 4 |
| Animate2 | [wan22_animate2_distill_4090d.json](../../configs/wan22/4090/wan22_animate2_distill_4090d.json) | 8 (TP8) | 10 |
| FLF2V | [wan22_flf2v_distill_4090d.json](../../configs/wan22/4090/wan22_flf2v_distill_4090d.json) | 1 | 4 |
| I2V | [wan22_i2v_distill_4090d.json](../../configs/wan22/4090/wan22_i2v_distill_4090d.json) | 1 | 4 |
| T2V | [wan22_t2v_distill_4090d.json](../../configs/wan22/4090/wan22_t2v_distill_4090d.json) | 1 | 4 |

The RTX 4090D Animate2 config uses TP8 and requires a runtime with `sgl-kernel` support. For the current main branch, use the single-GPU or SP8 config above.

### Other examples

Paths below are relative to `inference/`:

| Feature | Entry |
| --- | --- |
| S2V with pose video | `run_wan22_s2v_pose_audio.sh` |
| CUDA RainFusion, four GPUs | `distill/run_wan22_i2v_distill_4step_ulysses_rainfusion.sh` |
| Ascend INT8 + RainFusion, two NPUs | `distill/run_wan22_i2v_distill_int8_4step_ulysses_npu.sh` |
| NVFP4 + sparse attention, eight GPUs | [T2V](inference/nvfp4/run_wan22_t2v_nvfp4_sp_parallel.sh) · [I2V](inference/nvfp4/run_wan22_i2v_nvfp4_sp_parallel.sh) |

RainFusion, NPU, and NVFP4 examples retain their own operator and communication settings. Use matching hardware and dependencies; NPU scripts select devices with `ASCEND_RT_VISIBLE_DEVICES`.

## Python API examples

See the [Python API guide](../../docs/EN/source/getting_started/python_api.md) for
generator setup, configuration precedence, offload and repeated generation.
Edit paths in the selected file, then run it from the repository root after installation.
These examples retain their own model, sampling and attention settings; using a
Shell launcher's JSON is an explicit change of configuration.

| Use case | Python entry |
| --- | --- |
| MoE T2V | [wan22_t2v.py](inference/wan22_t2v.py) |
| MoE I2V + offload | [wan_i2v.py](inference/wan_i2v.py) |
| MoE I2V distilled | [wan_i2v_distilled.py](inference/distill/wan_i2v_distilled.py) |
| MoE I2V distilled LoRA | [wan_i2v_with_distill_loras.py](inference/distill/wan_i2v_with_distill_loras.py) |
| TI2V 5B | [wan22_ti2v_5b.py](inference/wan22_ti2v_5b.py) |

MoE quantized inference needs matching high/low-noise DiT checkpoints; quantized
T5 uses `t5_quantized_ckpt`. Set all paths in the chosen JSON to local files.
For CPU offload, select `cpu_offload` and a supported `offload_granularity` using
the [offload guide](../../docs/EN/source/deploy_guides/for_low_resource.md).
