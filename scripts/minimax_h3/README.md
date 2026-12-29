# MiniMax-H3

[English](README.md) | [简体中文](README_zh.md)

Before running, set `lightx2v_path`, `model_path`, and `CUDA_VISIBLE_DEVICES` in the selected script.

## Weights and tasks

Download Diffusers-format weights from the official Hugging Face repository [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) and set `model_path` to the local model directory.

| Task | Request inputs | Transformer |
| --- | --- | --- |
| `t2av` | `prompt` | `transformer` |
| `i2av` | `prompt`, `image_path` (first frame) | `transformer` |
| `l2av` | `prompt`, `last_frame_path` | `transformer` |
| `fl2av` | `prompt`, `image_path`, `last_frame_path` | `transformer` |
| `ref2av` | `prompt`, reference images and/or videos, optional reference audio | `transformer_ref` |

Set `--model-variant` at startup: `fl2av` supports the first four tasks in the table; `ref2av` supports reference generation. Select the request's `task`; switching base tasks requires no reload. Both variants can share an inference JSON, but LoRA and quantized weights must match the variant.

## Inference configs

| Config | Devices | Steps and parallelism | Tasks | Launcher |
| --- | --- | --- | --- | --- |
| [Default single GPU](../../configs/minimax_h3/minimax_h3.json) | 1 × H100 | 29 steps, BF16, model offload | All five tasks above | [`run_minimax_h3_t2av.sh`](run_minimax_h3_t2av.sh) |
| [Default multi-GPU](../../configs/minimax_h3/minimax_h3_sp.json) | 4 × H100 | 29 steps, BF16, SP4 | All five tasks above | [`run_minimax_h3_t2av_parallel.sh`](run_minimax_h3_t2av_parallel.sh) |
| [I2AV](../../configs/minimax_h3/4090/minimax_h3_i2av_4090d.json) | 8 × 4090D | 8 steps, SP8, LoRA `consumer` | `i2av` with `--model-variant fl2av` | [`run_minimax_h3_i2av_4090d.sh`](4090/run_minimax_h3_i2av_4090d.sh) |
| [Ref2AV](../../configs/minimax_h3/4090/minimax_h3_ref2av_4090d.json) | 8 × 4090D | 8 steps, TP2 × SP4, LoRA `merge` | `ref2av` with `--model-variant ref2av` | [`run_minimax_h3_ref2av_4090d.sh`](4090/run_minimax_h3_ref2av_4090d.sh) |

Both H100 defaults use `rmsnorm-triton`, which is included with LightX2V. The single-H100 config uses SageAttention2. The four-H100 config uses FlashAttention 3 and CUDA IPC, which requires peer access across the four GPUs on one host. Both default to 124 frames at 544 × 960.

Both RTX 4090D configs require `fp8-sgl` and `sgl-kernel` support. They default to 362 frames at 768 × 1344. Replace `/path/to/` in a local copy with the text encoder, video VAE, LoRA and cache paths. The two variants use different LoRAs and need separate caches. Use the same `--config_json` for cache generation and inference.

### ROCm on Radeon 8060S

See the [gfx1151 guide](rocm/README.md) for prompt + first frame, first/last frame and video reference examples. The two experimental four-step presets enable approximate sparse attention. The video reference preset also resizes the motion guide. Both settings are optional.

#### Standalone video reference encoding

On a Radeon 8060S (gfx1151), set `"vae_encoder_conv_mode": "rocm_wmma"` in the inference JSON to opt into FP16 implicit GEMM for the H3 video encoder. The kernel avoids materializing the full 3D patch matrix for selected 17-frame video tile shapes and their downsampled activations. The default remains `"torch"`.

This path uses PyTorch's HIPRTC kernel compiler and was tested with PyTorch 2.11 and ROCm 7.2.4. Unsupported devices, missing compiler support, other shapes and compiled encoders use the original convolution. Use eager inference with the standard FP16 encoder weights and model offload. Shared CPU weights require the default mode.

## AdaLN cache

Prepare a matching cache before the first inference or server launch. Skip this step if you already have one.

1. **Check the cache settings.** Keep these fields in your inference JSON (already included in the example configs):

   ```json
   {
     "use_adaln_cache": true,
     "adaln_cache_dir": "~/.cache/lightx2v/adaln"
   }
   ```

2. **Edit the [cache generation script](../../tools/cache_minimax_h3_adaln/run_cache_minimax_h3_adaln.sh).** Set the following parameters:

   | Parameter | Setting |
   | --- | --- |
   | `lightx2v_path`, `model_path` | Use the same repository and model paths as inference. |
   | `CUDA_VISIBLE_DEVICES` | Select a GPU, e.g. `0`; cache generation only needs one GPU. |
   | `--config_json` | Use the inference JSON. |
   | `--model-variant` | Use `fl2av` for `t2av`, `i2av`, `l2av`, and `fl2av`; use `ref2av` for reference generation. |

3. **Generate the cache.** Run from the repository root:

   ```bash
   bash tools/cache_minimax_h3_adaln/run_cache_minimax_h3_adaln.sh
   ```

   The log message `AdaLN cache saved to` confirms completion. You can then run offline inference or start a server as described below. Files are stored in a subdirectory of `adaln_cache_dir` and loaded automatically during inference; no cache file path is needed.

> **Cache reuse**: regenerate when changing the base variant/checkpoint, timestep grid, or any LoRA affecting AdaLN/final norm (including strength, alpha, mode or `LORA_DTYPE`). Export and inference must share these settings. LoRAs without modulation updates can share the base cache.

## Offline inference

Run the selected launcher from the repository root. The single-GPU T2AV example uses the default H100 config.

```bash
bash scripts/minimax_h3/run_minimax_h3_t2av.sh
```

For four GPUs, run `bash scripts/minimax_h3/run_minimax_h3_t2av_parallel.sh`.

Add `video_codec_options` to the inference JSON to configure MP4 encoding, for example:

```json
{
  "video_codec_options": {
    "preset": "ultrafast",
    "crf": "18"
  }
}
```

## Python API

See the [Python API guide](../../docs/EN/source/getting_started/python_api.md)
for generator setup and configuration precedence.

## Video editing

All four modes use `ref2av` with a driving video and one or more reference images. Create a local JSON file for the mode you need.

| Model | Result |
| --- | --- |
| `minimax_h3_animate` | **Motion transfer** keeps the people and setting from the image and follows the actions, timing and interactions in the video. |
| `minimax_h3_replace` | **Character replacement** replaces selected people with the pictured characters and keeps the video's setting, camera moves and performance. |
| `minimax_h3_subject_replace` | **Subject replacement** Change specific products, outfits, accessories, characters or backgrounds while keeping the shot. |
| `minimax_h3_remake` | **Creative remake** Reshoot the concept with new assets and follow the original camera, transitions and pace. |

### Create the edit configuration

Save the example below as `configs/minimax_h3/<model_cls>.json`. For motion transfer the filename is `minimax_h3_animate.json`. For another mode, change the filename, `model_cls`, `request_defaults.prompt` and the shell variable `model` together. Keep `model_variant` set to `ref2av`.

```json
{
  "model_cls": "minimax_h3_animate",
  "lora_mode": "merge",
  "model_variant": "ref2av",
  "infer_steps": 6,
  "fps": 24,
  "enable_cfg": false,
  "cpu_offload": false,
  "use_adaln_cache": true,
  "adaln_cache_dir": "adaln",
  "text_encoder_cpu_offload": true,
  "text_encoder_offload_granularity": "block",
  "reference_image_resize_mode": "match",
  "attn_type": "flash_attn3",
  "rms_type": "torch_native",
  "rope_type": "torch_real_rope",
  "feature_caching": "NoCaching",
  "video_flow_shift": 12.0,
  "audio_flow_shift": 3.0,
  "scheduler_type": "lcm",
  "distilled_sigma_values": [1.0, 0.75, 0.5, 0.25, 0.1, 0.04, 0.0],
  "request_defaults": {
    "seed": 42,
    "prompt": "Animate the subject and scene in <Picture 1> using the actions and timing in <Video 1>. Preserve the reference subject and background."
  },
  "text_encoder_load_on_init": false,
  "text_encoder_release_block_offload_buffers": false,
  "hybrid_checkpoint": "editing/minimax_h3_hybrid_fl2va_ref2va_b25-49-int8.safetensors",
  "dit_original_ckpt": "editing/character_swap_pika6_bf16.safetensors",
  "premerged_loras": [
    {"path": "loras/pika_h3_flex_ref2va_v1_bf16.safetensors", "strength": 1.0},
    {"path": "loras/h3_character_swap_v1.5.safetensors", "strength": 0.5}
  ]
}
```

### Editing weights and AdaLN cache

Supply the converted BF16 checkpoint and matching AdaLN cache alongside the original H3 model. The example paths are relative to `H3_MODEL_PATH`. All four modes can reuse these files when the weights, adapters and schedule match.

| Setting | Default path | Contents |
| --- | --- | --- |
| `dit_original_ckpt` | `editing/character_swap_pika6_bf16.safetensors` | BF16 checkpoint with both LoRAs merged |
| `adaln_cache_dir` | `adaln/` | Root of the matching AdaLN cache |

The [loader](../../lightx2v/models/runners/minimax_h3/edit/config.py) checks two safetensors metadata strings. Set `original` to the filename of `hybrid_checkpoint` without the directory. Set `lora` to the Python `repr` of the list of `(filename, float(strength))` pairs in `premerged_loras` order. Use `[]` when no LoRA was merged.

The cache key includes the checkpoint's absolute path, size and modification time. Changing any of these invalidates the match.

### Run an edit

```bash
export H3_MODEL_PATH=/path/to/MiniMax-H3
export DTYPE=BF16 SENSITIVE_LAYER_DTYPE=BF16
model=minimax_h3_animate
config="configs/minimax_h3/$model.json"
python -m lightx2v.infer --model_cls "$model" --model-variant ref2av --task ref2av \
  --model_path "$H3_MODEL_PATH" --config_json "$config" \
  --video_path driving.mp4 --image_path character.png --save_result_path "$model.mp4"
```

By default, all four modes edit the full video at 24 fps with seed 42 and keep its soundtrack. H3 fits the driving video's aspect ratio to a 768p canvas with dimensions divisible by 32. Set the height and width with `--size 768 1344` or limit the edit to the first ten seconds with `--num_frames 240`.

While more than 141 frames remain, H3 processes 124 frames and advances by 119. The next window reuses the last five generated frames as two video latents. The runner trims the overlap and any final padding.

For multiple characters, pass `--image_path first.png second.png` and assign `<Picture 1>` and `<Picture 2>` to their roles in `--prompt`. One prompt applies to all windows by default. To describe actions separately, provide one complete prompt per window in playback order, e.g. `--window_prompts "$(cat 01.txt)" "$(cat 02.txt)"` for 240 frames. See the [prompt writing guide](../../.agents/skills/h3-video-edit/SKILL.md).

For subject replacement and creative remakes, pass one `--reference_roles` entry per image in input order. Repeat a role for different views of the same subject. With complete prompts starting with `subject_definitions:`, omit `--reference_roles`. Use `--guide_scale` to control how much detail the driving video provides. For a partial subject replacement such as `--edit_range 48 120`, use a full-size guide to edit frames 48 through 119.

## Low-cost candidate generation

For low-resolution drafts, candidate selection, and higher-resolution regeneration, see the [MiniMax-H3 Roll documentation](../minimax_h3_roll/README.md).

## LoRA

Set `lora_mode` in the inference JSON (`merge` by default). The RTX 4090D I2AV config uses `consumer`.

```json
{
  "lora_mode": "consumer"
}
```

Precision remains an environment setting for **both cache export and inference**:

```bash
export LORA_DTYPE=BF16  # BF16, FP16, FP32; unset follows DTYPE
```

| DiT weights | `lora_mode` | Behavior |
| --- | --- | --- |
| Original BF16 | `merge` (default), `separate`, `consumer` | Merge at load time, compute independent branches, or fuse branch addition into H3's activation/residual consumers. |
| Quantized FP8 or INT8, including ConvRot | `separate`, `consumer` | Retain the existing quantized GEMM and a floating-point LoRA branch; merging into quantized DiT weights is unsupported. |

`consumer` is implemented only for `minimax_h3` on CUDA. It supports eager and
`use_compile: true`, including sequence parallelism and model/block offload.
The fused kernels retain intermediate dtype rounding, including BF16
projections with FP32 gates/residuals. Numerical parity
and speed must be checked on the chosen backend; no universal speedup is implied.
Compilation can change rounding elsewhere in the block, so eager/compiled outputs
are not guaranteed to be bitwise equal. Quantized compilation also requires the
selected GEMM/attention backend to support tracing; consumer does not replace it.

`separate` and `consumer` retain request-time adapter switching. This is distinct
from the execution mode: both leave base weights unchanged.

Set `export LORA_DTYPE=FP32` (or `BF16` / `FP16`) before launching. Unset means
follow `DTYPE`, not `SENSITIVE_LAYER_DTYPE`. This controls LoRA factors and
computation in all three modes. Merge restores the stored base weight dtype;
separate/consumer restore the base projection output dtype **after** adding the
LoRA result. Base precision and quantized GEMMs are unchanged. FP32 merge still
has final weight rounding and is not equivalent to separate/consumer.
The old JSON `lora_merge_force_fp32` is removed; no JSON `lora_dtype` is needed.

Base-task 4-step v1.0 LoRA example: add or update these fields in a local copy of `minimax_h3.json`, replacing `path` with your local LoRA file:

```json
{
  "lora_mode": "consumer",
  "infer_steps": 4,
  "video_flow_shift": 6.0,
  "audio_flow_shift": 3.0,
  "scheduler_type": "euler",
  "lora_configs": [
    {
      "path": "/path/to/minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors",
      "strength": 1.0,
      "alpha": 128
    }
  ]
}
```

Native (non-ComfyUI) H3 Turbo LoRAs use per-layer alpha tensors first, file
metadata alpha second, and `lora_configs[].alpha` only if neither is embedded.
The loader logs each alpha's source, value and layer count. Rank comes from the
factor shapes; AdaLN and `norm_out.linear` need no special configuration.

The RTX 4090D I2AV config uses `minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16.safetensors` with eight Euler steps, shifts 12/3, strength 1 and per-layer alpha from the checkpoint. Ref2AV uses a different fusion LoRA in `merge` mode.
The earliest FL2V v0.1 has no embedded alpha and requires an explicit configuration.
The repository's FP8 full transformer checkpoint is not a LoRA.

### Scheduler and LoRA-aware AdaLN cache

`scheduler_type` selects `euler`, `lcm`, or the base model's default
`reference_blend`. No legacy field aliases are accepted. LCM uses a clean prediction
followed by re-noising, matching Pika H3's sampler; it is not Euler with fewer steps.
For a matching 6-step LCM adapter, set:

```json
{
  "scheduler_type": "lcm",
  "infer_steps": 6,
  "distilled_sigma_values": [1.0, 0.75, 0.5, 0.25, 0.1, 0.04, 0.0],
  "video_flow_shift": 12.0,
  "audio_flow_shift": 3.0
}
```

These are **unshifted** sigma knots, including both endpoints. There must be
`infer_steps + 1` values strictly descending from 1 to 0. Each modality applies
its own shift once. Do not change an Euler-trained adapter to LCM arbitrarily.

Generate the cache with the **same inference JSON (including `lora_mode`) and `LORA_DTYPE` environment**, including LoRA and scheduler:

```bash
PYTHONPATH=. python tools/cache_minimax_h3_adaln/cache_minimax_h3_adaln.py \
  --model_path /path/to/MiniMax-H3 --model-variant fl2av \
  --config_json /path/to/your_inference_config.json
```

Use `--model-variant ref2av` for the reference transformer. Cache identity includes
the base checkpoint, timestep grid, affected LoRA projections, strength, and
merge arithmetic. `separate`/`consumer` share modulation arithmetic and caches;
`merge` has its own. Existing H3 caches need regeneration once. Cached modulation
LoRAs are not applied a second time during inference. Before switching/removing a LoRA,
export its corresponding cache; a missing cache fails before changing the active
adapter. LoRAs without modulation updates can share the base cache.

### Pika-H3-Flex six-step LoRAs

The [official implementation](https://github.com/Pika-Labs/Pika-H3-Flex) releases separate
FL2VA and Ref2VA adapters: rank/alpha=128/128, strength=1, six-step LCM with shifts 12/3.
Copy `minimax_h3.json` to `save_results/pika_fl2av.json` and `save_results/pika_ref2av.json`. Apply the LCM settings above and the LoRA settings below. For Ref2AV, use `ref2va/adapter.safetensors` and add `"reference_image_resize_mode": "match"`.

```json
{
  "lora_mode": "consumer",
  "lora_configs": [
    {"path": "/path/to/pika-h3-flex/fl2va/adapter.safetensors", "alpha": 128, "strength": 1.0}
  ],
  "offload_granularity": "block",
  "text_encoder_offload_granularity": "block",
  "request_defaults": {"num_frames": 124, "size": [768, 1344]}
}
```

```bash
hf download Pika-Labs/Pika-H3-Flex fl2va/adapter.safetensors ref2va/adapter.safetensors --local-dir /path/to/pika-h3-flex

export DTYPE=BF16
export LORA_DTYPE=BF16
export SENSITIVE_LAYER_DTYPE=FP32
export PYTHONPATH=.
model_path=/path/to/MiniMax-H3
config_path=save_results/pika_fl2av.json

python tools/cache_minimax_h3_adaln/cache_minimax_h3_adaln.py \
  --model_path "$model_path" --model-variant fl2av --config_json "$config_path"
python -m lightx2v.infer \
  --model_cls minimax_h3 --model-variant fl2av --task t2av \
  --model_path "$model_path" --config_json "$config_path" \
  --prompt 'integrated_multimodal_description: A fox walks through a snowy forest. overall_soundscape: Wind and crunching snow. non_diegetic_music: N/A' \
  --seed 42 --save_result_path output_pika_t2av.mp4
```

Change `--task` and add `--image_path` for I2AV, `--last_frame_path` for L2AV,
or both for FL2AV. For Ref2AV, use its own config and cache:

```bash
config_path=save_results/pika_ref2av.json
python tools/cache_minimax_h3_adaln/cache_minimax_h3_adaln.py \
  --model_path "$model_path" --model-variant ref2av --config_json "$config_path"
python -m lightx2v.infer \
  --model_cls minimax_h3 --model-variant ref2av --task ref2av \
  --model_path "$model_path" --config_json "$config_path" \
  --image_path /path/to/reference.png \
  --prompt 'Animate the subject in <Picture 1>, preserving its appearance and setting. Natural motion and ambient sound, no music.' \
  --seed 42 --save_result_path output_pika_ref2av.mp4
```

Examples use 768×1344, 124 frames, single-GPU block offload and unquantized weights.
Set `LORA_DTYPE=BF16` to match the official adapter compute dtype. `lora_mode: "separate"`
is also supported; merging introduces different weight rounding.
The Ref config uses `reference_image_resize_mode: "match"`: cap reference image
area to the output canvas while preserving aspect ratio, without upscaling.
This is our selected preprocessing policy, not the official 768p tier's reference
short edge of 2048. Attention/kernel differences may also change numerical results.

## Server and POST

Both launchers use `--model-variant fl2av` and serve `t2av`, `i2av`, `l2av` and `fl2av`. After preparing the AdaLN cache, set `lightx2v_path`, `model_path` and `CUDA_VISIBLE_DEVICES` in the selected launcher. Run one of the commands below from the repository root.

| GPUs | Configuration | Start the server |
| --- | --- | --- |
| 1 × H100 | [`minimax_h3.json`](../../configs/minimax_h3/minimax_h3.json) | `bash scripts/minimax_h3/server/start_server.sh` |
| 4 × H100 · SP4 | [`minimax_h3_sp.json`](../../configs/minimax_h3/minimax_h3_sp.json) | `bash scripts/minimax_h3/server/start_server_parallel.sh` |

After the model loads, run the same request client in a second terminal for either launcher.

```bash
python scripts/minimax_h3/server/post_t2av.py
```

Check `GET /v1/tasks/{task_id}/status` with the returned task ID and download the result from `GET /v1/tasks/{task_id}/result`.

## Request and startup settings

- **Startup and requests**: set model paths, variant, weights/LoRA, kernels, offload, parallelism, compile, and warmup at startup. Pass `prompt`, media paths, `seed`, and the output path through Python, CLI, or POST.
- **Output settings**: The JSON `request_defaults` object provides defaults for `num_frames` and `size`; requests can override them. `size` is `[height, width]`, with both dimensions divisible by 32. For standard `minimax_h3` generation, frame counts round up to `17*n+5` (e.g. 125 → 141). The aligned count must be 22–362 frames. Output is MP4 with 24 FPS video and 32 kHz stereo audio.
- **Random seed**: an omitted or `null` `seed` uses 42. You can specify any non-negative integer, including 0.
- **Saving results**: CLI skips saving when no output path is supplied. For service requests, prefer a relative `save_result_path` such as `./minimax_h3_t2av.mp4`, resolved under the service output directory. Omitted or `null` paths skip saving; saved results can be downloaded.
