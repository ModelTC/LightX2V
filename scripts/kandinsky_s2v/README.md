# Kandinsky S2V 1.0

[English](README.md) | [简体中文](README_zh.md)

The `kandinsky_s2v` model uses the `s2v` task to animate a reference image of a speaker with a speech track. Lite and Pro use flow matching with Euler updates and joint text and speech guidance. Lite-distill and Pro-distill use 16 π-Flow steps without guidance. Each 5 s chunk (125 frames at 25 fps) uses the end of the previous chunk as context. The runner emits complete frames up to the speech length or the requested chunk limit, whichever comes first.

## Setup

Model weights, in the Diffusers layout: [Lite](https://huggingface.co/kandinskylab/Kandinsky-S2V-1.0-Lite-Diffusers) · [Pro](https://huggingface.co/kandinskylab/Kandinsky-S2V-1.0-Pro-Diffusers) · [Lite-distill](https://huggingface.co/kandinskylab/Kandinsky-S2V-1.0-Lite-distill-Diffusers) · [Pro-distill](https://huggingface.co/kandinskylab/Kandinsky-S2V-1.0-Pro-distill-Diffusers). Set `model_path` to the downloaded directory. It holds `transformer/`, `scheduler/`, `vae/` (HunyuanVideo), `text_encoder/` and `tokenizer/` (Qwen2.5-Omni Thinker), and `text_encoder_2/` and `tokenizer_2/` (CLIP).

Use a CUDA GPU with BF16 support. The presets were validated with PyTorch 2.13.0+cu130. Compilation uses the Inductor option `emulate_precision_casts`.

Run `pip install -e '.[kandinsky-s2v]'` from the repository root to install the audio dependency and Transformers 5, which the Omni speech encoder needs. Writing an MP4 with sound needs FFmpeg. The scripts set the two required precision variables: `DTYPE=BF16` for the main path and `SENSITIVE_LAYER_DTYPE=FP32` for the time embedding, the modulation and the normalization layers, which the checkpoints keep in FP32.

Edit the launcher before running it. Set `lightx2v_path` and `model_path`, check `CUDA_VISIBLE_DEVICES` and select the `--config_json` file from the table below. Use `s2v_base` presets for Lite and Pro and `s2v_distill` presets for distilled checkpoints. For block streaming on one or four GPUs, choose the corresponding `_offload.json` file.

## CLI

Choose one command from the repository root. The one- and two-GPU examples use Lite-distill, the four-GPU example uses Pro and the eight-GPU example uses Pro-distill. SP8 requires Pro or Pro-distill.

```bash
bash scripts/kandinsky_s2v/run_kandinsky_s2v.sh
bash scripts/kandinsky_s2v/run_kandinsky_s2v_sp2.sh
bash scripts/kandinsky_s2v/run_kandinsky_s2v_sp4.sh
bash scripts/kandinsky_s2v/run_kandinsky_s2v_sp8.sh
```

The scripts write an MP4 with audio to `save_results/`.

## HTTP server

Edit the server launcher in the same way. To serve Lite-distill on two GPUs, run

```bash
bash scripts/kandinsky_s2v/server/start_server_sp2.sh
```

Use [start_server.sh](server/start_server.sh) for one GPU, [start_server_sp4.sh](server/start_server_sp4.sh) for four, or [start_server_sp8.sh](server/start_server_sp8.sh) for eight.

When the server has loaded the models, send a request from another terminal. [post_s2v.py](server/post_s2v.py) sends the image and the speech as Base64 and prints the task ID.

```bash
python scripts/kandinsky_s2v/server/post_s2v.py
```

Poll the status, then download the video once the task has completed. The server also keeps it under `save_results/server_cache/outputs/`.

```bash
TASK_ID=replace_with_task_id
curl http://localhost:8000/v1/tasks/$TASK_ID/status
curl -o kandinsky_s2v.mp4 http://localhost:8000/v1/tasks/$TASK_ID/result
```

## Request parameters

The CLI takes them as `--name value`, an HTTP request as JSON fields.

| Parameter | Description |
| --- | --- |
| `image_path` | Reference image of the speaker. Required. |
| `audio_path` | Speech track. Required. It is resampled to 16 kHz mono and must contain at least one frame of audio (40 ms). Only complete video frames are emitted. |
| `prompt` | Text prompt. Leave it empty to use the reference talking-head prompt the models were tuned with. |
| `negative_prompt` | Base checkpoints with guidance only. Blank selects the reference negative prompt. |
| `size` | `[height, width]`: `[512, 512]`, `[768, 512]` or `[512, 768]`. By default the one closest to the image's aspect ratio. The image is resized to cover it and center-cropped. |
| `num_chunks` | Positive limit on the number of 5 s chunks. By default the runner covers the entire track. For example, `--num_chunks 2` limits a 12 s track to 10 s of video and audio. |
| `seed` | Seed of the initial noise. |

The speech encoder accepts at most 300 s, so a track covers at most 60 chunks.

## Configurations

| GPUs | Mode | Base | Distilled |
| --- | --- | --- | --- |
| 1 | Single GPU | [s2v_base.json](../../configs/kandinsky_s2v/s2v_base.json) | [s2v_distill.json](../../configs/kandinsky_s2v/s2v_distill.json) |
| 1 | Single GPU + block offload | [s2v_base_offload.json](../../configs/kandinsky_s2v/s2v_base_offload.json) | [s2v_distill_offload.json](../../configs/kandinsky_s2v/s2v_distill_offload.json) |
| 2 | Ulysses SP2 | [s2v_base_sp2.json](../../configs/kandinsky_s2v/s2v_base_sp2.json) | [s2v_distill_sp2.json](../../configs/kandinsky_s2v/s2v_distill_sp2.json) |
| 4 | Ulysses SP4 | [s2v_base_sp4.json](../../configs/kandinsky_s2v/s2v_base_sp4.json) | [s2v_distill_sp4.json](../../configs/kandinsky_s2v/s2v_distill_sp4.json) |
| 4 | Ulysses SP4 + block offload | [s2v_base_sp4_offload.json](../../configs/kandinsky_s2v/s2v_base_sp4_offload.json) | [s2v_distill_sp4_offload.json](../../configs/kandinsky_s2v/s2v_distill_sp4_offload.json) |
| 8 | Ulysses SP8 (Pro and Pro-distill) | [s2v_base_sp8.json](../../configs/kandinsky_s2v/s2v_base_sp8.json) | [s2v_distill_sp8.json](../../configs/kandinsky_s2v/s2v_distill_sp8.json) |

For base checkpoints, `infer_steps` counts Euler updates per chunk. The default of 49 matches `num_inference_steps=50` in Diffusers. With the default `guidance_scale=3.0`, each update uses one pass with the prompt and speech and another with the negative prompt and zero speech features. Set `guidance_scale` to 1.0 to skip the second pass. Both settings belong in the startup JSON.

All presets enable `torch.compile` and startup warmup. Set `"use_compile": false` to disable compilation or `"warmup": false` to skip the one-step denoise and decode for each resolution at startup. Set both to `false` for eager inference without warmup. With compilation alone, the first request pays the compilation cost.

The launchers use Ulysses to partition the visual sequence across GPUs on one node. The default checkpoint loader uses the global rank as the device index, so these instructions assume a single node. Launch one process per GPU with `torchrun`. The process count must equal `parallel.seq_p_size` and divide the number of attention heads (28 for Lite, 32 for Pro). Rank 0 encodes and broadcasts the inputs and decodes the video.

All presets offload the Omni Thinker and CLIP between requests. The offload presets also move the VAE to the CPU between uses and stream visual DiT blocks through two GPU buffers. Set `"cpu_offload": true` with `"offload_granularity": "block"` for this block transfer. `text_encoder_cpu_offload` and `vae_cpu_offload` control the other components independently.

Standard presets enable `dit_offload_during_decode`. When memory is tight, rank 0 temporarily moves idle DiT blocks to host RAM and restores them after VAE decoding. The estimated workspace is 48 GiB for 512 × 768 or 768 × 512 and 32 GiB for 512 × 512. Allow host RAM for the transferred weights. To keep the DiT resident, set this option to `false` or omit it in a custom config with `cpu_offload` disabled. Block streaming already keeps visual weights on the CPU and skips this transfer.

Attention runs through PyTorch SDPA (`attn_type: "torch_sdpa"`), the only backend supported.

Each visual block is compiled as a unit. The block keeps the original PyTorch kernels for the timestep SiLU, feed-forward GELU, LayerNorm, RMSNorm, RoPE and local SDPA via custom operators. This lets PyTorch select the SDPA kernel at runtime using the same settings as eager. Small differences in FP32 activation and reduction results can change BF16 rounding and propagate to later chunks through FramePack. The default Inductor backend also sets `compile_options.emulate_precision_casts` to `true` for intermediate BF16 casts. Different hardware, attention kernels, or PyTorch versions can still change the result.
