# MAGI-2-preview Inference in LightX2V

Native LightX2V support for `sand-ai/MAGI-2-preview` audio-video generation (`t2av` text-to-audio-video and `i2av` text-image-to-audio-video) across **Two-Stage 1080p** (`1920x1088`, 249 frames @ 25 fps) and **Preview** (`896x512`, 125 frames @ 12.5 fps) modes.

## Checkpoint Layout

Download the official Hugging Face repository into your local model folder:

```bash
hf download sand-ai/MAGI-2-preview --local-dir /path/to/sand-ai/MAGI-2-preview
```

Expected subdirectories:
- `preview/` — 40-layer multi-head MoE + 4-stream mHC DiT (`12` MoE heads × `256` experts)
- `refiner/` — 30-layer dense GQA + 3D block-window DiT
- `text_encoder/` — Qwen3.5-27B text encoder (rank-0 async block-streamed execution)
- `vae/Wan2.2_VAE.pth` — Wan2.2 48-channel VAE (TI2V image encoding & fallback decode)
- `turbo_vae/` — distilled 3D causal TurboVAE decoder
- `stable-audio-open-1.0/` — Oobleck audio decoder (`44.1 kHz` stereo)

## Parallelism & Memory Configurations

Active presets under `configs/magi2/`:

| Config | GPUs | Topology | Offload | Notes |
| --- | --- | --- | --- | --- |
| `magi2_8gpu_sp8_ep4_compile.json` | 8 | `SP=8 × EP=4` | `stage_offload=true` (`35 GB` budget) | **Recommended 8-GPU 1080p two-stage preset** (`magi2_batched_cfg=true`, `use_compile=true`, `warmup=true`) |
| `magi2_8gpu_preview_sp8_ep4_compile.json` | 8 | `SP=8 × EP=4` | Resident | **Recommended 8-GPU Preview `896x512` preset** without loading Refiner weights |
| `magi2_8gpu_sp8_ep4.json` | 8 | `SP=8 × EP=4` | `stage_offload=true` (`35 GB` budget) | Eager (`use_compile=false`, `warmup=false`) 8-GPU 1080p baseline |
| `magi2_4gpu_sp4_ep4.json` | 4 | `SP=4 × EP=4` | `stage_offload=true` | 4-GPU 1080p two-stage inference |
| `magi2_1gpu_block_offload.json` | 1 | Single GPU | Block offload | Two-family async `EventSlotWeightAsyncStreamManager` block streaming for single-GPU runs |

Always set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` for 1080p two-stage runs on 80 GB GPUs. Set `"enable_cfg": false` in the startup config (or `guidance_scale=1.0` / `audio_guidance_scale=1.0` / `refiner_guidance_scale=1.0`) for single-pass CFG-off inference.

## Performance Benchmark (8× NVIDIA H100 80GB HBM3)

Measured on the same 8× NVIDIA H100 80GB machine (`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`), steady-state warmed pipeline, T2AV prompt `"A cellist tunes up alone in a wood-panelled rehearsal room at dusk, then draws one long low note; dust turns in the last of the window light and the room's natural reverb settles around the sound."`, `seed=1101`, `generate_audio=true`.

### Mode A — Two-Stage 1080p (`1920x1088`, 249 frames @ 25 fps + 44.1 kHz stereo audio, 100 preview + 5 refiner steps)

| Stage / Metric | LightX2V CFG-On (`SP=8 × EP=4`, compile) | SGLang CFG-On (`SP=8 × EP=4`, eager, `resident=0.5`) | LightX2V CFG-Off (`SP=8 × EP=4`, compile) | SGLang CFG-Off (`SP=8 × EP=4`, eager, `resident=0.5`) |
| --- | --- | --- | --- | --- |
| Text encode (`Qwen3.5`) | **0.93 s** | 5.29 s | **0.98 s** | 9.52 s |
| Stage 1 Preview denoise (100 steps) | **112.13 s** | 259.56 s | **56.80 s** | 124.58 s |
| Stage swap / handoff | 3.18 s | 0.02 s (layerwise offload) | 2.83 s | 0.02 s (layerwise offload) |
| Stage 2 Refiner denoise (5 steps) | **23.37 s** | 33.40 s | **12.71 s** | 17.24 s |
| Video + Audio decode | **2.60 s** (`2.56 s` + `0.04 s`) | 12.96 s | **2.57 s** (`2.52 s` + `0.05 s`) | 12.89 s |
| Save / AV mux overhead | 1.78 s | — | 2.31 s | — |
| **Total gen / wall time** | **142.21 s** gen (**143.99 s** wall) | 326.32 s wall | **75.89 s** gen (**78.20 s** wall) | 186.19 s wall |
| **Speedup vs SGLang** | **2.27× faster** | 1.00× | **2.38× faster** | 1.00× |
| Peak GPU VRAM | 71.45 GiB (`max_memory_allocated`) | **49.32 GiB** (`50504 MiB` reserved) | 67.11 GiB (`max_memory_allocated`) | **49.16 GiB** (`50342 MiB` reserved) |

### Mode B — Preview-Only (`896x512`, 125 frames @ 12.5 fps + 44.1 kHz stereo audio, 100 preview steps)

| Stage / Metric | LightX2V CFG-On (`SP=8 × EP=4`, compile) | SGLang CFG-On (`SP=8 × EP=4`, eager, `vae_cpu_offload=true`) | LightX2V CFG-Off (`SP=8 × EP=4`, compile) | SGLang CFG-Off (`SP=8 × EP=4`, eager, `vae_cpu_offload=true`) |
| --- | --- | --- | --- | --- |
| Text encode (`Qwen3.5`) | 1.16 s | **0.89 s** | **0.89 s** | 0.92 s |
| Stage 1 Preview denoise (100 steps) | **111.96 s** | 166.58 s | **56.87 s** | 83.12 s |
| Video + Audio decode | 5.38 s (`5.32 s` + `0.06 s`) | **2.73 s** | **0.32 s** (`0.27 s` + `0.05 s`) | 2.95 s |
| Save / AV mux overhead | 0.52 s | 0.52 s | 0.65 s | — |
| **Total gen / wall time** | **118.50 s** gen (**119.02 s** wall) | 170.72 s wall | **58.07 s** gen (**58.73 s** wall) | 87.53 s wall |
| **Speedup vs SGLang** | **1.43× faster** | 1.00× | **1.49× faster** | 1.00× |
| Peak GPU VRAM | 72.98 GiB (`max_memory_allocated`) | **71.73 GiB** (`73454 MiB` reserved) | **71.45 GiB** (`max_memory_allocated`) | 71.50 GiB (`73212 MiB` reserved) |

> Note: SGLang 8-GPU Preview-only without `vae_cpu_offload=true` (`performance_mode="speed"` default) hits CUDA OOM on Request #2 during `Magi2DecodingStage` on 80 GB H100, so `vae_cpu_offload=true` is enabled for the SGLang Mode B baseline above. SGLang 8-GPU runs eager per its MAGI-2 recipe (`enable_torch_compile=False`).

## Quick Start (CLI)

Edit `lightx2v_path` and `model_path` at the top of the script, then run:

```bash
# 8-GPU 1080p T2AV (SP=8 x EP=4, compiled)
bash scripts/magi2/run_magi2_t2av_8gpu.sh

# 8-GPU 1080p TI2V (i2av)
bash scripts/magi2/run_magi2_i2av_8gpu.sh

# 8-GPU Preview-only (896x512, compiled)
bash scripts/magi2/run_magi2_preview_8gpu.sh

# 1-GPU CPU Block Offload
bash scripts/magi2/run_magi2_1gpu_offload.sh
```

## HTTP Server

Edit `lightx2v_path` and `model_path` in `scripts/magi2/server/start_server_8gpu.sh`, then start the 8-GPU server (with compiled blocks & startup warmup via `magi2_8gpu_sp8_ep4_compile.json`):

```bash
bash scripts/magi2/server/start_server_8gpu.sh
```

Submit `t2av` or `i2av` tasks:

```bash
python scripts/magi2/server/post_t2av.py --output ./magi2_t2av.mp4
python scripts/magi2/server/post_i2av.py --image assets/inputs/imgs/img_0.jpg --output ./magi2_i2av.mp4
```

## Key Features

- **Custom GPU kernels & Gluon MoE**: Sm90 Gluon ping-pong up+SwiGLU7 MoE GEMM, Triton routing & split bf16×3 gating, BF16 Tensor Core fused mHC + PreNorm, fused Sinkhorn + mix-output, zero-copy strided QK-Norm/RoPE/Ulysses-pack, FlashAttention-3 sink attention, MagiAttention flexible block-window attention, `B=2` batched CFG, and async EP all-to-all overlapped with shared experts.
- **Stage-level pinned offload & 2-family block offload**: Keeps Preview and Refiner cleanly separated on 80 GB H100s via partial single-slab pinned host swaps, and supports single-GPU 2-slot async block streaming (`EventSlotWeightAsyncStreamManager`).
- **Rank-0 Qwen3.5 streaming**: Encodes prompts on global rank 0 using async 2-slot block streaming and releases temporary GPU buffers cleanly.
- **Multi-GPU parallel TurboVAE decode**: Distributes causal temporal windows across all ranks, converts to `uint8` on GPU, gathers via `batch_isend_irecv` into cached pinned host memory, and muxes audio+video on rank 0 at exact frame rates (`25` or `12.5` fps) with `44.1 kHz` stereo AAC audio.
