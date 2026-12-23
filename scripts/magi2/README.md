# MAGI-2 & MAGI-2-preview

[English](README.md) | [简体中文](README_zh.md)

LightX2V supports both official **MAGI-2** (`--model_cls magi2`) and legacy **MAGI-2-preview** (`--model_cls magi2-preview`).

## Official MAGI-2 (`--model_cls magi2`)

### Checkpoints

Download the official weights into one directory (or override individual component paths in the config JSON via `base_ckpt`, `turbo_vae_ckpt`, `text_encoder_ckpt`, `video_vae_ckpt`, `audio_vae_ckpt`, and `audio_latent_stats_path`):

```bash
hf download sand-ai/MAGI-2 --local-dir /path/to/MAGI-2
hf download Qwen/Qwen3.5-27B --local-dir /path/to/MAGI-2/text_encoder
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir /path/to/MAGI-2/vae
hf download earlab/EAR_VAE pretrained_weight/ear_vae_44k.pyt --local-dir /path/to/MAGI-2/ear_vae
```

### Precision, Parallelism & Offload

- **Precision**: Requires `DTYPE=BF16` (the default in `scripts/base/base.sh`). Sensitive projections, RMSNorms, mHC coefficients, and MoE routers remain FP32 internally; `SENSITIVE_LAYER_DTYPE` does not need to be changed.
- **Parallelism**
  - Official MAGI-2 uses no CFG (`parallel.cfg_p_size=1`). On 8 GPUs, all ranks use Ulysses sequence parallelism (`parallel.seq_p_size=8`) and Multi-Head MoE expert parallelism (`parallel.ep_size=8`). Turbo-VAED decodes temporal windows in parallel by default (`vae_decode_parallel=true`).
  - For both MAGI-2 and Preview, set `ep_size` and `overlap_ep` inside `parallel`. By default, `ep_size` matches `seq_p_size` and `overlap_ep` is enabled to overlap EP communication with computation.
- **Offload & Residency**:
  - **8×80GB H100** ([block offload configuration](../../configs/magi2/magi2_8gpu_sp8_ep8_offload.json)) keeps the pre/post adapters and block 0 on the GPU by default. Blocks 1–39 are prefetched from pinned host memory. Qwen3.5-27B and the VAEs offload between stages.
    - With `cpu_offload=true` and `offload_granularity="block"`, `pre_post_resident` controls both adapters and `first_block_resident` controls block 0 independently. Both default to `true`. Set both to `false` to offload the adapters and all 40 blocks.
    - Replace the previous numeric residency budget in custom configurations with the two boolean settings.
  - **8×240GB GPUs** ([magi2_8gpu_sp8_ep8.json](../../configs/magi2/magi2_8gpu_sp8_ep8.json)): Full-resident DiT (`"cpu_offload": false`) with resident VAEs (`"vae_cpu_offload": false`).
  - **Contiguous block offload**: Defaults to per-tensor async copies (`"cpu_offload_block_contiguous": false`). Set `"cpu_offload_block_contiguous": true` together with `"cpu_offload": true` and `"offload_granularity": "block"` to pack each offloaded block into one contiguous pinned host buffer and copy it with a single async DMA per block.
- **Compile & Warmup**: Both `"use_compile": true` and `"warmup": true` are enabled by default in the config JSONs and can be disabled independently by setting either key to `false`.

### CLI Inference

Edit `lightx2v_path` and `model_path` in the script, then run:

| Task | Script | Config (8×80GB H100) | Config (8×240GB) |
| --- | --- | --- | --- |
| Text-to-AV (`t2av`) | [run_magi2_t2av_8gpu.sh](run_magi2_t2av_8gpu.sh) | [magi2_8gpu_sp8_ep8_offload.json](../../configs/magi2/magi2_8gpu_sp8_ep8_offload.json) | [magi2_8gpu_sp8_ep8.json](../../configs/magi2/magi2_8gpu_sp8_ep8.json) |
| First-Frame I2AV (`i2av`) | [run_magi2_i2av_8gpu.sh](run_magi2_i2av_8gpu.sh) | [magi2_8gpu_sp8_ep8_offload.json](../../configs/magi2/magi2_8gpu_sp8_ep8_offload.json) | [magi2_8gpu_sp8_ep8.json](../../configs/magi2/magi2_8gpu_sp8_ep8.json) |
| Multimodal References (`t2av`/`i2av`) | [run_magi2_ref_8gpu.sh](run_magi2_ref_8gpu.sh) | [magi2_8gpu_sp8_ep8_offload.json](../../configs/magi2/magi2_8gpu_sp8_ep8_offload.json) | [magi2_8gpu_sp8_ep8.json](../../configs/magi2/magi2_8gpu_sp8_ep8.json) |

```bash
bash scripts/magi2/run_magi2_t2av_8gpu.sh
bash scripts/magi2/run_magi2_i2av_8gpu.sh
bash scripts/magi2/run_magi2_ref_8gpu.sh
```

### HTTP Server

Start the 8-GPU service and submit a request from the repository root:

```bash
bash scripts/magi2/server/start_server_8gpu.sh
python scripts/magi2/server/post_magi2_t2av.py
python scripts/magi2/server/post_magi2_i2av.py
```

The server returns a `task_id`, writes the generated `.mp4` to `save_result_path`, and exposes status/result downloads via `GET /v1/tasks/{task_id}/status` and `GET /v1/tasks/{task_id}/result`.

## MAGI-2-preview (`--model_cls magi2-preview`)

Legacy two-stage Preview + Refiner generation runs on 8 GPUs with `CFG=2 × SP=4 × EP=4` ([magi2_preview_8gpu_cfg2_sp4_ep4.json](../../configs/magi2/magi2_preview_8gpu_cfg2_sp4_ep4.json)):

- CLI: [run_magi2_preview_t2av_8gpu.sh](run_magi2_preview_t2av_8gpu.sh), [run_magi2_preview_i2av_8gpu.sh](run_magi2_preview_i2av_8gpu.sh)
- Server: [start_server_preview_8gpu.sh](server/start_server_preview_8gpu.sh), [post_t2av.py](server/post_t2av.py), [post_i2av.py](server/post_i2av.py)
