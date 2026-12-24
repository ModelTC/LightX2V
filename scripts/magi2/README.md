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
- **DiT attention** — Set `attn_type` at the top level of the BF16 or FP8 config. The default is `"flash_attn3"`. To use SageAttention2, set `"attn_type": "sage_attn2"` and install a compatible `sageattention` build with `return_lse=True` support. LightX2V uses the log-sum-exp values from `apply_with_lse` to account for MAGI-2's attention sinks. Changing `attn_type` only affects the single-stage DiT. Qwen, the VAEs and Preview keep their existing attention paths. Keep `parallel.seq_p_attn_type` set to `"ulysses"`.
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

### MAGI-2 FP8 on eight H100 GPUs

With a converted model directory, run the command below. It uses SP8, EP8, block offload and 16 sampling steps. Override `VIDEO_SECONDS`, `INFER_STEPS`, `PROMPT` or `SAVE_PATH` for one request.

```bash
MODEL_PATH=/data/models/magi2-fp8 bash scripts/magi2/run_magi2_t2av_8gpu_fp8.sh
```

To convert a full-precision checkpoint, choose a separate empty output directory and run both commands from the repository root. The first command also supports single-process Python. Use `--resume` only for interrupted conversions from the same source.

```bash
src=/path/to/MAGI-2-Dev
dst=/path/to/new-magi2-fp8
torchrun --standalone --nproc_per_node=8 tools/convert/quant_magi2.py --model_path "$src" --output_path "$dst"
python tools/convert/quant_magi2_vae.py --model_path "$src" --output_path "$dst"
```

- The [FP8 config](../../configs/magi2/magi2_8gpu_sp8_ep8_fp8_offload.json) uses `fp8-sgl` and requires compatible `sgl_kernel` and Triton with Gluon support. Keep `DTYPE=BF16`. The loader reads quantization metadata from the DiT and Qwen indexes.
- Quantized DiT, Qwen and εar-VAE linears use E4M3 weights per output channel and dynamic per-token activation scales. Routed experts use SGL input quantization with MAGI-2 Gluon/Triton FP8 grouped matrix multiplication. Routers, mHC and normalization retain higher precision.
- Most VAE convolution weights use FP8 storage. On H100 they are dequantized once at load time. Turbo uses BF16 convolution and Wan and εar use FP32 convolution. Use these checkpoints with the LightX2V loader for the single-stage MAGI-2 model.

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
