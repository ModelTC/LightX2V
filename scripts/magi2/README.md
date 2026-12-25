# MAGI-2

[English](README.md) | [简体中文](README_zh.md)

LightX2V supports 8-GPU **MAGI-2** (`--model_cls magi2`) inference with Ulysses sequence parallelism (`SP=8`) and Multi-Head MoE expert parallelism (`EP=8`).

## Checkpoints

Download the official weights into one directory (individual paths can also be overridden in the config JSON via `base_ckpt`, `turbo_vae_ckpt`, `text_encoder_ckpt`, `video_vae_ckpt`, `audio_vae_ckpt`, and `audio_latent_stats_path`):

```bash
hf download sand-ai/MAGI-2 --local-dir /path/to/MAGI-2
hf download Qwen/Qwen3.5-27B --local-dir /path/to/MAGI-2/text_encoder
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir /path/to/MAGI-2/vae
hf download earlab/EAR_VAE pretrained_weight/ear_vae_44k.pyt --local-dir /path/to/MAGI-2/ear_vae
```

> Use `DTYPE=BF16` (default in `scripts/base/base.sh`) and `transformers==5.17.0`.

## 8 × H100 (80 GB)

The H100 Gluon MoE and `sage_attn2_triton` kernels require PyTorch 2.11+ and Triton 3.6+. Install the NVIDIA Triton package from this checkout for both BF16 and FP8.

### Config Presets

| Preset | Precision | Attention | Offload | Defaults |
| --- | --- | --- | --- | --- |
| [BF16 Block Offload](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_offload.json) | BF16 | FlashAttention 3 | Block offload (`pre/post` + block 0 resident) | 10s, 16 steps |
| [FP8 Block Offload](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_fp8_offload.json) | FP8 (`fp8-triton`) | FlashAttention 3 | Block offload | 10s, 16 steps |
| [FP8 Long-Seq Sage2](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_fp8_sage_attn2_triton.json) | FP8 (`fp8-triton`) | `sage_attn2_triton` (SM90 Gluon + load balance) | Block offload | 30s, 4 steps |
| [BF16 Full-Resident (8×240 GB)](../../configs/magi2/magi2_8gpu_sp8_ep8.json) | BF16 | FlashAttention 3 | None (`cpu_offload=false`) | 10s, 16 steps |

- `use_compile` and `warmup` are enabled by default in all H100 presets.
- `sage_attn2_triton` targets long SM90 sequences (`300000`–`1048576` valid tokens, SP=8, `sage2_load_balance=true` by default) and automatically falls back to standard `sage_attn2` otherwise. Both Sage2 backends require `sageattention` with `return_lse=True`.

### BF16 CLI & HTTP Server

Edit `lightx2v_path` and `model_path` in the launcher scripts, then run:

```bash
# CLI: Text-to-AV / First-Frame I2AV / Multimodal References
bash scripts/magi2/run_magi2_t2av_8gpu.sh
bash scripts/magi2/run_magi2_i2av_8gpu.sh
bash scripts/magi2/run_magi2_ref_8gpu.sh

# HTTP Server
bash scripts/magi2/server/start_server_8gpu.sh
python scripts/magi2/server/post_magi2_t2av.py
python scripts/magi2/server/post_magi2_i2av.py
```

### FP8 Setup, Conversion & Inference

Install the NVIDIA Triton kernels (requires Triton with Gluon support) from the repository root:

```bash
python -m pip install --no-build-isolation --no-deps -e lightx2v_kernel/nvidia/triton
```

Convert a BF16 checkpoint into an empty output directory (use `--resume` only for interrupted conversions):

```bash
src=/path/to/MAGI-2
dst=/path/to/magi2-fp8
torchrun --standalone --nproc_per_node=8 tools/convert/quant_magi2.py --model_path "$src" --output_path "$dst"
python tools/convert/quant_magi2_vae.py --model_path "$src" --output_path "$dst"
```

Run FP8 inference (keep `DTYPE=BF16`; legacy `fp8-sgl` configs/indexes map to `fp8-triton` automatically):

```bash
DTYPE=BF16 torchrun --standalone --nproc_per_node=8 -m lightx2v.infer   --model_cls magi2 --task t2av --model_path /path/to/magi2-fp8   --config_json configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_fp8_offload.json   --prompt "Waves wash over a rocky beach at dawn."   --save_result_path ./magi2-fp8.mp4
```

For 30s long-sequence SM90 acceleration, swap `--config_json` to `configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_fp8_sage_attn2_triton.json`.

## 8 × RTX 5090 (32 GiB)

### Config Presets

| Preset | Routed Experts | Attention | SP / EP Comm |
| --- | --- | --- | --- |
| [BF16](../../configs/magi2/5090/magi2_5090_8gpu_sp8_ep8_bf16.json) | BF16 | SageAttention 2 | BF16 |
| [FP8](../../configs/magi2/5090/magi2_5090_8gpu_sp8_ep8_fp8.json) | FP8 (`fp8-f16-accum`) | SageAttention 2 | FP8 |
| [NVFP4](../../configs/magi2/5090/magi2_5090_8gpu_sp8_ep8_nvfp4.json) | NVFP4 W4A4 | FlashInfer NVFP4 | FP8 |

- All three presets use SP8, EP8, block offload, overlapped EP, and parallel Wan BF16 decoding (default: 10s silent, 16 steps; `warmup` and `use_compile` off).
- FP8 and NVFP4 use `fp8-f16-accum` (requires the SM120 FP8 kernel in LightX2V CUDA extension and ~650 GiB host RAM for pinned weights).
- Optional speedups: `"use_compile": true`, `"magi2_fullgraph": true` + `"magi2_slot_graph": true` (fixed-slot CUDA Graphs), or `"taylor_skip_steps": [5, 7, 9, 11]` (may affect quality).

### Dependencies

- **BF16 / FP8**: Install `sageattention` with `return_lse=True` support (tested with 2.2).
- **NVFP4** (tested on PyTorch 2.11, CUDA 13.0, Triton 3.6):
  ```bash
  python -m pip install "flashinfer-python==0.7.8" "nvidia-cutlass-dsl[cu13]==4.8.1" ninja
  ```

### Convert Weights & Run Inference

Convert directly from the BF16 checkpoint (skip for BF16; use `--overwrite` only to replace existing shards):

```bash
src=/path/to/MAGI-2
fp8=/path/to/magi2-5090-fp8
nvfp4=/path/to/magi2-5090-nvfp4
export PYTHONPATH="$PWD:${PYTHONPATH:-}" DTYPE=BF16 PYTORCH_ALLOC_CONF=expandable_segments:True

torchrun --standalone --nproc_per_node=8 -m tools.convert.quant_magi2   --model_path "$src" --output_path "$fp8" --scheme fp8-f16-accum
torchrun --standalone --nproc_per_node=8 -m tools.convert.quant_magi2   --model_path "$src" --output_path "$nvfp4" --scheme fp8-f16-accum --components base --experts nvfp4
ln -s "$(realpath "$fp8/text_encoder")" "$nvfp4/text_encoder"
for path in "$fp8" "$nvfp4"; do
  for component in vae ear_vae; do
    ln -s "$(realpath "$src/$component")" "$path/$component"
  done
done

torchrun --standalone --nproc_per_node=8 -m lightx2v.infer   --model_cls magi2 --task t2av --model_path "$nvfp4"   --config_json configs/magi2/5090/magi2_5090_8gpu_sp8_ep8_nvfp4.json   --prompt "A mountain biker racing down a winding forest trail."   --save_result_path ./magi2-5090.mp4
```

## Common Options

- **Resolution & FPS**: Pass `--resolution 540p|720p` and `--fps 12.5|25` (default: `720p` at `25 fps`), or set `"resolution"` / `"fps"` under `request_defaults`. Explicit `--size HEIGHT WIDTH` (multiples of 16) overrides presets.

| Aspect Ratio | 540p (W × H) | 720p (W × H) |
| --- | --- | --- |
| 16:9 / 9:16 | 896 × 512 / 512 × 896 | 1280 × 720 / 720 × 1280 |
| 4:3 / 3:4 | 832 × 624 / 624 × 832 | 1120 × 832 / 832 × 1120 |
| 1:1 / 21:9 | 720 × 720 / 1120 × 480 | 960 × 960 / 1472 × 640 |

- **Key Config Fields**:
  - `attn_type`: `"flash_attn3"` (default), `"sage_attn2"`, `"sage_attn2_triton"` (SM90), or `"flashinfer_nvfp4"` (5090). Keep `parallel.seq_p_attn_type="ulysses"`.
  - `pre_post_resident` / `first_block_resident` (default `true`): Control GPU residency under block offload; `cpu_offload_block_contiguous: true` packs each offloaded block into one contiguous pinned DMA buffer.
  - `vae_dtype`: Defaults to BF16 for Wan2.2 VAE; set `"vae_dtype": "fp32"` to restore FP32 decoding.
