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
- The original Wan2.2 VAE uses BF16 for encoding and decoding by default. Set `"vae_dtype": "fp32"` at the top level to reproduce the previous FP32 decoding path. This option leaves TurboVAE, the audio VAE and MAGI-2-preview unchanged.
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
- **Compile & Warmup**: Both `"use_compile": true` and `"warmup": true` are enabled in the H100 and fully resident presets and can be disabled independently by setting either key to `false`.

### 8 × RTX 5090 (32 GiB)

| Preset | Routed experts | Attention | SP / EP communication |
|---|---|---|---|
| [BF16](../../configs/magi2/magi2_5090_bf16.json) | BF16 | SageAttention 2 | BF16 |
| [FP8](../../configs/magi2/magi2_5090_fp8.json) | FP8 with FP16 accumulation | SageAttention 2 | FP8 |
| [NVFP4](../../configs/magi2/magi2_5090_nvfp4.json) | NVFP4 W4A4 | FlashInfer NVFP4 | FP8 |

All three presets use SP8, EP8, block offload, overlapped EP communication and parallel Wan BF16 decoding. They default to 10 silent seconds and 16 steps. The NVFP4 preset pipelines two local Q heads at a time. Both quantized presets use FP8 inputs and FP16 accumulation for dense projections and the text encoder. This requires the SM120 FP8 kernel in the LightX2V CUDA extension. Allow about 650 GiB of host memory for pinned FP8 weights plus loading headroom.

#### Install FlashInfer NVFP4

Run from the repository root in a dedicated LightX2V environment. The tested stack uses RTX 5090, PyTorch 2.11, CUDA 13.0 and Triton 3.6. Check the CUDA Toolkit with `nvcc --version` and allow a writable cache for first-run JIT compilation. See the [FlashInfer installation guide](https://docs.flashinfer.ai/installation.html). For the first two presets, install SageAttention 2 with `return_lse` support (tested with 2.2) and skip this step.

```bash
python -m pip install "flashinfer-python==0.7.8" "nvidia-cutlass-dsl[cu13]==4.8.1" ninja
python - <<'PYTHON'
import torch
from flashinfer import nvfp4_attention_sm120_fwd
from lightx2v.common.ops.mm.fp8_f16_accum import fp8_f16_accum_mm_unavailable_reason

assert torch.cuda.get_device_capability() == (12, 0)
reason = fp8_f16_accum_mm_unavailable_reason()
if reason:
    raise RuntimeError(reason)
print(torch.__version__, torch.version.cuda, nvfp4_attention_sm120_fwd.__name__)
PYTHON
```

#### Convert weights and run inference

From the repository root, set `src` to the original BF16 checkpoint directory and `fp8` and `nvfp4` to fresh output directories. Both conversions read BF16 directly and share the text encoder and original VAEs. Regenerate older `fp8-sgl` checkpoints. Use `--overwrite` only when replacing existing output shards.

```bash
src=/path/to/MAGI-2-Dev
fp8=/path/to/magi2-fp8
nvfp4=/path/to/magi2-nvfp4
export PYTHONPATH="$PWD:${PYTHONPATH:-}" DTYPE=BF16 PYTORCH_ALLOC_CONF=expandable_segments:True
torchrun --standalone --nproc_per_node=8 -m tools.convert.quant_magi2 \
  --model_path "$src" --output_path "$fp8" --scheme fp8-f16-accum
torchrun --standalone --nproc_per_node=8 -m tools.convert.quant_magi2 \
  --model_path "$src" --output_path "$nvfp4" --scheme fp8-f16-accum --components base --experts nvfp4
ln -s "$(realpath "$fp8/text_encoder")" "$nvfp4/text_encoder"
for path in "$fp8" "$nvfp4"; do
  for component in vae ear_vae; do
    ln -s "$(realpath "$src/$component")" "$path/$component"
  done
done

model_path="$nvfp4"
torchrun --standalone --nproc_per_node=8 -m lightx2v.infer \
  --model_cls magi2 --task t2av --model_path "$model_path" \
  --config_json configs/magi2/magi2_5090_nvfp4.json \
  --prompt "A mountain biker racing down a winding forest trail." \
  --save_result_path ./magi2-5090.mp4
```

Change both `model_path` and `--config_json` when switching presets. BF16 uses the original weights. Skip conversion for existing compatible checkpoints. NVFP4 attention uses three waves. The 5090 defaults use 32768 local rows per chunk and share input quantization for compatible FP8 projections. Warmup, compilation and caching are off. Set top-level `"taylor_skip_steps": [5, 7, 9, 11]` for first-order extrapolation (may affect quality) or `"use_compile": true` for compilation. For CUDA Graphs on fixed offload slots, also set `"magi2_fullgraph": true` and `"magi2_slot_graph": true`. All local tokens must fit in one chunk.

### MAGI-2 FP8 on eight H100 GPUs

From the repository root, install the NVIDIA Triton kernels and run inference with a converted model directory. This preset uses SP8, EP8, block offload and 16 sampling steps.

```bash
python -m pip install -e lightx2v_kernel/nvidia/triton
DTYPE=BF16 torchrun --standalone --nproc_per_node=8 -m lightx2v.infer \
  --model_cls magi2 --task t2av --model_path /data/models/magi2-fp8 \
  --config_json configs/magi2/magi2_8gpu_sp8_ep8_fp8_offload.json \
  --prompt "Waves wash over a rocky beach at dawn." --save_result_path ./magi2-fp8.mp4
```

To convert a full-precision checkpoint, choose a separate empty output directory and run both commands from the repository root. The first command also supports single-process Python. Use `--resume` only for interrupted conversions from the same source.

```bash
src=/path/to/MAGI-2-Dev
dst=/path/to/new-magi2-fp8
torchrun --standalone --nproc_per_node=8 tools/convert/quant_magi2.py --model_path "$src" --output_path "$dst"
python tools/convert/quant_magi2_vae.py --model_path "$src" --output_path "$dst"
```

- The [FP8 config](../../configs/magi2/magi2_8gpu_sp8_ep8_fp8_offload.json) uses `fp8-triton` and requires Triton with Gluon support. Keep `DTYPE=BF16`. The loader maps `fp8-sgl` in legacy configs and DiT and Qwen checkpoint indexes to `fp8-triton`.
- Quantized DiT, Qwen and εar-VAE linears use E4M3 weights per output channel and dynamic per-token activation scales. Routed experts use Triton input quantization with MAGI-2 Gluon/Triton FP8 grouped matrix multiplication. Routers, mHC and normalization retain higher precision.
- Most VAE convolution weights use FP8 storage. On H100 they are dequantized once at load time. Turbo and Wan use BF16 convolution by default. εar uses FP32 convolution. Use these checkpoints with the LightX2V loader for the single-stage MAGI-2 model.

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
