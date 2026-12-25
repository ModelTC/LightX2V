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
- **Compile & Warmup**: Both `"use_compile": true` and `"warmup": true` are enabled by default in the config JSONs and can be disabled independently by setting either key to `false`.

### 8 × RTX 5090 (32 GiB)

- Official MAGI-2 optionally supports first-order velocity extrapolation inspired by [TaylorSeer](https://github.com/Shenyi-Z/TaylorSeer). With top-level `"taylor_skip_steps": [6, 9]`, a 16-step request runs 14 full DiT forwards and all 16 Euler updates. Steps 6 and 9 extrapolate the two most recent real predictions using separate audio and video schedules. Use strictly increasing one-based indices with at most two consecutive skips and keep the first two and final steps. Omit the option or use `[]` to disable it. History is per request. Check appearance and motion when changing the skip list or step count.

The [SM120 config](../../configs/magi2/magi2_5090.json) uses SP8, EP8 and the SM120 FP8 × FP8 kernel with FP16 accumulation from the LightX2V CUDA extension. Tested with PyTorch 2.11 + CUDA 13.0, Triton 3.6, SageAttention 2.2, Transformers 5.17.0 and tokenizers 0.23.3. Allow about 650 GiB of host memory for pinned FP8 weights across eight ranks plus loading headroom.

From the repository root, set `src` to the original BF16 checkpoint directory and `fp8` and `nvfp4` to fresh output directories. Both conversions read BF16 directly and share the text encoder and original VAEs. Regenerate older `fp8-sgl` checkpoints. Use `--overwrite` only when replacing existing output shards.

```bash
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

model_path="$fp8"  # or "$nvfp4"
MAGI2_MOE_MAX_H_GB=1 torchrun --standalone --nproc_per_node=8 --numa-binding=node scripts/magi2/benchmark.py \
  --model_cls magi2 --task t2av --model_path "$model_path" \
  --config_json configs/magi2/magi2_5090.json \
  --prompt 'A red sailboat crosses a calm lake at sunset, mountains reflected in the water.' \
  --save_result_path "save_results/$(basename "$model_path").mp4" \
  --warmups 0 --repeats 1 --durations 10 30 --json "save_results/$(basename "$model_path").json" \
  --save-latents "save_results/$(basename "$model_path").pt"
```

- The [eight-card RTX 5090 pipeline preset](../../configs/magi2/magi2_5090_overlap.json) targets 10-second 720p requests with NVFP4 routed experts, FlashInfer and all 16 forwards. Use the `$nvfp4` checkpoint above with `MAGI2_MOE_MAX_H_GB=2`. The original preset remains available.
- The [5090 compile preset](../../configs/magi2/magi2_5090_compile.json) uses Inductor with `magi2_fullgraph` per dense and MoE DiT block family. Use `TORCH_LOGS=graph_breaks,recompiles` to check tracing. The first call includes compilation. New input shapes may trigger new graphs.
- The [5090 compile and CUDA Graph preset](../../configs/magi2/magi2_5090_compile_graph.json) enables `magi2_slot_graph` to capture compute per fixed GPU weight slot while keeping prefetch outside capture. The first use warms each slot and the second captures and replays it. Leave Inductor automatic capture disabled to avoid nested graphs. Use this with MAGI-2 Dev, all blocks offloaded and no LoRA. Local rows must fit in `token_chunk_size`. Use the compile preset for longer sequences. Each new sequence recaptures the graphs.
- `parallel.sp_head_chunk=2` pipelines Ulysses in pairs of local Q heads. Each rank must own one KV head and the chunk size must divide the local Q count. K/V travel with the first chunk and are packed once per layer. Quantized returns fuse decoding, gating and layout conversion. Set this option to 0 or omit it to disable pipelining. `nvfp4_attn_waves=3` batches up to three times the SM count in query tiles, reducing quantization and attention launches. Reduce it to 1 if longer clips need more memory.
- The pipeline preset uses 32768 local MLP rows and `parallel.ep_chunk_size=3584`. Enabling `share_moe_input_quant` also fuses SwiGLU7 and FP8 quantization for compatible shared experts. These settings use additional temporary storage. Gains depend on sequence length.
- Optional `nvfp4_attn_scale_divisors` restricts the E4M3 scale search per 16 Q/K/V values. The default tries all divisors from 4 through 7 in increments of 0.5. A calibrated subset such as `[4, 6, 6.5]` evaluates only three candidates and changes numerical results. Expert weight and activation global gains are independent of this setting.
- SM120 can also use `attn_type="flashinfer_nvfp4"`. Install [FlashInfer](https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/nvfp4_attention_sm120.py) with the SM120 NVFP4 forward API. We tested `flashinfer-python==0.7.8` and CUTLASS DSL 4.8.1 in an isolated CUDA 13 environment. This backend uses the same grouped Q schedule, NVFP4 packing, tail mask and sink correction as `sage_attn3`. It runs without the Sage3 extension. Allow for JIT compilation on first use.
- With `parallel.overlap_ep=true`, set `parallel.ep_chunk_size` to pipeline dispatch and return across local row chunks. Try 2048 for FP8 communication with 8192 local MLP rows on eight 5090s. Omitting it sends one chunk. The ranked MoE workspace target `MAGI2_MOE_MAX_H_GB` defaults to 2 GiB. Both settings affect the speed and peak memory tradeoff. Set `share_moe_input_quant=true` to quantize the FP8 input once for split and both shared projections in eager and compiled FP8-F16 mode. It is off by default because EP overlap can hide the cost of separate quantizations. EP chunking and compressed EP transfers apply to the fused path without LoRA.
- Requests that omit audio generation and audio references skip loading the audio VAE. The original Wan2.2 video VAE defaults to BF16.
- Default output is silent 720p at 25 fps with 16 steps. Request time includes encoding, denoising, parallel BF16 Wan2.2 decoding and MP4 output. Model loading is excluded. `--durations` runs several lengths on the same model and adds a duration suffix to each output. This example runs once per length, including compilation in the first request. For steady-state measurements use `--warmups 1 --repeats 3`. Omit `--numa-binding=node` if numactl is unavailable.
- `fp8-f16-accum` uses per-channel weight qmax 14 and per-token input qmax 7. Routed experts fuse SwiGLU7 with intermediate activation quantization. Optional `--experts nvfp4` runs routed experts with native W4A4, packed E2M1, one E4M3 scale per 16 values and a global weight multiplier of 1/448. Routing, normalization and mHC retain high precision.
- Set `parallel.seq_p_quant_scheme` and `parallel.ep_quant_scheme` independently to `fp8` or `fp4` for Ulysses and expert transfers. Omitting a field preserves the original transfer dtype. FP4 generally incurs larger errors. `token_chunk_size` bounds local rows for the adapters and MLP and enables residual storage reuse in eager mode. Attention still covers the entire valid sequence.
- `offload_resident_blocks` overrides `first_block_resident`. Keeping all multimodal layers resident when the budget allows saves two staging slots. To run BF16 remove the four DiT and text encoder quantization settings and both communication quantization fields. When RAM is limited use `pin_cpu_weights=false`. Optional `pin_expert_down_blocks` pins down projections for a uniformly distributed subset of MoE layers at about 1 GiB per layer per rank.
- The default is `sage_attn2`. For `sage_attn3` on SM120, install SageAttention3 and build the private extension from source including CUTLASS. Set `sage_src` to the SageAttention source root and `deps` to the extension output directory. MAGI-2 attention sinks require correct log-sum-exp and tail masking. The build patches only a temporary copy.

```bash
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH" LIBRARY_PATH="$CUDA_HOME/lib64/stubs:${LIBRARY_PATH:-}"
python scripts/magi2/build_sage3_lse.py "$sage_src/sageattention3_blackwell" "$deps"
export PYTHONPATH="$deps:$PYTHONPATH"
```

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
