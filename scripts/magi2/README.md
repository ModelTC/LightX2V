# MAGI-2

[English](README.md) | [简体中文](README_zh.md)

Run all commands from the repository root. The 8-GPU NVIDIA presets require PyTorch 2.11+ and Triton 3.6+ and have been tested with Transformers 5.17.0 and 5.27.1. For 16 MetaX GPUs, see the C500 instructions below.

## Download weights

```bash
src=/path/to/MAGI-2
hf download sand-ai/MAGI-2 --local-dir "$src"
hf download Qwen/Qwen3.5-27B --local-dir "$src/text_encoder"
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir "$src/vae"
hf download earlab/EAR_VAE pretrained_weight/ear_vae_44k.pyt --local-dir "$src/ear_vae"
```

## Run inference

For the 8-GPU NVIDIA launchers, set `lightx2v_path` to the repository root and `model_path` to the weights directory. Run the corresponding command below. The default preset is H100 BF16.

```bash
bash scripts/magi2/run_magi2_t2av_8gpu.sh      # Text to audio and video
bash scripts/magi2/run_magi2_i2av_8gpu.sh      # First frame to audio and video
bash scripts/magi2/run_magi2_ref_8gpu.sh       # Multimodal references
bash scripts/magi2/server/start_server_8gpu.sh # HTTP server
```

For the HTTP server, try the [text](server/post_magi2_t2av.py) or [image](server/post_magi2_i2av.py) client in another terminal.

## Presets

Set `--config_json` to the preset matching your GPU and weights. Adjust duration with `--seconds`, resolution with `--resolution` (540p or 720p) and frame rate with `--fps` (12.5 or 25).

| GPU | Configuration |
| --- | --- |
| H100 80 GB | [BF16](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_offload.json) · [FP8](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_fp8_offload.json) · [FP8 + Sage2](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_fp8_sage_attn2_triton.json) · [FP8 + Sparse Sage2](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_fp8_sage_attn2_sparse.json) |
| RTX 5090 32 GB | [BF16](../../configs/magi2/5090/magi2_5090_8gpu_sp8_ep8_bf16.json) · [FP8](../../configs/magi2/5090/magi2_5090_8gpu_sp8_ep8_fp8.json) · [NVFP4](../../configs/magi2/5090/magi2_5090_8gpu_sp8_ep8_nvfp4.json) |
| 240 GB per GPU | [BF16 fully resident](../../configs/magi2/magi2_8gpu_sp8_ep8.json) |
| Moore Threads S5000 | [BF16 offload](../../configs/magi2/platforms/musa_s5000/magi2_8gpu_sp8_ep8_musa_offload.json) · [FP8](../../configs/magi2/platforms/musa_s5000/magi2_8gpu_sp8_ep8_musa_fp8.json) · [FP8 offload](../../configs/magi2/platforms/musa_s5000/magi2_8gpu_sp8_ep8_musa_fp8_offload.json) |
| Hygon BW1000 | [8 DCUs, BF16](../../configs/magi2/platforms/hygon_bw1000/magi2_bw1000_8gpu_sp8_ep8_bf16.json) · [8 DCUs, resident service](../../configs/magi2/platforms/hygon_bw1000/magi2_bw1000_8gpu_resident.json) · [16 DCUs, resident service](../../configs/magi2/platforms/hygon_bw1000/magi2_bw1000_16gpu_resident.json) |
| MetaX C500 64 GiB × 16 | [BF16](../../configs/magi2/platforms/metax_c500/magi2_c500_16gpu_sp16_ep16_offload.json) |
| Cambricon MLU590 × 8 | [BF16 offload](../../configs/magi2/platforms/mlu590/magi2_8gpu.json) |
| Biren BR166M | [540p · 12.5 fps](../../configs/magi2/platforms/biren_br166m/magi2_biren_8gpu_sp8_ep8_540p_12p5hz.json) · [720p · 25 fps](../../configs/magi2/platforms/biren_br166m/magi2_biren_8gpu_sp8_ep8_720p_25hz.json) |

For BR166M, install `torch_br` and `lightx2v-patch-biren` and set `PLATFORM=biren_supa`. The loader quantizes only routed experts to W8A16 from the original BF16 checkpoint. Omit `--seconds`, `--resolution` and `--fps` from the launcher to use the preset’s five-second duration, resolution and frame rate.

For S5000, set `PLATFORM=musa` and point `model_path` at the model root. The FP8 presets require offline E4M3 weights in both `base/` and `text_encoder/`. Each output channel has one FP32 scale. The loader accepts `fp8-sgl` and `fp8-triton` metadata. Linear layers and MoE quantize activations per token at inference. Attention runs in BF16.

For BW1000, set `MODEL_PATH` to the model root and run [8-DCU inference](run_magi2_t2av_hygon_8gpu.sh) or the [resident service](server/start_hygon_resident.sh). For 16 DCUs, set `NNODES=2`, `MASTER_ADDR` and `NODE_RANK` (0 or 1) on each node.

For eight MLU590s on one node (SP8 and EP8), install Cambricon PyTorch and `torch_mlu_ops`, set `MAGI2_MODEL_PATH` to the model root and run the [8-MLU inference script](../platforms/mlu/run_magi2_8card.sh). The `flash_attn3` setting uses the same entry point as MUSA and dispatches to FlashAttention from `torch_mlu_ops` on MLU.

Dense Sage2 requires `sageattention` with `return_lse=True`. Sparse Sage2 defaults to `sage2_sparsity=0.8` and may affect output quality.

## Quantized weights

For FP8 or NVFP4 weights, see the [quantization skill](../../tools/convert/quantize/SKILL.md#other-models-and-backends).

## 16 × MetaX C500 (64 GiB)

The [single-node BF16 preset](../../configs/magi2/platforms/metax_c500/magi2_c500_16gpu_sp16_ep16_offload.json) generates a 10-second 720p video with audio using 16 Euler steps and parallel Turbo VAE decoding. Prepare the checkpoints above and run from the repository root.

- Tested with MetaX PyTorch 2.10 and Transformers 5.17.0. Use FlashAttention 2.6.3 with LSE output, `mcoplib` and `mctlassEx` builds compatible with your MACA and PyTorch versions. Media I/O requires PyAV, FFmpeg, OpenCV, Pillow and pillow-heif.
- Order visible devices by interconnect locality. SP16 splits ranks 0–7 and 8–15 into two Ulysses groups. Matching ranks across groups exchange KV. With `parallel.ep_use_attn_mesh`, EP16 reuses both mesh dimensions and assigns one MoE head per rank.
- Shard the dense BF16 projections of 22 resident blocks within each group of eight. The other 18 blocks need about 630 GiB of pinned host memory across the node. Allow memory locking and leave extra host memory for loading, encoders and runtime overhead.
- `MAGI2_MOE_MAX_H_GB` limits the local MoE Gate/Up tensor per chunk on each device. MetaX defaults to 0.5 GiB (8,192 tokens). Set it to `0.25` for 4,096 tokens. The budget covers only this tensor and is independent of EP communication chunking.
- The preset compiles the DiT, synchronizes after each block and runs Turbo VAE without compilation. Keep weights and communication unquantized. Leave EP chunking, slot graphs and LoRA disabled.

```bash
export PLATFORM=metax_cuda DTYPE=BF16
export TORCHINDUCTOR_COMPILE_THREADS=1
torchrun --standalone --nproc_per_node=16 -m lightx2v.infer \
  --model_cls magi2 --task t2av --model_path "$src" \
  --config_json configs/magi2/platforms/metax_c500/magi2_c500_16gpu_sp16_ep16_offload.json \
  --prompt "A red sailboat crosses an alpine lake. Soft wind and rippling water." \
  --seconds 10 --aspect_ratio 16:9 --seed 42 \
  --save_result_path ./magi2-c500.mp4
```

For 5–30 second text requests and 10-second multimodal reference requests, we used 18 resident blocks to leave more device memory for long sequences. The following `jq` command creates a copy of the preset and changes only `offload_resident_blocks`. The 22 offloaded blocks then need about 770 GiB of pinned host memory. Start the server and submit requests with the [T2AV client](server/post_magi2_t2av.py). For references, use `task="t2av"` with an ordered `reference_groups` list. Give each group an `image_path` or `video_path` readable by the server.

```bash
jq '.offload_resident_blocks = 18' configs/magi2/platforms/metax_c500/magi2_c500_16gpu_sp16_ep16_offload.json > ./c500-service.json
PLATFORM=metax_cuda DTYPE=BF16 TORCHINDUCTOR_COMPILE_THREADS=1 \
  torchrun --standalone --nproc_per_node=16 -m lightx2v.server \
  --model_cls magi2 --model_path "$src" \
  --config_json ./c500-service.json --host 127.0.0.1 --port 8000
```

Run `python -m unittest discover -s tests/magi2` with CPU PyTorch to test sharding and exchange order. With `PLATFORM=metax_cuda DTYPE=BF16` and one visible GPU, the same command also checks configuration loading, FA2, MoE and GELU without checkpoints.
