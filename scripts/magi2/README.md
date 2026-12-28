# MAGI-2

[English](README.md) | [简体中文](README_zh.md)

MAGI-2 generates video with synchronized audio from a text prompt, a first frame or multimodal references. Run the commands below from the repository root.

## Download weights

Set `model_path` to the directory that will contain the model and its encoders and decoders.

```bash
model_path=/path/to/MAGI-2
hf download sand-ai/MAGI-2 --local-dir "$model_path"
hf download Qwen/Qwen3.5-27B --local-dir "$model_path/text_encoder"
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir "$model_path/vae"
hf download earlab/EAR_VAE pretrained_weight/ear_vae_44k.pyt --local-dir "$model_path/ear_vae"
```

## Run inference on 8 H100 GPUs

The 8-GPU NVIDIA presets require PyTorch 2.11+ and Triton 3.6+. Tested Transformers versions are 5.17.0 and 5.27.1.

### First run with BF16 weights

In the same shell, use the weights downloaded above to generate a 10-second video with audio at 720p and 25 fps. The BF16 preset uses 16 denoising steps.

```bash
lightx2v_path="$PWD"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
source scripts/base/base.sh
mkdir -p save_results

torchrun --standalone --nproc_per_node=8 -m lightx2v.infer \
  --model_cls magi2 --task t2av \
  --model_path "$model_path" \
  --config_json configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_offload.json \
  --prompt "A golden retriever runs along the beach at sunset. Waves break on the shore." \
  --seconds 10.0 --aspect_ratio 16:9 --resolution 720p --fps 25 \
  --seed 42 --save_result_path save_results/magi2_t2av.mp4
```

### Choose a launcher

Set `lightx2v_path` to the repository root and `model_path` to the matching weights directory in the script you choose. **Both T2AV launchers default to FP8.** To use the original BF16 weights, set `--config_json` in the dense launcher to the BF16 preset shown above.

| Task | Script | Default H100 preset |
| --- | --- | --- |
| Text to audio and video (T2AV) | [run_magi2_t2av_8gpu.sh](run_magi2_t2av_8gpu.sh) | FP8 + Triton Sage2 |
| Text to audio and video with sparse attention | [run_magi2_t2av_8gpu_sparse.sh](run_magi2_t2av_8gpu_sparse.sh) | FP8 + Sparse Sage2 (80%) |
| First frame to audio and video (I2AV, `--image_path`) | [run_magi2_i2av_8gpu.sh](run_magi2_i2av_8gpu.sh) | BF16 + FA3 |
| Multimodal references (`--reference_groups`) | [run_magi2_ref_8gpu.sh](run_magi2_ref_8gpu.sh) | BF16 + FA3 |
| HTTP server | [server/start_server_8gpu.sh](server/start_server_8gpu.sh) | BF16 + FA3 |

For example, run `bash scripts/magi2/run_magi2_t2av_8gpu.sh` for text input. If you start the HTTP server, run the [text client](server/post_magi2_t2av.py) or [image client](server/post_magi2_i2av.py) in another terminal.

### Set duration, resolution and frame rate

Flags in the launcher override `request_defaults` in the JSON preset. Both T2AV scripts set `--seconds 10.0 --aspect_ratio 16:9 --resolution 720p --fps 25`. For 540p at 12.5 fps, change both `--resolution` and `--fps`.

| Example | Width × height | Flags |
| --- | --- | --- |
| 540p at 12.5 fps | 896 × 512 | `--aspect_ratio 16:9 --resolution 540p --fps 12.5` |
| 720p at 25 fps | 1280 × 720 | `--aspect_ratio 16:9 --resolution 720p --fps 25` |

See [output presets](../../lightx2v/models/networks/magi2/output_spec.py) for other aspect ratios. Use `--save_result_path` to change the output file.

## Presets

Set `--config_json` to the preset for your hardware and weights.

| Hardware | Presets |
| --- | --- |
| H100 80 GB | [BF16 + FA3](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_offload.json) · [FP8 + FA3](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_fp8_offload.json) · [FP8 + Triton Sage2](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_fp8_sage_attn2_triton.json) · [FP8 + Sparse Sage2](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_fp8_sage_attn2_sparse.json) |
| RTX 5090 32 GB | [BF16](../../configs/magi2/5090/magi2_5090_8gpu_sp8_ep8_bf16.json) · [FP8](../../configs/magi2/5090/magi2_5090_8gpu_sp8_ep8_fp8.json) · [NVFP4 attention](../../configs/magi2/5090/magi2_5090_8gpu_sp8_ep8_nvfp4.json) |
| 240 GB per device | [BF16 fully resident](../../configs/magi2/magi2_8gpu_sp8_ep8.json) |
| Ascend NPU × 8 | [MindIE](../../configs/magi2/platforms/ascend_npu/magi2_npu_sp8_ep8_mindie.json) · [MindIE BF16](../../configs/magi2/platforms/ascend_npu/magi2_npu_sp8_ep8_mindie_bf16.json) · [MindIE W8A8](../../configs/magi2/platforms/ascend_npu/magi2_npu_sp8_ep8_mindie_w8a8.json) · [RainFusion BF16](../../configs/magi2/platforms/ascend_npu/magi2_npu_sp8_ep8_mindie_rainfusion_bf16.json) · [RainFusion FP8](../../configs/magi2/platforms/ascend_npu/magi2_npu_sp8_ep8_mindie_rainfusion_fp8.json) |
| Moore Threads S5000 | [BF16 offload](../../configs/magi2/platforms/musa_s5000/magi2_8gpu_sp8_ep8_musa_offload.json) · [FP8](../../configs/magi2/platforms/musa_s5000/magi2_8gpu_sp8_ep8_musa_fp8.json) · [FP8 offload](../../configs/magi2/platforms/musa_s5000/magi2_8gpu_sp8_ep8_musa_fp8_offload.json) |
| Hygon BW1000 | [8 DCUs, BF16](../../configs/magi2/platforms/hygon_bw1000/magi2_bw1000_8gpu_sp8_ep8_bf16.json) · [8 DCUs, resident service](../../configs/magi2/platforms/hygon_bw1000/magi2_bw1000_8gpu_resident.json) · [16 DCUs, resident service](../../configs/magi2/platforms/hygon_bw1000/magi2_bw1000_16gpu_resident.json) |
| MetaX C500 64 GiB × 16 | [BF16](../../configs/magi2/platforms/metax_c500/magi2_c500_16gpu_sp16_ep16_offload.json) |
| Cambricon MLU590 × 8 | [BF16 offload](../../configs/magi2/platforms/mlu590/magi2_8gpu.json) |
| Biren BR166M | [540p / 12.5 fps](../../configs/magi2/platforms/biren_br166m/magi2_biren_8gpu_sp8_ep8_540p_12p5hz.json) · [720p / 25 fps](../../configs/magi2/platforms/biren_br166m/magi2_biren_8gpu_sp8_ep8_720p_25hz.json) |

### NVIDIA weights and attention

- The **H100** FP8 presets use `fp8-triton` weights in both `base/` and `text_encoder/`. The original Sage2 backend also serves as the fallback for dense Triton Sage2. It requires `sageattention` with `return_lse=True`. Sparse Sage2 defaults to `sage2_sparsity=0.8`, which may affect output quality.
- On **RTX 5090**, the FP8 and NVFP4 presets both use `fp8-f16-accum` weights. The FP8 preset uses Sage2, while the NVFP4 preset uses FlashInfer NVFP4 attention. See the [quantization guide](../../tools/convert/quantize/SKILL.md#other-models-and-backends) for checkpoint formats.

### Platform setup

- On **Moore Threads S5000**, set `PLATFORM=musa`. The FP8 presets require offline E4M3 weights in `base/` and `text_encoder/`, with one FP32 scale per output channel. The loader accepts `fp8-sgl` and `fp8-triton` metadata. Linear layers and MoE quantize activations per token. Attention runs in BF16.
- On **Hygon BW1000**, set `MODEL_PATH` to the model root and start the [resident service](server/start_hygon_resident.sh). For 16 DCUs, set `NNODES=2` and the same `MASTER_ADDR` on both nodes. Set `NODE_RANK` to 0 on one node and 1 on the other.
- On **Cambricon MLU590**, install Cambricon PyTorch and `torch_mlu_ops`, set `MAGI2_MODEL_PATH` to the model root and run the [single-node 8-MLU launcher](../platforms/mlu/run_magi2_8card.sh) with SP8 and EP8. The `flash_attn3` setting selects FlashAttention from `torch_mlu_ops`.
- On **Biren BR166M**, install `torch_br` and `lightx2v-patch-biren` and set `PLATFORM=biren_supa`. The loader quantizes only routed experts to W8A16 from the original BF16 checkpoint. Omit `--seconds`, `--resolution` and `--fps` to use the preset’s five-second duration, resolution and frame rate.
