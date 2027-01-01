# MAGI-2

[English](README.md) | [简体中文](README_zh.md)

LightX2V supports MAGI-2 inference across **seven accelerator platforms**, including NVIDIA H100 and RTX 5090, Ascend 950 NPU, Moore Threads S5000, Hygon BW1000, MetaX C500, Cambricon MLU590, and Biren BR166M.

Our [MAGI-2 inference optimization blog post](https://light-ai.top/LightX2V-BLOG/posts/MAGI-2-Inference-Optimization/) covers sparse attention, GPU weight residency, and deployment across all seven platforms.

Generate video with synchronized audio from a text prompt, a first frame, or multimodal references. [Choose a configuration for your hardware](#inference-configurations-by-platform). Run the commands below from the repository root.

## Download weights

Choose one of the two options below. Set `model_path` to the directory where you want to store the model.

### 🔥 FP8 weights (Recommended)

[lightx2v/MAGI-2-FP8](https://huggingface.co/lightx2v/MAGI-2-FP8) includes the FP8 DiT and Qwen3.5 text encoder, plus the audio and video VAEs in their original precision. The complete download is about 521 GB.

```bash
model_path=/path/to/MAGI-2-FP8
hf download lightx2v/MAGI-2-FP8 --local-dir "$model_path"
```

Pass the downloaded directory as `--model_path`. The H100 FA3 preset detects FP8 from the weight indexes without any changes to the JSON configuration.

### Original BF16 weights

Download [sand-ai/MAGI-2](https://huggingface.co/sand-ai/MAGI-2) and its text encoder and audio and video VAEs.

```bash
model_path=/path/to/MAGI-2
hf download sand-ai/MAGI-2 --local-dir "$model_path/base"
hf download sand-ai/MAGI-2-TurboVAED --local-dir "$model_path/turbo_vae"
hf download Qwen/Qwen3.5-27B --local-dir "$model_path/text_encoder"
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir "$model_path/vae"
hf download earlab/EAR_VAE pretrained_weight/ear_vae_44k.pyt --local-dir "$model_path/ear_vae"
```

You can also [convert the complete BF16 directory to FP8 locally](../../tools/convert/quantize/SKILL.md#magi-2).

## Run inference on 8 H100 GPUs

The 8-GPU NVIDIA presets require PyTorch 2.11+ and Triton 3.6+. Tested Transformers versions are 5.17.0 and 5.27.1.

For NVIDIA inference, you can pull the LightX2V Docker image on the host.

```bash
docker pull lightx2v/lightx2v:261230-torch211-cu130
```

### First run with FP8 or BF16 weights

In the same shell, use the weights downloaded above to generate a 10-second video with audio at 720p and 25 fps. The FA3 preset uses 16 denoising steps.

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

Set `lightx2v_path` to the repository root and `model_path` to the matching weights directory in the script you choose. **All T2AV launchers default to FP8.** To use the original BF16 weights, set `--config_json` in the dense launcher to the FA3 preset shown above.

| Task | Script | Default H100 preset |
| --- | --- | --- |
| Text to audio and video (T2AV) | [run_magi2_t2av_8gpu.sh](run_magi2_t2av_8gpu.sh) | FP8 + Triton Sage2 |
| T2AV with progressive resolution | [run_magi2_t2av_8gpu_progressive.sh](run_magi2_t2av_8gpu_progressive.sh) | FP8 + Triton Sage2 |
| Text to audio and video with sparse attention | [run_magi2_t2av_8gpu_sparse.sh](run_magi2_t2av_8gpu_sparse.sh) | FP8 + Sparse Sage2 (80%) |
| First frame to audio and video (I2AV, `--image_path`) | [run_magi2_i2av_8gpu.sh](run_magi2_i2av_8gpu.sh) | BF16 or FP8 + FA3 |
| Multimodal references (`--reference_groups`) | [run_magi2_ref_8gpu.sh](run_magi2_ref_8gpu.sh) | BF16 + FA3 |
| HTTP server | [server/start_server_8gpu.sh](server/start_server_8gpu.sh) | BF16 + FA3 |

For example, run `bash scripts/magi2/run_magi2_t2av_8gpu.sh` for text input. If you start the HTTP server, run the [text client](server/post_magi2_t2av.py) or [image client](server/post_magi2_i2av.py) in another terminal.

### Progressive resolution for T2AV

The standard launcher runs all 16 steps at 720p and 25 fps. Progressive resolution starts at 540p and keeps both stages at 25 fps.

Run `MODEL_PATH="$model_path" bash scripts/magi2/run_magi2_t2av_8gpu_progressive.sh` or add `--progressive_resolution --infer_steps 16` to the standard command. To enable this mode by default, set `"progressive_resolution": true` under `request_defaults`. Progressive resolution runs every step even if the preset specifies Taylor step skipping.

For the default 10-second, 16:9 clip, the two stages work as follows.

1. Run 16 denoising steps at 540p (896 × 512). Decode 249 frames without repeating the last frame. Resize each frame to 720p (1280 × 720) using bilinear interpolation in pixel space. Re-encode all 249 frames in memory with the Wan2.2 VAE and keep the full audio latent sequence.
2. Add noise to the video and audio latents using their respective noise levels at the start of step 13. Denoise them together at 720p for steps 13–16 of the original schedule. After the final decode, repeat the last frame once to produce 250 frames at 25 fps.

No intermediate MP4 or MAGI-2 Preview weights are required.

### Set duration, resolution and frame rate

Flags in the launcher override `request_defaults` in the JSON preset. All T2AV scripts set `--seconds 10.0 --aspect_ratio 16:9 --resolution 720p --fps 25`. For single-stage 540p output at 12.5 fps, use the standard launcher and change both `--resolution` and `--fps`.

| Example | Width × height | Flags |
| --- | --- | --- |
| 540p at 12.5 fps | 896 × 512 | `--aspect_ratio 16:9 --resolution 540p --fps 12.5` |
| 720p at 25 fps | 1280 × 720 | `--aspect_ratio 16:9 --resolution 720p --fps 25` |

See [output presets](../../lightx2v/models/networks/magi2/output_spec.py) for other aspect ratios. Use `--save_result_path` to change the output file.

## Inference configurations by platform

Set `--config_json` to the preset for your hardware and weights.

| Hardware | Presets |
| --- | --- |
| H100 80 GB | [BF16 + FA3](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_offload.json) · [FP8 + FA3](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_fp8_offload.json) · [FP8 + Triton Sage2](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_fp8_sage_attn2_triton.json) · [FP8 + Sparse Sage2](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_fp8_sage_attn2_sparse.json) |
| RTX 5090 32 GB | [BF16](../../configs/magi2/5090/magi2_5090_8gpu_sp8_ep8_bf16.json) · [FP8](../../configs/magi2/5090/magi2_5090_8gpu_sp8_ep8_fp8.json) · [NVFP4 attention](../../configs/magi2/5090/magi2_5090_8gpu_sp8_ep8_nvfp4.json) |
| Ascend 950 NPU | [MindIE](../../configs/magi2/platforms/ascend_npu/magi2_npu_sp8_ep8_mindie.json) · [MindIE BF16](../../configs/magi2/platforms/ascend_npu/magi2_npu_sp8_ep8_mindie_bf16.json) · [MindIE W8A8](../../configs/magi2/platforms/ascend_npu/magi2_npu_sp8_ep8_mindie_w8a8.json) · [RainFusion BF16](../../configs/magi2/platforms/ascend_npu/magi2_npu_sp8_ep8_mindie_rainfusion_bf16.json) · [RainFusion FP8](../../configs/magi2/platforms/ascend_npu/magi2_npu_sp8_ep8_mindie_rainfusion_fp8.json) |
| Moore Threads S5000 | [BF16 offload](../../configs/magi2/platforms/musa_s5000/magi2_8gpu_sp8_ep8_musa_offload.json) · [FP8](../../configs/magi2/platforms/musa_s5000/magi2_8gpu_sp8_ep8_musa_fp8.json) · [FP8 offload](../../configs/magi2/platforms/musa_s5000/magi2_8gpu_sp8_ep8_musa_fp8_offload.json) |
| Hygon BW1000 | [8 DCUs, BF16](../../configs/magi2/platforms/hygon_bw1000/magi2_bw1000_8gpu_sp8_ep8_bf16.json) · [8 DCUs, resident service](../../configs/magi2/platforms/hygon_bw1000/magi2_bw1000_8gpu_resident.json) · [16 DCUs, resident service](../../configs/magi2/platforms/hygon_bw1000/magi2_bw1000_16gpu_resident.json) |
| MetaX C500 | [BF16](../../configs/magi2/platforms/metax_c500/magi2_c500_16gpu_sp16_ep16_offload.json) |
| Cambricon MLU590 | [BF16 offload](../../configs/magi2/platforms/mlu590/magi2_8gpu.json) |
| Biren BR166M | [540p / 12.5 fps](../../configs/magi2/platforms/biren_br166m/magi2_biren_8gpu_sp8_ep8_540p_12p5hz.json) · [720p / 25 fps](../../configs/magi2/platforms/biren_br166m/magi2_biren_8gpu_sp8_ep8_720p_25hz.json) |

## Community benchmark: streaming experts from two NVMe drives

On two RTX 5090 D GPUs (32 GB each) with 96 GB of host RAM, a locally modified LightX2V runtime streamed RBA NVFP4 experts from disk. In every MoE layer, rank 0 read heads 0–7 from one drive and rank 1 read heads 8–15 from the other. This lets both ranks read the same layer concurrently. Alternating whole layers would put both readers on the same drive.

With three reference images, seed 42 and a 720p target at 12.5 fps, the first three of six denoising steps took **247.758 s on one drive and 203.843 s on two** (17.72% less time). This was one paired run, single drive first. It measures only those steps, excludes encoding and decoding, and does not establish end-to-end performance for the standard launchers above.

See the [runtime changes and measurement method](https://github.com/DAGroup-PKU/RBA-MAGI-2/tree/8745c3ca7bc9d9e8e7beca6e0e802b53a0c9f77e/docs/benchmarks/dual-5090d) and [per-rank timings (CSV)](https://github.com/DAGroup-PKU/RBA-MAGI-2/blob/8745c3ca7bc9d9e8e7beca6e0e802b53a0c9f77e/docs/benchmarks/dual-5090d/storage.csv).

### Long sequences and GPU memory

MAGI-2 Base uses four streams of width 6,144. At **87,382 packed positions per rank**, mHC output offsets exceed the signed 32-bit range. Include audio, text, references and padding when counting positions.

In a [separate check on the same GPUs](https://github.com/DAGroup-PKU/RBA-MAGI-2/pull/4), we applied the [64-bit index change from #1875](https://github.com/ModelTC/LightX2V/pull/1875) locally. A 10-second, two-image, 10-step replay matched the original audio and video latents exactly. Peak PyTorch allocations stayed at **24.76 GiB per GPU**. At 720p and 12.5 fps, 15 seconds with two images and 20 seconds with text alone each passed one denoising step. At 30 seconds with two images, the first MoE layer ran out of memory.

### Overlapping reads and reducing temporary allocations

We adapted the [RBA PRO 6000 implementation](https://github.com/DAGroup-PKU/RBA-MAGI-2/tree/8745c3ca7bc9d9e8e7beca6e0e802b53a0c9f77e/inference/backends/pro6000) in a local two-rank runtime. We kept both drives, four image references, seed 42 and 10 seconds at 12.5 fps fixed. Each pair covers the first four or five steps of a ten-step Euler schedule.

| Change | Comparison window | Result |
| --- | --- | --- |
| Read whole heads in layer order into six pinned slots per rank instead of reading rows after routing | 896×512, steps 3–4 | Mean step time fell from 50.45 to 40.93 s. Mean wait for weights per rank fell from 21.53 to 3.40 s. Pinned staging grew from 2.53 to 5.06 GiB across the two ranks. |
| Increase readers per drive from one to two with the same six slots | 896×512, steps 3–5 | Mean step time rose from 40.82 to 42.84 s with similar read volume. |
| Project 16,384 rows at a time and write Q/K after RoPE and V directly into the BF16 exchange buffer | 896×512, step 1 | Peak PyTorch allocation fell from 8.854 to 8.137 GiB per GPU. The two GPUs later retained 80 heads instead of 77. |
| Cache packed heads in host RAM, excluding GPU copies, and shrink the cache under pressure | 1280×720, steps 1–5 | The cache grew from 20 to 22 heads per rank with a limit of 28. System-wide NVMe reads fell from 1,140.30 to 1,071.27 GiB. Sampling took 299.59 s versus 298.67 s without the cache. |

[Step measurements](https://github.com/kuangrenaigc-stack/RBA-MAGI-2/blob/77ad99ecd2d7a06c8672f539f07dc882ec97bfd0/docs/benchmarks/dual-5090d/followup-steps.csv) and [method](https://github.com/DAGroup-PKU/RBA-MAGI-2/pull/4) cover a single run per variant. Both latent tensors and routing counts matched on each rank at every paired step. Compare within each pair only. The projection and host cache saved memory and reads respectively, with no clear step-time gain. These measurements exclude startup and codecs.
