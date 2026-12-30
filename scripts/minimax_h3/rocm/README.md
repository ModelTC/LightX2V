# MiniMax-H3 on Radeon 8060S (gfx1151)

[English](README.md) | [简体中文](README_zh.md)

This experimental preset targets eager inference on one gfx1151 device. It uses the original BF16 diffusion weights, a merged four-step adapter and the FP16 video VAE. **Both example JSON files enable approximate sparse attention.** The Ref2AV preset also reduces the motion guide resolution. Other H3 configs keep their existing behavior.

## Setup

The tested Linux system had 128 GB of unified memory, PyTorch 2.11.0 with ROCm 7.2.4, HIPRTC and Triton. Install LightX2V with the H3 dependencies in a matching ROCm environment. Use a checkout containing this change. The HIP kernels use the private `torch.cuda._compile_kernel` API. Other PyTorch builds may be incompatible.

1. Set `MODEL` to the Diffusers root from [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3). It should contain `text_encoder`, `processor`, `tokenizer`, `vae`, `audio_vae` and the transformer directory for your task.
2. Copy the [keyframe config](../../../configs/minimax_h3/rocm/minimax_h3_fl2av_gfx1151.json) or [reference config](../../../configs/minimax_h3/rocm/minimax_h3_ref2av_gfx1151.json) to a local file. Replace every `/path/to/` placeholder. Choose the matching 768p BF16 adapter from [MiniMax-H3 Turbo](https://huggingface.co/lightx2v/Minimax-h3-Turbo). Use separate AdaLN directories.
3. From the repository root, build the AdaLN tables once per variant using the same config, adapter and weight paths as inference. Only run the commands for the variant you need.

| Task | Variant and weights | Adapter | Alpha | Video shift |
| --- | --- | --- | ---: | ---: |
| Prompt and first frame, optional last frame | `fl2av`, `transformer` | `minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors` | 128 | 6 |
| Prompt with reference video and optional image | `ref2av`, `transformer_ref` | `minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors` | 8 | 12 |

```bash
RUN=scripts/minimax_h3/rocm/run_gfx1151.sh
MODEL=/path/to/MiniMax-H3/diffusers
BASE=/path/to/keyframes.json
REF=/path/to/references.json
bash "$RUN" "$MODEL" "$BASE" cache-fl2av
bash "$RUN" "$MODEL" "$REF" cache-ref2av
```

## Generate video

These examples use 243 frames at 24 fps (10.125 s), height 1344 and width 768. Frame counts are aligned to `17*n+5`. Use an existing output directory. The launcher selects the transformer variant and forwards standard inference flags.

```bash
# Prompt + first frame. Add --last_frame_path only for the second example.
bash "$RUN" "$MODEL" "$BASE" i2av --image_path first.png \
  --prompt "The paper lantern sways gently in a breeze." \
  --size 1344 768 --num_frames 243 --seed 42 --save_result_path first.mp4

bash "$RUN" "$MODEL" "$BASE" fl2av --image_path first.png --last_frame_path last.png \
  --prompt "The lantern rises slowly above the courtyard." \
  --size 1344 768 --num_frames 243 --seed 42 --save_result_path ends.mp4

# Keep either reference or both. Here the image identifies the subject.
bash "$RUN" "$MODEL" "$REF" ref2av --image_path subject.png --video_path motion.mp4 \
  --prompt "Use the lantern from the image and follow the camera motion in the video." \
  --size 1344 768 --num_frames 243 --seed 42 --save_result_path reference.mp4
```

## What the switches do

- `h3_rocm_wmma` stages the VAE encoder, Qwen3-VL, DiT and decoder in sequence and transfers native weights through two pinned buffers. The DiT writes adaptive RMSNorm activations directly to 128 × 16 panels. WMMA kernels implement Q/K/V, attention output, gated residuals and SwiGLU projections. Decoder QKV, output and FFN panels are temporary and used for 2,665-token tiles. Other decoder tiles use native projections.
- `h3_rocm_prefetch` overlaps checkpoint reads with conditioning. Disable it to reduce storage traffic. `vae_encoder_conv_mode: "rocm_wmma"` can also be used independently for video encoding.
- `h3_rocm_sparse` is a separate opt-in. Set it to `false` for full attention with the WMMA kernels. Layers 0–1 and 48–49 always run dense attention. In layers 2–47 each step budgets 34%, 18%, 14% and 11% of the 64-token blocks, with 32%, 22%, 20% and 18% of the budget sampled as a random tail. Prefix queries stay dense. Prefix keys and neighboring blocks are retained. The keyframe budget covers the whole sequence. Ref2AV adds the prefix to the generated-video budget. Realized retention therefore varies with input length. The tail uses a private seed derived from the step and layer.
- `h3_reference_video_long_edge: 384` caps the resampled guide, aligns both dimensions to 32 and repeats its last frame if the clip is up to three frames short. Output dimensions are unchanged. Remove this field for standard preprocessing. Both resizing and sparsity can change details, motion and audio.
- `h3_reference_cache_dir` enables reuse of image and silent-video latents and prompt embeddings. Use a private, trusted directory. These files contain derived input data. Remove the option to disable reuse. An audio-bearing reference bypasses the cache. Clear it after changing encoder code or preprocessing dependencies. The AdaLN cache is independent.

The full preset requires a single rank, BF16, eager execution, merged LoRA, no DiT CPU offload, no quantization, and 8,192–120,000 packed tokens. Use the standard H3 configs for other devices or workloads. Check the log for `gfx1151 WMMA`, token count, sparse status, cache hits and decoder dispatch. For timing, record request geometry and input duration, include process startup and output writing, and report empty and populated reference caches separately. Offline AdaLN preparation is a one-time setup cost.

## Operator checks

```bash
PLATFORM=amd_rocm python -m unittest -v lightx2v_platform.test.test_rocm_h3_conv3d \
  lightx2v_platform.test.test_rocm_h3_attention lightx2v_platform.test.test_rocm_h3_gemm \
  lightx2v_platform.test.test_rocm_h3_cache
```

These tests use synthetic inputs. GPU cases require gfx1151. To compare with full attention, keep the same weights, inputs, seed and frame count, then change only `h3_rocm_sparse`. Evaluate visual fidelity and audio separately from speed.
