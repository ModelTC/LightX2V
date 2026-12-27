# MAGI-2 / MAGI-2 Preview

[English](README.md) | [简体中文](README_zh.md)

## MAGI-2

Follow the [installation guide](../../docs/EN/source/getting_started/quickstart.md). The examples target one host with eight 80 GB H100s, 2 TiB of RAM, PyTorch 2.11, FlashAttention 2 and `transformers==5.17.0`. Install the `flash-attn` build for your PyTorch and CUDA versions, plus `av` and `imageio-ffmpeg`. Both models use `--model_cls magi2`. The release config selects `model_variant=base`.

```bash
hf download sand-ai/MAGI-2 --local-dir /path/to/MAGI-2
hf download Qwen/Qwen3.5-27B --local-dir /path/to/MAGI-2/text_encoder
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir /path/to/MAGI-2/vae
hf download earlab/EAR_VAE pretrained_weight/ear_vae_44k.pyt --local-dir /path/to/MAGI-2/ear_vae
```

Point `lightx2v_path` at this checkout and `model_path` at the directory containing `base/`, `turbo_vae/`, `vae/`, `ear_vae/` and `text_encoder/`. Symlinks and individual checkpoint path overrides are supported.

The [eight-GPU config](../../configs/magi2/magi2_8gpu.json) uses the same group for Ulysses SP8 and expert head sharding (EP8). Each shard exceeds 80 GB. Keep `cpu_offload=true`, `offload_granularity=block` and `pin_cpu_memory=true` for double-buffered layer prefetch. The text encoder and VAEs offload separately. Disable `use_compile` and `warmup` independently, or set both to `false` for eager checks. The backbone uses BF16 with FP32 gating, routing, normalization and Euler updates.

```bash
bash scripts/magi2/run_magi2_t2av_8gpu.sh
bash scripts/magi2/run_magi2_i2av_8gpu.sh
```

The examples use 16 steps and save 720p clips under `save_results/`. The text example requests one second and the first-frame example requests two. Set `--seconds` and `--size HEIGHT WIDTH`. Valid shapes are 720×1280, 1280×720, 832×1120, 1120×832, 960×960 and 640×1472. The output rounds up to 4n−2 frames including a repeated last frame, at 25 fps with 44.1 kHz stereo audio. MP4 output uses H.264 at CRF 17 with the medium preset and no B-frames. The audio track keeps complete AAC packets within the video duration. Set `video_decoder=wan` to use the original Wan decoder.

### Server and references

```bash
bash scripts/magi2/server/start_server_8gpu.sh
```

Run the client from another shell. It prints the task ID. All media paths must be readable by the server. Use this loopback service with trusted clients only.

```bash
client=scripts/magi2/server/post_magi2.py
id=$(python "$client" --prompt "A dog running along a beach at sunset, with the sound of waves." --output dog.mp4)
curl "http://127.0.0.1:8000/v1/tasks/$id/status"
# After completion
curl -f "http://127.0.0.1:8000/v1/tasks/$id/result" -o dog.mp4

python "$client" --prompt "The scene comes to life, with gentle camera motion." --image "$PWD/assets/inputs/imgs/img_0.jpg" --output image.mp4
python "$client" --prompt "A close-up of ref_1." --reference-groups '[{"image_path":"/path/to/reference.jpg"}]' --output ref.mp4
```

`--image` fixes the first frame. Pass an ordered JSON array to `--reference-groups` (`--reference_groups` on the inference CLI). Address each group as `ref_1`, `ref_2`, etc. Use `image_path`, `audio_path` or `video_path` per entry. A video can also have an `audio_path`. Use the same path for both to include its own soundtrack.

### Optional prompt enhancement

Both launchers take the final prompt directly. For prompts without references, use the official MAGI-2 prompt templates with a separate OpenAI-compatible server. This vLLM example uses Qwen3.5-27B without a LoRA. Run the second snippet with the official repository's dependencies. For image conditioning, replace `None` with the first-frame path.

```bash
vllm serve Qwen/Qwen3.5-27B --port 8080 --api-key local --max-model-len 32768
```

```bash
export MAGI2_PE_API_KEY=local MAGI2_PE_BASE_URL=http://127.0.0.1:8080/v1 MAGI2_PE_MODEL=Qwen/Qwen3.5-27B
prompt=$(cd /path/to/MAGI-2-main && python -c 'from inference.prompt_enhancement.enhancer import enhance_prompt; print(enhance_prompt("A dog runs along the beach", None))')
python scripts/magi2/server/post_magi2.py --prompt "$prompt" --output enhanced.mp4
```

## MAGI-2 Preview

Set `lightx2v_path`, `model_path`, and `CUDA_VISIBLE_DEVICES` in the selected script. Commands below use repository-relative paths; absolute script paths also work.

### Environment and weights

Complete the [environment setup](../../docs/EN/source/getting_started/quickstart.md) and download the model weights:

```bash
hf download sand-ai/MAGI-2-preview --local-dir /path/to/MAGI-2-preview
```

Keep `model_path` pointed at the downloaded `MAGI-2-preview` directory.

### Basic tasks

| Task | Script | Config |
| --- | --- | --- |
| Text to audio-video (`t2av`) | [run_magi2_preview_t2av_8gpu.sh](run_magi2_preview_t2av_8gpu.sh) | [magi2_preview_8gpu_cfg2_sp4_ep4.json](../../configs/magi2/magi2_preview_8gpu_cfg2_sp4_ep4.json) |
| Image-text to audio-video (`i2av`) | [run_magi2_preview_i2av_8gpu.sh](run_magi2_preview_i2av_8gpu.sh) | [magi2_preview_8gpu_cfg2_sp4_ep4.json](../../configs/magi2/magi2_preview_8gpu_cfg2_sp4_ep4.json) |

```bash
bash scripts/magi2/run_magi2_preview_t2av_8gpu.sh
bash scripts/magi2/run_magi2_preview_i2av_8gpu.sh
```

Edit prompts, input image paths, seed, and output paths in the script; edit inference settings in the JSON selected by `--config_json`. Always keep `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (already set in `scripts/base/base.sh`) for 80 GB GPUs.

### Server and requests

Edit `lightx2v_path` and `model_path` in [start_server_preview_8gpu.sh](server/start_server_preview_8gpu.sh), then start the 8-GPU HTTP server:

```bash
bash scripts/magi2/server/start_server_preview_8gpu.sh
```

Submit `t2av` or `i2av` requests:

```bash
python scripts/magi2/server/post_t2av.py --output ./magi2_t2av.mp4
python scripts/magi2/server/post_i2av.py --image assets/inputs/imgs/img_0.jpg --output ./magi2_i2av.mp4
```
