# MOSS-Image

English | [简体中文](README_zh.md)

[MOSS-Image-Base](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base) and [MOSS-Image-SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) both use `--model_cls moss_image --task t2i`. Switch checkpoints by changing the model directory. Both generate a single image from natural language or a serialized Layout prompt.

## Weights

Install LightX2V and its device dependencies first. The tested environment used PyTorch 2.11, Transformers 5.12.1 (Qwen3.5) and Diffusers 0.38.0 (FLUX.2 VAE). Download the checkpoint you want. For Base, replace both occurrences of `SFT` with `Base`.

```bash
hf download OpenMOSS-Team/MOSS-Image-SFT --local-dir /path/to/MOSS-Image-SFT
```

Edit the paths and GPU IDs at the top of each CLI or server script you plan to use. Run the remaining commands from the repository root.

```bash
lightx2v_path=/path/to/LightX2V
model_path=/path/to/MOSS-Image-SFT
export CUDA_VISIBLE_DEVICES=0
```

The `model_path` directory must contain `transformer/`, `text_encoder/`, `tokenizer/`, `vae/` and `scheduler/`. The scripts follow the upstream precision settings. `DTYPE=BF16` controls the text encoder and DiT. `SENSITIVE_LAYER_DTYPE=FP32` controls VAE decoding. The code uses FP32 for initial noise, CFG combination and Euler updates.

## CLI

Choose a script for your task. Each script sources `scripts/base/base.sh`, uses seed 42 and saves a PNG in `save_results/`. Single-GPU scripts default to GPU 0. The two-GPU script defaults to GPUs 0 and 1. Set `CUDA_VISIBLE_DEVICES` to select other devices.

| Task | Script | Default width × height |
| --- | --- | --- |
| Text to image | [run_moss_image_t2i.sh](run_moss_image_t2i.sh) | 1024 × 1024 |
| Two-GPU sequence parallelism | [run_moss_image_t2i_sp2.sh](run_moss_image_t2i_sp2.sh) | 1024 × 1024 |
| Layout | [run_moss_image_t2i_layout.sh](run_moss_image_t2i_layout.sh) | 1536 × 864 |
| SFT + DMD2, [download the LoRA first](#diffsynth-dmd2-8-step-lora) | [run_moss_image_t2i_dmd2.sh](run_moss_image_t2i_dmd2.sh) | 2048 × 2048 |

```bash
bash scripts/moss_image/run_moss_image_t2i.sh
bash scripts/moss_image/run_moss_image_t2i_sp2.sh
bash scripts/moss_image/run_moss_image_t2i_layout.sh
```

Edit `prompt`, `--size`, `--seed` and `--save_result_path` in the script. For `--size`, specify height first, then width. Both must be positive multiples of 16. The default configuration uses 50 steps, CFG 3 and skips block 22 (zero-based) on the negative branch. Add `--negative_prompt` to the inference command for a negative prompt or set `"uncond_skip_layers": []` in the config to disable skipping.

To run the same layout with SP2 or DMD2, set `prompt=$(cat "$lightx2v_path/scripts/moss_image/layout.json")` and `--size 864 1536` in the corresponding script.

The [Layout example](layout.json) targets a 1536 × 864 canvas. The text encoder accepts the entire prompt as a string, up to 4096 tokens including the chat template. Describe the scene in `summary.caption` and edit text, illustrations and positions in `items`. The example uses `abs_centralized` and `yxyx`. Each box gives top, left, bottom and right in pixels relative to the canvas center, with positive offsets to the right and down. The generated image is a raster. Placement and lettering can vary.

## Server and POST clients

### Start the server

Choose one of the [single-GPU](server/start_server.sh), [two-GPU SP2](server/start_server_sp2.sh) or [SFT + DMD2](server/start_server_dmd2.sh) scripts. For DMD2, [download the LoRA](#diffsynth-dmd2-8-step-lora) first. Each server listens on `127.0.0.1:8000` and accepts both plain text and Layout prompts.

```bash
bash scripts/moss_image/server/start_server.sh
# or
bash scripts/moss_image/server/start_server_sp2.sh
# or
bash scripts/moss_image/server/start_server_dmd2.sh
```

### Submit a request

Once the server is ready, run the [plain text](server/post_t2i.py) or [Layout](server/post_t2i_layout.py) client in a second terminal.

```bash
python scripts/moss_image/server/post_t2i.py
python scripts/moss_image/server/post_t2i_layout.py
```

Both clients submit a request to `POST /v1/tasks/image/` and receive a `task_id`. The plain text client passes the string directly to `prompt`. The Layout client reads [layout.json](layout.json) and sets `prompt` to `json.dumps(layout, ensure_ascii=False, separators=(",", ":"))`. The server saves `moss_image_t2i.png` and `moss_image_t2i_layout.png` under `save_results/server_cache/outputs/`. Check progress with `GET /v1/tasks/{task_id}/status` and download the completed image with `GET /v1/tasks/{task_id}/result`.

To receive PNG bytes in the same request, use the shared [synchronous client](../server/post_sync_t2i_base64.py) with `POST /v1/tasks/sync`.

```bash
python scripts/server/post_sync_t2i_base64.py \
  --prompt "$(cat scripts/moss_image/layout.json)" --size 864 1536 --seed 42 \
  --output save_results/moss_image_server.png
```

## Inference settings

Compilation and startup warmup are enabled by default for plain text, Layout, two-GPU SP2, CPU offload and DMD2. For CPU offload, set `--config_json "$lightx2v_path/configs/moss_image/moss_image_offload.json"` in the single-GPU script.

- `cpu_offload` moves the text encoder, DiT and VAE onto the GPU one at a time and returns each to CPU after use. The largest component and its activations must fit on the GPU.
- The two-GPU script launches two processes with `torchrun`. They split the image and text tokens of one request and exchange attention heads using Ulysses. Each rank holds a copy of the weights.
- `use_compile` compiles DiT blocks with `torch.compile`. `warmup` runs text encoding, one denoising step and VAE decoding once at startup. Set either switch to `false` independently in the current configuration. Initial compilation adds to startup time. Set a representative `size` and `prompt` in `request_defaults`. Other sizes or prompt lengths may trigger additional compilation.

## DiffSynth DMD2 8-step LoRA

[DiffSynth-Studio trained the DMD2 adapter](https://modelscope.cn/models/DiffSynth-Studio/MOSS-Image-SFT-TurboLoRA) on **SFT**. Set `model_path` in the script to the MOSS-Image-SFT directory. Download the file with the `-dmd2` suffix from the repository root or point `lora_configs[0].path` in the [8-step config](../../configs/moss_image/moss_image_dmd2.json) to your local copy.

```bash
mkdir -p models/MOSS-Image-SFT-TurboLoRA
curl -fL https://modelscope.cn/models/DiffSynth-Studio/MOSS-Image-SFT-TurboLoRA/resolve/master/model-8steps-dmd2.safetensors \
  -o models/MOSS-Image-SFT-TurboLoRA/model-8steps-dmd2.safetensors

bash scripts/moss_image/run_moss_image_t2i_dmd2.sh
bash scripts/moss_image/server/start_server_dmd2.sh
```

Use the same HTTP client. This config merges the LoRA at startup with strength 1 and runs 8 steps at CFG 1, using one positive forward per step. Check the log for `Applied 252 LoRA weight adjustments out of 252 possible`. Requests without an explicit size default to 2048 × 2048. To match DiffSynth, `latent_dtype: bf16` rounds latents to BF16 at the start of each step. Euler updates still run in FP32. Restart with the standard config to return to 50 steps. The checkpoint files stay unchanged.
