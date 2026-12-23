# YingMusic-SVC end-to-end audio inference

[简体中文](README_zh.md)

## Apple Silicon (MPS)

From the repository root, activate an arm64 LightX2V environment with MPS-enabled PyTorch and the model dependencies. Prepare the weights as described below. Run sample 1 with the CLI, or start the HTTP service and submit the same sample with the client below.

```bash
export PLATFORM=mps
export MODEL_PATH="/path/to/models/YingMusic-SVC"
export DATA_DIR="/path/to/lightx2v_examples/a2a/yingmusic"
bash scripts/yingmusic/run_yingmusic.sh 1
bash scripts/yingmusic/server/start_server.sh
```

In another terminal with the same environment:

```bash
export DATA_DIR="/path/to/lightx2v_examples/a2a/yingmusic"
python scripts/yingmusic/server/post_a2a.py --data-dir "$DATA_DIR" --function-id 1 --output yingmusic.wav
```

The environment is assumed to be ready. Scripts use the active `python` / `torchrun`. The three examples share one data directory and one `run_yingmusic.sh`; select the example with the first argument.

Run the commands below from the LightX2V repository root. Before running, set `lightx2v_path` and `model_path` at the top of the launch script to your actual locations. Sample data defaults to `lightx2v_examples/a2a/yingmusic` beside the code repository.

The CLI, two-device and HTTP launch scripts set `DTYPE=FP16` and `SENSITIVE_LAYER_DTYPE=FP32` directly before loading `scripts/base/base.sh`. This matches the validated YingMusic mixed-precision settings; run the commands below directly in the active environment.

```text
bash scripts/yingmusic/run_yingmusic.sh [example number 1, 2 or 3]
```

- The example number defaults to 1; see the table below. Numbers select inputs in the example script; the backend always uses `yingmusic / a2a`.
- Output defaults to `save_results/yingmusic/function_<number>.wav`, with a parameter/timing record beside it. Edit `--save_result_path` in the script to choose another `.wav` or `.flac` path.
- Deployment configuration defaults to `configs/yingmusic/yingmusic.json`, shared by all three examples. Edit `--config_json` in the script to change it.
- Set `lightx2v_path` and `model_path` directly at the top of the script; `data_dir` is derived from the repository path by default. The single-device script defaults to GPU 0 and the two-device script to GPUs 0 and 1. Edit or externally set `CUDA_VISIBLE_DEVICES` to select other devices.

## Shared data

Place [lightx2v_examples](https://github.com/ModelTC/lightx2v_examples) beside the LightX2V checkout. The sample directory is `../lightx2v_examples/a2a/yingmusic`: the three examples below use two source leads and one reference recording. Both CLI and HTTP clients use this directory by default.

For custom samples, change `data_dir` at the top of the CLI script or pass `--data-dir` to the HTTP client.

```text
../lightx2v_examples/a2a/yingmusic/
├── presets.json
├── source/
│   ├── lvzhou_lead_short.wav
│   └── lvzhou_lead.wav
└── reference/
    └── sun_yanzi.wav
```

The shared directory contains audio and `presets.json`. The JSON file stores only sample IDs and source/reference audio paths, relative to the shared directory. CLI and HTTP clients use the same numbered inputs.

Each recording is stored once, without copying the reference for each example. Editing a shared file affects every example that references it; CLI and HTTP read the files at runtime. Generated results go to `save_results/yingmusic` in the code repository, keeping the shared directory for inputs.

## Example numbers and input differences

Every example outputs a 44.1 kHz mono lead vocal. All use the same 16-second `sun_yanzi.wav` timbre reference.

| Number | Example | Source lead | Reference | Semitone shift |
|---:|---|---|---|---:|
| 1 | Short excerpt: voice conversion | `lvzhou_lead_short.wav`, 36–68 s | `sun_yanzi.wav` | 0 |
| 2 | Full lead: voice conversion | `lvzhou_lead.wav` | `sun_yanzi.wav` | 0 |
| 3 | Short excerpt: transpose up two semitones | Same as example 1 | `sun_yanzi.wav` | +2 |

Inference defaults come from `request_defaults` in the selected deployment configuration under `configs/yingmusic`: `seed=2026`, `diffusion_steps=100`, `cfg_rate=0.7`, `length_adjust=1.0`, `semitone_shift=0` and `auto_f0_adjust=false`. The 100 steps match the official launch preset. For example 3, `server/sample_utils.py` explicitly sets `semitone_shift=2`; all other inference parameters use the deployment defaults.

References must be 1–25 seconds; select an excerpt first for longer recordings. To use the official automatic octave adjustment, set `auto_f0_adjust=true` and keep `semitone_shift=0`. Automatic adjustment and a nonzero manual shift are mutually exclusive.

This integration uses the YingMusic-SVC full checkpoint. The pipeline includes content and pitch extraction, reference timbre encoding, DiT voice conversion and BigVGAN decoding. Supply an already separated lead vocal; separation, backing-vocal preservation, accompaniment mixing and MP3 export remain in the application.

## Three independently runnable commands

After the environment setup above, each command can run independently. Inputs come from the shared directory above. Commands take only the example number; configuration and output paths are written directly in the script, without second/third positional overrides.

### 1. Short excerpt: voice conversion

```bash
bash scripts/yingmusic/run_yingmusic.sh 1
```

Output: `save_results/yingmusic/function_1.wav`

### 2. Full lead: voice conversion

```bash
bash scripts/yingmusic/run_yingmusic.sh 2
```

Output: `save_results/yingmusic/function_2.wav`

### 3. Short excerpt: transpose up two semitones

```bash
bash scripts/yingmusic/run_yingmusic.sh 3
```

Output: `save_results/yingmusic/function_3.wav`

## LightMusic LoRA on CUDA

Use the `adapter.pt` export from [LightMusic](https://github.com/ModelTC/LightMusic) with the exact `YingMusic-SVC-full.pt` used for training. Place the adapter in the model directory or edit `path` in [yingmusic_lora.json](../../configs/yingmusic/yingmusic_lora.json). Relative paths resolve against `--model_path`. Keep `lora_configs` at the top level of the deployment JSON.

```json
{
  "lora_configs": [{"path": "adapter.pt", "strength": 1.0}]
}
```

At startup, LightX2V checks the base checkpoint SHA-256 and merges one `yingmusic-lora-v1` adapter on CPU. The default `strength` of `1.0` applies the full update. Use `0.5` for half the update or `0.0` for the base weights. To run without an adapter file, use `yingmusic.json`.

Set the paths below and supply a separated lead and a 1–25 second reference from the target voice. The reference is still required with LoRA.

```bash
lightx2v_path=/path/to/LightX2V
model_path=/path/to/models/YingMusic-SVC
cd "$lightx2v_path"
export PLATFORM=cuda DTYPE=FP16 SENSITIVE_LAYER_DTYPE=FP32
python -m lightx2v.infer --model_cls yingmusic --task a2a \
  --model_path "$model_path" --config_json "$lightx2v_path/configs/yingmusic/yingmusic_lora.json" \
  --source_audio /path/to/lead.wav --reference_audio /path/to/reference.wav \
  --save_result_path save_results/yingmusic/lora.wav
```

The JSON file next to the output WAV records `lora.step`, `lora.rank`, `lora.alpha`, `lora.strength` and `lora.base_sha256`. The training step identifies the export. `diffusion_steps` controls the number of steps at inference.

To serve the same adapter, start the server in the same shell and use the [HTTP client](#http-server) from another terminal. Every request uses the configured adapter and strength. Restart the server to change either setting.

```bash
MODEL_PATH="$model_path" bash scripts/yingmusic/server/start_server.sh \
  "$lightx2v_path/configs/yingmusic/yingmusic_lora.json"
```

For TP2, CPU offload or compile with warmup, add the same `lora_configs` entry to the corresponding deployment JSON. On MPS, use the merged LightMusic `model.pt`. Set `dit_original_ckpt` to its path and omit `lora_configs`.

## Deployment is independent of example selection

Continue selecting the three examples above by their existing numbers. Normal inference uses `run_yingmusic.sh`; `run_yingmusic_tp2.sh` demonstrates two-device deployment.

| Configuration | Purpose |
|---|---|
| `yingmusic.json` | Single-device eager baseline, no warmup |
| `yingmusic_lora.json` | [One LightMusic adapter at startup](#lightmusic-lora-on-cuda) on CUDA |
| `yingmusic_offload.json` | DiT block weights on CPU, two reusable GPU buffers per block family; frontend, length regulator, projections and vocoder stay on GPU |
| `yingmusic_tp2.json` | Two-device DiT tensor parallelism with six attention heads per rank; rank 0 extracts audio conditions, broadcasts initial noise and decodes |
| `yingmusic_compile_warmup.json` | Compile DiT blocks and enable framework startup warmup |

Single-device inference uses `yingmusic.json` by default. To select CPU offload or compilation, edit `--config_json` inside `run_yingmusic.sh`:

```text
CPU offload: --config_json ${lightx2v_path}/configs/yingmusic/yingmusic_offload.json
Compile and warmup: --config_json ${lightx2v_path}/configs/yingmusic/yingmusic_compile_warmup.json
Restore default: --config_json ${lightx2v_path}/configs/yingmusic/yingmusic.json
```

Then run by example number as usual, for example:

```bash
bash scripts/yingmusic/run_yingmusic.sh 1
```

The two-device script directly selects `yingmusic_tp2.json` (GPUs 0 and 1 by default):

```bash
bash scripts/yingmusic/run_yingmusic_tp2.sh 1
```

Two-device output is `save_results/yingmusic/function_<number>_tp2.wav`. Edit `--save_result_path` in the corresponding script to keep results from other deployment modes separately.

`use_compile` and `warmup` are independent switches in deployment JSON and both default to false. Warmup requires representative inputs in `warmup_requests`; relative paths resolve against the configuration file's directory. The supplied configuration uses example 1's source and reference, covering CFG on/off and full/tail chunks. CLI and server use the same runner hook to warm up once, isolate RNG and clear request state. Other input lengths may still compile on first use.

Scripts share `scripts/base/base.sh` and inherit precision settings from the terminal; attention uses PyTorch SDPA. Compilation retains `emulate_precision_casts=true`. Two-device scripts use the active Python to invoke the torchrun module, `python -m torch.distributed.run`, without requiring a separate `torchrun` console entry point.

## HTTP server

Single-device startup (optional first argument: deployment config; second: port, default 8020):

```bash
bash scripts/yingmusic/server/start_server.sh
```

For two devices, use the following script with the same argument order: deployment config, then port:

```bash
bash scripts/yingmusic/server/start_server_tp2.sh
```

In another terminal, submit a numbered request and download the final audio. Change `--function-id` to select any of the three examples above:

```bash
python scripts/yingmusic/server/post_a2a.py \
  --function-id 1 \
  --url http://127.0.0.1:8020 \
  --output save_results/yingmusic/1_lvzhou_http.wav
```

The server uses `python -m lightx2v.server`, launched through the torchrun module for two devices. The metrics port defaults to the server port plus one. The client assembles requests from the same shared data and example number, posts to `/v1/tasks/`, polls and downloads the `audio` result. Audio paths must be readable on the server. A client timeout does not cancel the server task; use the printed task_id to check it.

## Model weights

Use the official [GiantAILab/YingMusic-SVC](https://huggingface.co/GiantAILab/YingMusic-SVC) `YingMusic-SVC-full.pt` checkpoint. Prepare the core weights and auxiliary models in this layout, or link existing local files:

```text
models/
└── YingMusic-SVC/
    ├── YingMusic-SVC-full.pt
    ├── YingMusic-SVC.yml
    ├── rmvpe.pt
    ├── campplus_cn_common.bin
    ├── whisper/
    │   ├── config.json
    │   ├── generation_config.json
    │   ├── model.safetensors
    │   ├── preprocessor_config.json
    │   ├── tokenizer.json
    │   ├── tokenizer_config.json
    │   ├── special_tokens_map.json
    │   ├── added_tokens.json
    │   ├── normalizer.json
    │   ├── merges.txt
    │   └── vocab.json
    └── vocoder/
        ├── config.json
        └── bigvgan_generator.pt
```

Copy `configs/yingmusic/YingMusic-SVC.yml` into the model directory. Auxiliary models are [Whisper-small](https://huggingface.co/openai/whisper-small), [RMVPE](https://huggingface.co/lj1995/VoiceConversionWebUI), [CAMPPlus](https://huggingface.co/funasr/campplus) and [44.1 kHz BigVGAN](https://huggingface.co/nvidia/bigvgan_v2_44khz_128band_512x). Keep the full model and feature-extractor configuration in `whisper/`. Inference reads local assets without downloading weights during requests.

Set `model_path` in the launch script to the absolute path of this directory.
