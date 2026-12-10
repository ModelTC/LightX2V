# Wan 2.1 Shared CPU Block Offload Guide

English | [简体中文](README_CN.md)

Launcher: `run_wan_block_shared_offload.sh`.
Configuration: `configs/offload/block/wan_block_shared.json`.
Defaults: **I2V, NUMA sharing, 8 GPUs, Ulysses SP8**.

Edit paths, GPU selection, and inference arguments directly in the script; edit sharing scope and parallel settings in the JSON file. The script sets its arguments explicitly, does not infer the GPU count, and does not forward arguments appended to `bash script.sh`. Environment variables such as `TASK`, `CONFIG_JSON`, `SHARED_CPU_WEIGHT_SCOPE`, and `WAN_*` do not override this script. To change command-line options without editing the script, run the full `python -m torch.distributed.run ... -m lightx2v.infer ...` command directly.

## Setup and launch

For restarts of **all** inference workers, use the independent CPU store rather than the in-job FP8 sharing configuration.

### Across restarts: Wan2.1 T2V

Activate the LightX2V environment in the repository root. In terminal A, run [preload_wan21_t2v.sh](../../preload_wan21_t2v.sh). It defaults to checkpoints under `/data/phd/hf_models` and the matching config from the repository.

```bash
bash scripts/wan/preload_wan21_t2v.sh
```

For a custom deployment, edit `model_path` and `config_json` at the top of the script. The store name comes from `cpu_weight_store` in the inference config.

Leave terminal A running. Inference can start in terminal B before preload starts or finishes. Use the same model and store name. The worker retries the connection every second for up to 20 minutes, then raises a timeout error if the store is still unavailable. Repeat to restart the worker. Press Ctrl-C in terminal A when finished.

```bash
MODEL=/data/phd/hf_models/Wan2.1-T2V-1.3B
DTYPE=BF16 SENSITIVE_LAYER_DTYPE=None python -m lightx2v.infer \
  --model_cls wan2.1 --task t2v --model_path "$MODEL" \
  --config_json configs/offload/block/wan_t2v_1_3b_store.json \
  --prompt "A cat walking in a garden" --seed 42 --save_result_path /tmp/wan21.mp4
```

- The default preset runs two steps and five frames on one GPU. To run a single eight-GPU Wan job with SP4 and CFG2, use the same store config for preload and inference, set `parallel` to `{"seq_p_size": 4, "seq_p_attn_type": "ulysses", "cfg_p_size": 2}`, enable `enable_cfg`, and choose a guidance scale above 1. Launch the inference command above with `torchrun --standalone --nproc_per_node=8 -m lightx2v.infer`. Each rank attaches to the store on its host. Leave `cpu_offload_block_contiguous` disabled for multi-rank inference.
- The store holds one SysV segment per checkpoint in host memory (about 13.46 GiB for this model, plus transient source tensors during preload). Each worker binds DiT, T5 and VAE parameters directly to shared CPU tensors. The offload path restores the same CPU views after GPU execution. Set `USE_CHANNELS_LAST_3D` identically for preload and inference to select the VAE weight layout. Tokenizer/config reads, file identity checks and normal H2D transfers still happen.
- Run trusted workers under the same UID, IPC and network namespaces. The socket carries only descriptors. Keep immutable checkpoint paths available for `stat`: mismatched file identities or dtype fail instead of falling back to disk. Restart the store to publish a new version. Use the underlying `python -m lightx2v.common.offload.cpu_weight_store` command with `--numa-node N` for explicit CPU page placement.
- Check for new worker PIDs but identical `shmid` values in the `Attached` logs. Trace the worker with `strace -f -e trace=open,openat,openat2` to verify that it never opens the weight files. Stopping the store prevents new attachments; the kernel reclaims the segments after the last process detaches.

**Measure startup** from the repository root in the LightX2V inference environment. Each command creates a new Python process:

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=4 DTYPE=BF16 SENSITIVE_LAYER_DTYPE=None
SCRIPT=scripts/wan/inference/shared_offload/wan_t2v_restart.py
python "$SCRIPT" baseline --model-path "$MODEL"
bash scripts/wan/preload_wan21_t2v.sh   # Separate terminal, wait for ready; skip if already running.
python "$SCRIPT" infer --model-path "$MODEL"     # Another terminal with the same variables.
python "$SCRIPT" infer --model-path "$MODEL"
```

Compare the final JSON: `start_to_ready_s` includes PyTorch imports and CUDA-synchronized pipeline initialization; `start_to_first_video_s` includes the first decoded video but not encoding or saving. Compare `video_sha256` for the fixed input. Zero checkpoint opens does **not** mean zero time to ready. Count the store's one-time `preload` duration for the first deployment; measure latency separately from syscall tracing.

Reference run (RTX 4090, PyTorch 2.8.0+cu128, BF16 preset above, OS page cache not flushed): ordinary process start to ready 82.99 s; two new store-backed processes 9.98 / 10.03 s. All three decoded tensor hashes matched. A separate syscall trace counted four opens across the three checkpoints for the baseline and none after killing and restarting the worker with the same shmids.

**The 14B restart check** uses 17 frames at 480×832, four steps, CFG scale 6 and four GPU-resident blocks, with CPU offload for T5 and VAE and tiled VAE decoding. The six DiT shards, T5 and VAE of the original 14B checkpoint total 64.28 GiB. The eight BF16 segments occupy 37.43 GiB of host memory. Define this function in two terminals at the repository root and set the checkpoint path for your machine.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=4 DTYPE=BF16 SENSITIVE_LAYER_DTYPE=None
wan14b() {
  python scripts/wan/inference/shared_offload/wan_t2v_restart.py "$1" \
    --model-path /data/phd/hf_models/Wan2.1-T2V-14B \
    --config "${2:-configs/offload/block/wan_t2v_14b_store.json}"
}
```

First set `model_path` to `/data/phd/hf_models/Wan2.1-T2V-14B` and point `config_json` at `configs/offload/block/wan_t2v_14b_store.json` in the Wan2.1 preload script. Run `wan14b baseline` in terminal A to collect the reference, then run `bash scripts/wan/preload_wan21_t2v.sh` there and leave it running. Once the store reports eight files ready, run `wan14b infer` twice in terminal B. All workers use the same seed and prompt. The last JSON line includes the video shape, dtype and SHA-256. Press Ctrl-C in terminal A to release the resident weights when finished.

To reproduce an abrupt exit, wait for the first worker to log `step_index: 2 / 4` and run `kill -KILL <PID>` from another terminal using the worker PID in its `Attached` log. Then run `wan14b infer` again. To reuse the same store for a longer video, copy the 14B JSON and set `request_defaults.num_frames` to 81, `infer_steps` to 6, `sample_guide_scale` to 5 and `offload_resident_blocks` to 8. Run `wan14b infer /path/to/81f.json`, stop the store and run `wan14b baseline /path/to/81f.json` to compare the outputs for this configuration.

On an RTX 4090 with PyTorch 2.8.0+cu128, each disk-backed run produced 14 open events across all eight weight files. After the forced exit, both the 17-frame and 81-frame workers attached the same shared segments and produced zero checkpoint open events. Each decoded tensor matched the SHA-256 of its corresponding disk-backed run.

### Reusing Wan2.2-I2V-A14B across restarts

Preload both noise experts, T5 and the VAE. Input frame encoding and video decoding use the same VAE instance.

```bash
bash scripts/wan22/preload_wan22_i2v.sh
```

Run inference in another terminal. If preload is still running, the worker waits for the store to become ready. Keep the store alive and repeat the command for a fresh worker.

```bash
MODEL=/data/phd/hf_models/Wan2.2-I2V-A14B
DTYPE=BF16 SENSITIVE_LAYER_DTYPE=None python -m lightx2v.infer \
  --model_cls wan2.2_moe --task i2v --model_path "$MODEL" \
  --config_json configs/offload/block/wan22_i2v_a14b_store.json \
  --image_path "$MODEL/examples/i2v_input.JPG" --prompt "A gentle breeze moves through the scene." \
  --seed 42 --save_result_path /tmp/wan22-i2v.mp4
```

### Within a job: Wan2.1 I2V FP8

1. Activate a Python environment with the project dependencies installed.
2. Set `lightx2v_path` and `model_path` at the top of the script to your project and checkpoint directories.
3. Set `dit_quantized_ckpt`, `t5_quantized_ckpt`, `clip_quantized_ckpt`, and `vae_path` in the JSON to the actual checkpoint locations. Changing only `model_path` in the script does not update these paths.
4. Run from the project root:

```bash
cd /path/to/LightX2V
bash scripts/wan/inference/shared_offload/run_wan_block_shared_offload.sh
```

The default configuration requires model configuration files, FP8-vLLM DiT `block_*.safetensors`, FP8 T5/CLIP weights, and `Wan2.1_VAE.pth`. It defaults to BF16 inference through `scripts/base/base.sh` and uses FlashAttention 3. Relative checkpoint paths in the JSON are resolved from the working directory, so launch from the project root as shown above, or use absolute paths.

## Change the GPU count

Update `CUDA_VISIBLE_DEVICES` and `--nproc_per_node` in the script, and `parallel.seq_p_size` in the JSON. All three must specify the same GPU count:

| GPUs | `CUDA_VISIBLE_DEVICES` | `--nproc_per_node` | `parallel.seq_p_size` | Example `parallel.vae_parallel` |
| --- | --- | --- | --- | --- |
| 8 (default) | `0,1,2,3,4,5,6,7` | `8` | `8` | `true` |
| 4 | `0,1,2,3` | `4` | `4` | `false` |
| 2 | `2,5` | `2` | `2` | `false` |
| 1 | `0` | `1` | `1` | `false` |

For example, to use GPUs 2 and 5, set `export CUDA_VISIBLE_DEVICES=2,5` and `--nproc_per_node=2` in the script, and replace the JSON `parallel` object with:

```json
{
  "seq_p_size": 2,
  "seq_p_attn_type": "ulysses",
  "cfg_p_size": 1,
  "vae_parallel": false
}
```

Keep the other configuration fields. Launch with the same `bash` command afterward. Edit the GPU list inside the script; setting it in the environment before calling the script will not override it.

The default 14B model has 40 attention heads. Ulysses SP must divide 40, giving GPU counts of **1, 2, 4, 5, 8, 10, 20, or 40**. These are head-divisibility constraints, not a claim that every layout has been validated. This launcher runs on a single node and requires enough visible GPUs, host memory, and GPU memory. This configuration does not use TP or CFG parallelism; CFG guidance remains enabled.

The non-8-GPU examples set `parallel.vae_parallel=false` to start with serial VAE execution. This is an example setting, not an 8-GPU restriction on the VAE. Enabling VAE parallelism also depends on the spatial partitioning of the image and latent dimensions.

## Choose host or NUMA sharing

The JSON configuration defaults to `"shared_cpu_weight_scope": "numa"`. To use host sharing, change this field in the same JSON file:

```json
{
  "shared_cpu_weight_scope": "host"
}
```

Keep the other JSON fields unchanged and run the same launcher. Sharing scope is a startup configuration setting, not a command-line or per-request option.

Host scope shares one copy of compatible DiT block CPU weights within the same host and IPC namespace. NUMA scope creates copies for the NUMA domains of the participating GPUs.

## Change the task and inputs

The default task is `--task i2v`, with the reference image specified by `--image_path`. Edit `--prompt`, `--negative_prompt`, and `--save_result_path` to change the prompts and output location.

To use T2V:

1. Change `--task i2v` to `--task t2v` and remove the `--image_path` line.
2. Set `model_path` to the corresponding T2V model directory.
3. Prepare a matching T2V shared offload JSON and update `--config_json`. You can copy the default JSON, replace the DiT, T5, and VAE paths, and remove the I2V-specific CLIP settings.
4. Update the prompts and output filename.

The shared adapter requires FP8-vLLM block weights. Changing only the task name while keeping the I2V checkpoint is insufficient. The GPU-count list above applies to the 14B model; full T2V generation must be checked with the actual T2V weights.

## Other options

| Where to edit | Option | Default / purpose |
| --- | --- | --- |
| Shell script | `lightx2v_path`, `model_path` | Project and model directories |
| Inference command | `--image_path`, `--prompt`, `--negative_prompt` | First frame and prompts |
| Inference command | `--save_result_path`, `--seed` | Output file and random seed (default 42) |
| JSON | `shared_cpu_weight_scope` | `numa` (default) or `host` |
| Inference command | `--config_json` | Configuration file path |
| JSON | `infer_steps`, `request_defaults.num_frames`, `request_defaults.size` | 40 steps, 81 frames, `[480, 832]` in height/width order |

Sharing requires Linux SysV shared memory and CUDA pinned memory. Strict NUMA binding failures raise an error. The current shared path does not support TP, LoRA, or lazy loading. CPU weight sharing is not enabled for T5, CLIP, or the VAE. GPU activations and work buffers remain private to each process.
