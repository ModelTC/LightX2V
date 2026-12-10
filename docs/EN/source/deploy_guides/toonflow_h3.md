# From a Script to Dozens of Shots with Toonflow and Local LightX2V H3 Services

Toonflow is a video harness that brings together 3D blockout previsualization, an infinite canvas, and tools for generating short dramas. Our goal was to give the Toonflow Agent access to LightX2V for local inference. This guide shows how we used LightX2V’s local H3 services to take a script through storyboarding to the final cut. [Toonflow on GitHub](https://github.com/HBAI-Ltd/Toonflow-app)

## How Toonflow sends jobs to the GPU

The Toonflow Agent uses a large language model (LLM) to read the script, write shot descriptions, and call tools on the canvas. For image and video nodes, Toonflow’s backend adapter sends HTTP requests, and Toonflow saves the returned PNG or MP4 as a project asset. LightX2V serves H3 Image and H3 Video (Ref2AV in this guide) at separate HTTP addresses. Each service can run on one or more GPUs. The adapter needs only the two service addresses.

```text
Toonflow canvas / Agent
        │
        ▼
Toonflow backend · lightx2vHttpH3.ts
        ├── H3 Image HTTP  :18540  →  image service GPUs  →  character, set, and prop reference images
        └── H3 Ref2AV HTTP :18541  →  video service GPUs  →  shots with sound
```

To connect the services, import the provider file supplied by LightX2V, `lightx2vHttpH3.ts`. Configure the text model separately in Toonflow. [Download the provider file](../../../../scripts/server/toonflow/lightx2vHttpH3.ts)

## Deploy the two HTTP services on the GPU host

### Choose GPUs for image and video generation

The launch commands below use two H200 GPUs on one Linux host. H3 Image runs on GPU `0` and H3 Ref2AV runs on GPU `1`. If your idle GPUs have different IDs, adjust `CUDA_VISIBLE_DEVICES` in the two launch commands so each service has its own GPU.

### Prepare the environment, weights, and cache

Activate a CUDA-enabled LightX2V environment and install the required dependencies, or use the official LightX2V Docker image. The example configurations use SageAttention 2. The video configuration also uses `sgl-kernel`, and the Qwen3-VL encoder in H3 Image requires `transformers>=5.15.0`. The host needs enough system RAM for the weights that the chosen configuration offloads to the CPU. [LightX2V installation](../getting_started/quickstart.md)

Open two terminals on the GPU host. In each terminal, change to the root of the same LightX2V checkout, activate the same Python environment, and run the shared setup below. If you already have the weights, use your existing model directories. Both services use the single-GPU configurations supplied with the repository.

```bash
export H3_IMAGE_MODEL="$HOME/models/MiniMax-H3-Image"
export H3_VIDEO_MODEL="$HOME/models/MiniMax-H3"
export H3_IMAGE_CONFIG="$PWD/configs/minimax_h3_image/minimax_h3_image.json"
export H3_VIDEO_CONFIG="$PWD/configs/minimax_h3/minimax_h3.json"
```

For a first deployment, download the weights once per model with the Hugging Face CLI in either terminal. The image service needs the Qwen3-VL, VAE, and PDD files distributed with the model. The `ref2av` variant of the video model needs `transformer_ref/`.

```bash
hf download MiniMaxAI/MiniMax-H3-Image --local-dir "$H3_IMAGE_MODEL"
hf download MiniMaxAI/MiniMax-H3 --local-dir "$H3_VIDEO_MODEL"
```

**We recommend the 8-step Turbo Fusion LoRA for Ref2AV video generation.** Download `minimax_h3_ref2v_turbo_fusion_8step_v1.0.safetensors` in LightX2V format from the model repository. Copy the single-GPU video configuration above, set `infer_steps` to `8` and `scheduler_type` to `euler`, and add an entry to `lora_configs` with `path` set to the downloaded file’s local path. Point `H3_VIDEO_CONFIG` to this copy before exporting the video AdaLN cache and starting the service. [Download the MiniMax-H3 Turbo Fusion weights](https://huggingface.co/lightx2v/Minimax-H3-Turbo-Fusion/tree/main)

The example configurations enable the AdaLN cache by default. On the first deployment, generate each service’s cache with its selected model weights, variant, and JSON configuration. Run the two commands below in sequence on the same idle GPU to build separate caches for H3 Image and H3 Video (Ref2AV). If a model already has a matching cache, skip its command.

```bash
python tools/cache_minimax_h3_adaln/cache_minimax_h3_adaln.py \
  --model_cls minimax_h3_image --model_path "$H3_IMAGE_MODEL" \
  --config_json "$H3_IMAGE_CONFIG"

python tools/cache_minimax_h3_adaln/cache_minimax_h3_adaln.py \
  --model_cls minimax_h3 --model-variant ref2av --model_path "$H3_VIDEO_MODEL" \
  --config_json "$H3_VIDEO_CONFIG"
```

When H3 Video uses tensor parallelism (TP) or sequence parallelism (SP), each process loads the same video cache from `adaln_cache_dir`. You can reuse the cache when only the GPU count or TP/SP layout changes. If you change the base model, LoRA, or scheduler timesteps, use a cache that matches the new configuration.

### Start the image and video services

In **terminal 1 on the GPU host**, use `python` to start the single-GPU image service on GPU `0`. Omitting `--task` lets the same service accept both text-to-image generation (`t2i`) and reference image editing (`i2i`).

```bash
CUDA_VISIBLE_DEVICES="0" LIGHTX2V_CACHE_DIR="$PWD/save_results/toonflow/image" \
  python -m lightx2v.server \
    --model_cls minimax_h3_image --model_path "$H3_IMAGE_MODEL" \
    --config_json "$H3_IMAGE_CONFIG" \
    --host 127.0.0.1 --port 18540 --metric_port 18542
```

In **terminal 2 on the GPU host**, use `python` to start the single-GPU video service on GPU `1`. With `--model-variant ref2av`, it loads the reference-generation weights from `transformer_ref/`. Each video request selects `ref2av` in its `task` field. The image and video services each have their own API port, metrics port, and directory for task files.

```bash
CUDA_VISIBLE_DEVICES="1" LIGHTX2V_CACHE_DIR="$PWD/save_results/toonflow/video" \
  python -m lightx2v.server \
    --model_cls minimax_h3 --model-variant ref2av --model_path "$H3_VIDEO_MODEL" \
    --config_json "$H3_VIDEO_CONFIG" \
    --host 127.0.0.1 --port 18541 --metric_port 18543
```

For multi-GPU inference, the repository provides `torchrun` launch scripts for both models. Both scripts default to four GPUs with SP4. For video on two GPUs, use `minimax_h3_tp.json` with TP2. Set the repository path, model path, and GPU IDs in each script, and set `--nproc_per_node` to the number of GPUs assigned to that service. In the video launcher, use `--model-variant ref2av`. Keep the listening address, API port, and metrics port shown above for each service. [H3 Image multi-GPU launcher](../../../../scripts/minimax_h3_image/server/start_server_sp4.sh) · [H3 Video multi-GPU launcher](../../../../scripts/minimax_h3/server/start_server_parallel.sh)

### Forward the service ports (optional)

If the Toonflow backend and H3 both run directly on the same host, the backend can connect to H3 at `localhost`. In this example, H3 binds to `localhost` on the remote GPU host. Set up SSH forwarding on the machine running the Toonflow backend. Replace `gpu-user@gpu-host` with your SSH login and leave the terminal open.

```bash
ssh -NT -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
  -L 127.0.0.1:18540:127.0.0.1:18540 \
  -L 127.0.0.1:18541:127.0.0.1:18541 \
  gpu-user@gpu-host
```

The `127.0.0.1` on the right of each forwarding rule is the loopback address as seen by the SSH server.

## Import the adapter into Toonflow and generate the first shot

1. If you haven’t installed Toonflow yet, follow its installation guide to start the desktop or web version on Windows, macOS, or Linux. [Toonflow installation guide](https://github.com/HBAI-Ltd/Toonflow-app/blob/master/docs/readme/readmeEn.md#4--download-and-install)
2. In Toonflow, go to **Settings → Media models → Add provider → Custom provider → File import**. Select `scripts/server/toonflow/lightx2vHttpH3.ts` from the LightX2V repository and click **Add provider**.
3. Click **Edit model** on the **LightX2V H3 · Native HTTP** card. Enter the **service base URLs** from the table below and save. These two fields correspond to the adapter’s `rules`. Update them here if the host or ports change.
4. To use the Agent, configure a **language model** that supports tool calling under **Settings → Text models**. Specify the two **local H3 media models** in the project chat. To try the image-to-video workflow, ask the Agent, “Use H3 Image to generate a character reference image. Then use it with H3 Ref2AV to generate an eight-second vertical shot and put the shot on the canvas.”

| Field in the provider settings | URL as seen by the Toonflow backend in this example | Canvas model ID |
| --- | --- | --- |
| H3 Image HTTP base URL | `http://127.0.0.1:18540` | `h3HttpImage` |
| H3 Ref2AV HTTP base URL | `http://127.0.0.1:18541` | `h3HttpRef2av` |

## What goes into a generation request?

This example shows the fields in a typical video request. The reference image bytes are omitted and the prompt is shortened. The `size` array lists **height, then width**.

```json
{
  "task": "ref2av",
  "prompt": "Match the character to <Picture 1>, the wardrobe to <Picture 2>, and the interior to <Picture 3>. The character turns toward the camera as it slowly moves in from a medium shot to a close-up.",
  "image_path": ["Base64 data for image 1", "Base64 data for image 2", "Base64 data for image 3"],
  "size": [1024, 576],
  "num_frames": 192,
  "save_result_path": "shot-01.mp4"
}
```

| Stage | LightX2V native HTTP protocol |
| --- | --- |
| Submit the task | `POST /v1/tasks/image/` or `POST /v1/tasks/video/` returns a `task_id`. The adapter reads the image service’s `/openapi.json` to detect single-task or multi-task mode. In multi-task mode, it includes `t2i` or `i2i` in the request. |
| Wait for inference | Poll `GET /v1/tasks/{task_id}/status` as the task moves from `pending` to `processing` and then `completed`. The adapter also reports `failed` and `cancelled` to Toonflow. |
| Retrieve the result | `GET /v1/tasks/{task_id}/result` returns the PNG or MP4 file contents. The adapter hands the binary asset back to Toonflow, which saves it to the workspace for preview on the canvas. |

For the full API, see the [LightX2V service guide](deploy_service.md).

## From script to final cut in a few rounds of conversation

Paste the script into a Toonflow project chat. Keep using that chat to give the Agent feedback as you watch each version on the canvas. H3 Image and H3 Ref2AV generate the source material. For editing, the Agent can use Toonflow’s configured FFmpeg tool to trim and join clips and export an MP4. Here are four prompts you can adapt.

1. **Review the shot list.** “Break the script below into shots for a vertical short drama of about a minute. Number the shots in order, list the action, dialogue, and estimated duration for each, and put the shot list on the canvas.” Paste the script after this request.
2. **Generate the footage and watch a rough cut.** “Use the approved shot list. Generate character and location references with H3 Image, then use H3 Ref2AV to generate each shot with its own sound. Assemble a rough cut in script order and put it on the canvas so I can watch it from start to finish.”
3. **Add background music to the rough cut.** Put your chosen track on the canvas, then tell the Agent, “Use this track as background music for the rough cut. Keep the original dialogue and ambient sound, and lower the music whenever someone speaks. Put the version with music on the canvas as a new video node so I can listen to both versions.”
4. **Approve and export.** “Export the approved cut as one MP4. Put it on the canvas in a separate video node named ‘Final cut.’ Keep the source shots and the rough cut so I can revisit them.”
