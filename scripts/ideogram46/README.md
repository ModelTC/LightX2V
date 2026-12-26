# Ideogram 4.6 dev

[中文说明](README_zh.md)

`Ideogram-4.6-dev` uses the same weights for text-to-image generation (`t2i`), single-image editing and editing with multiple reference images (`i2i`). The native LightX2V DiT defaults to 12 Euler steps with one prediction per step.

## Environment and weights

Use a LightX2V CUDA environment with PyTorch, Transformers (Qwen3-VL), Diffusers (AutoencoderKLFlux2), OpenCV, Pillow and pillow-heif. We tested this setup with PyTorch 2.11.0+cu130, Transformers 5.12.1 and Diffusers 0.38.0.

Review the [weight license and access conditions](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev). For Hugging Face, use an account with access to the model. The same BF16 files are also available on [ModelScope](https://modelscope.cn/models/ideogram-ai/Ideogram-4.6-dev).

```bash
hf auth login
hf download ideogram-ai/Ideogram-4.6-dev --local-dir /path/to/Ideogram-4.6-dev
```

This downloads the full model repository, including the `magic_prompt_lora/` directory used by the optional vLLM service below. In each launcher, set `model_path` to the download directory, `lightx2v_path` to the LightX2V repository root and `CUDA_VISIBLE_DEVICES` to the IDs of available GPUs. Run the commands below from the LightX2V repository root.

LightX2V encodes `prompt` directly. It accepts plain text or a JSON caption string without loading the Magic Prompt LoRA or calling a service. The CLI and HTTP examples share precomputed captions for [editing](prompts/i2i.json) and [text-to-image](prompts/t2i.json). Each launcher includes the original prompt in a comment.

## CLI

```bash
bash scripts/ideogram46/run_ideogram46_dev_i2i.sh
bash scripts/ideogram46/run_ideogram46_dev_t2i.sh
bash scripts/ideogram46/run_ideogram46_dev_i2i_offload.sh
bash scripts/ideogram46/run_ideogram46_dev_i2i_sp2.sh
```

Each script writes a PNG under `save_results/` using the script name without `run_`. The editing example adds a red bucket hat to [the cat wearing sunglasses](../../assets/inputs/imgs/img_0.jpg). The T2I example generates a 1024 × 1024 image.

- Pass a nonempty prompt with `--prompt`. Use `--seed` to set the random seed. For T2I, specify `--size HEIGHT WIDTH` or set a default in `request_defaults.size`.
- For I2I, pass reference images in the order they appear in the prompt with `--image_path first.jpg second.jpg`. LightX2V scales down each image as needed, rounds its dimensions down to multiples of 32 and encodes it separately. All reference images together can use up to 20,480 tokens. If you omit the output size, LightX2V generates at the first image's aligned dimensions and resizes the result back to its original dimensions.
- Use `--size HEIGHT WIDTH` to set the generation size. Each side must be a multiple of 16 between 256 and 8192, the area at most 4096² pixels, and the aspect ratio at most 6:1.
- For matching output and first-reference dimensions, Snapback restores unchanged regions by default. Use `--no-snapback` or HTTP `"snapback": false` to inspect the raw edit. Use a saved result as the next reference for another edit.

## Execution options

| [Configuration](../../configs/ideogram46) | GPUs | Weight placement and computation |
| --- | --- | --- |
| `ideogram46_dev.json` | 1 | All components on the GPU |
| `ideogram46_dev_offload.json` | 1 | DiT blocks in pinned CPU memory, two GPU buffers reused after their CUDA events. Input and output projections, Qwen3-VL and VAE stay on the GPU. |
| `ideogram46_dev_sp2.json` | 2 | Ulysses sequence parallelism across two ranks. Each rank holds the weights and processes half the padded sequence, then nine of the 18 attention heads. |

All three configurations support both tasks.

## HTTP

Set the paths in [start_server.sh](server/start_server.sh) and start the server. By default, it listens on port 8000 on localhost.

```bash
bash scripts/ideogram46/server/start_server.sh
```

Once warmup finishes, send requests from another terminal.

```bash
python scripts/ideogram46/server/post_i2i.py
python scripts/ideogram46/server/post_t2i.py
```

The clients POST to `/v1/tasks/sync` and write the returned PNG bytes to `save_results/ideogram46_dev_server_i2i.png` and `save_results/ideogram46_dev_server_t2i.png`. The I2I client sends a list of Base64-encoded images. For asynchronous jobs, POST the same body to `/v1/tasks/`, poll `GET /v1/tasks/{task_id}/status` and download the completed image from `GET /v1/tasks/{task_id}/result`.

## Optional external prompt enhancement (PE)

For prompt enhancement, follow [Ideogram’s deployment guide](https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/prompting.md#faster-magic-prompt-on-a-separate-server) to serve Qwen3-VL-8B-Instruct with the official [Magic Prompt LoRA](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev/tree/main/magic_prompt_lora) in a separate environment using vLLM or a compatible server. This example uses local port 8100. The `--enable-tower-connector-lora` flag applies the adapter to the vision encoder so it can process reference images for edits.

```bash
vllm serve Qwen/Qwen3-VL-8B-Instruct \
  --host 127.0.0.1 --port 8100 --dtype bfloat16 --max-model-len 16384 \
  --enable-lora --max-lora-rank 128 --enable-tower-connector-lora \
  --lora-modules magic-prompt-llm=/path/to/Ideogram-4.6-dev/magic_prompt_lora \
  --limit-mm-per-prompt '{"image":8,"video":0}'
```

Install the [official Ideogram Python package](https://github.com/ideogram-oss/ideogram4.6) in the client environment. Its client reads the system prompts and sampling settings from the LoRA directory and calls the PE service.

```python
from PIL import Image
from ideogram4 import Qwen3VlLoraServerMagicPrompt

pe = Qwen3VlLoraServerMagicPrompt("http://127.0.0.1:8100/v1", "/path/to/Ideogram-4.6-dev/magic_prompt_lora", seed=42)
with Image.open("assets/inputs/imgs/img_0.jpg") as image:
    prompt = pe.expand("Add a red bucket hat between the cat's ears.", reference_images=[image])
```

Pass the returned string to LightX2V via `--prompt` or the HTTP `prompt` field.
