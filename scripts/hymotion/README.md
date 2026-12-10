# HY-Motion-1.0 text-to-motion

[English](README.md) | [简体中文](README_zh.md)

Generate human motion from a text prompt on one NVIDIA A100 using BF16 inference. Run the commands below from the LightX2V repository root.

## Environment and weights

Complete the [LightX2V environment setup](../../docs/EN/source/getting_started/quickstart.md). The validated runtime uses PyTorch 2.6.0 / CUDA 12.4 and Transformers 4.53.3.
Prepare these local model directories; existing downloads can be reused:

| Weights | Local directory / required files |
| --- | --- |
| [HY-Motion-1.0](https://huggingface.co/tencent/HY-Motion-1.0) | `weights/hymotion/HY-Motion-1.0/{config.yml,latest.ckpt}` |
| [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | `weights/Qwen3-8B` |
| [CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14) | `weights/clip-vit-large-patch14` |

Download the five skeleton files from the [official assets](https://github.com/Tencent-Hunyuan/HY-Motion-1.0/tree/master/scripts/gradio/static/assets/dump_wooden). The commands use Git LFS binary downloads from a fixed revision:

```bash
asset_dir=weights/hymotion/assets/dump_wooden
source_url=https://media.githubusercontent.com/media/Tencent-Hunyuan/HY-Motion-1.0
source_rev=c71ea6c694d8f221c742ff435d9447fa88f91707
mkdir -p "$asset_dir"
for name in v_template.bin j_template.bin skinWeights.bin skinIndice.bin kintree.bin; do
  curl --fail --location "$source_url/$source_rev/scripts/gradio/static/assets/dump_wooden/$name" \
    --output "$asset_dir/$name"
done
```

For an existing skeleton directory, set `HYMOTION_ASSETS_PATH` to its parent directory containing `dump_wooden`. Normalization statistics are read from the checkpoint.

## Inference

```bash
MODEL_PATH=weights/hymotion \
QWEN_MODEL_PATH=weights/Qwen3-8B \
CLIP_MODEL_PATH=weights/clip-vit-large-patch14 \
PROMPT="A person walks forward and raises both arms." \
SEED=42 SAVE_RESULT_PATH=save_results/hymotion/result.npz \
bash scripts/hymotion/run_hymotion.sh --num_frames 120
```

`MODEL_PATH` may also point directly at the directory containing `config.yml` and `latest.ckpt`. Set `PYTHON_BIN` to select another interpreter.
The seed defaults to 42 and frame count to 120; native output length is clamped to 20–360 frames. Sampling steps, guidance and frame rate come from the model configuration. Use `CONFIG_JSON` to override fixed sampling settings.

## Output

The default output is `save_results/hymotion/result.npz`. It contains `poses` (F × 156 axis-angle values), `trans` (F × 3), `mocap_framerate`, `num_frames` and the native motion tensors.

For application integration, see the shared [Python API guide](../../docs/EN/source/getting_started/python_api.md).
Model project: [Tencent-Hunyuan/HY-Motion-1.0](https://github.com/Tencent-Hunyuan/HY-Motion-1.0). See the [model license](../../lightx2v/models/networks/hymotion/LICENSE.txt).
