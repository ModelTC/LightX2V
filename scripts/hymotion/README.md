# HY-Motion-1.0 text-to-motion

[English](README.md) | [简体中文](README_zh.md)

Generate human motion from a text prompt on one NVIDIA, Cambricon MLU, MetaX/Muxi or Ascend NPU device using BF16 inference. Run the commands below from the LightX2V repository root.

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

## Other accelerator platforms

Use the vendor's matching PyTorch/device-extension environment and the same
model dependencies as above (`transformers==4.53.3`). Install HY-Motion's extra
with `pip install --no-deps -e .` and `pip install transforms3d` after preparing
the LightX2V dependencies; retain the vendor's torch and torchvision packages.
Select a platform in the common entry, or use its convenience entry:

| Hardware | `PLATFORM` | Entry | Visible device variable |
| --- | --- | --- | --- |
| NVIDIA | `cuda` (default) | `scripts/hymotion/run_hymotion.sh` | `CUDA_VISIBLE_DEVICES` |
| Cambricon MLU590 | `cambricon_mlu` | `scripts/platforms/mlu/run_hymotion.sh` | `MLU_VISIBLE_DEVICES` |
| MetaX/Muxi C500 | `metax_cuda` | `scripts/platforms/metax/run_hymotion.sh` | `MACA_VISIBLE_DEVICES` / `CUDA_VISIBLE_DEVICES` |
| Ascend | `ascend_npu` | `scripts/platforms/ascend_npu/run_hymotion.sh` | `ASCEND_RT_VISIBLE_DEVICES` |

For example, add `PLATFORM=cambricon_mlu MLU_VISIBLE_DEVICES=0` to the inference
command above. All entries use the same runner, checkpoint and input/output
contracts, including batch inputs, explicit seed lists and optional FBX export.
Keep the checkpoint's `random_generator_on_gpu: false`: initial noise is drawn
on CPU with seed 42 before moving it to the selected device. Matrix/attention
work remains BF16, while normalization, flow integration, guidance and geometry
remain FP32. Ascend additionally disables HF32 for each model generation call
and restores the caller's settings on return or failure.

The optional local prompt rewriter uses upstream bitsandbytes 4-bit loading;
its backend support is separate from the motion model. On a vendor environment
without that support, use `HYMOTION_PROMPT_HOST` to call a compatible rewriter,
or pass `--disable_rewrite --disable_duration_est` for batch motion generation.
The single-prompt path disables rewriting and duration estimation by default.

## Output

The default output is `save_results/hymotion/result.npz`. It contains `poses` (F × 156 axis-angle values), `trans` (F × 3), `mocap_framerate`, `num_frames` and the native motion tensors.

For application integration, see the shared [Python API guide](../../docs/EN/source/getting_started/python_api.md).
Model project: [Tencent-Hunyuan/HY-Motion-1.0](https://github.com/Tencent-Hunyuan/HY-Motion-1.0). See the [model license](../../lightx2v/models/networks/hymotion/LICENSE.txt).
