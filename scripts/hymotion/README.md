# HY-Motion-1.0 text to motion

[English](README.md) | [简体中文](README_zh.md)

Generate human motion at 30 FPS from an English description. Inference uses one device by default and supports batch input and FBX export. Run all commands from the LightX2V root.

## Setup and weights

Follow the [quickstart](../../docs/EN/source/getting_started/quickstart.md). On A100, use PyTorch 2.6.0, CUDA 12.4 and Transformers 4.53.3. Place the weights as shown below.

| Weights | Local path |
| --- | --- |
| [HY-Motion-1.0](https://huggingface.co/tencent/HY-Motion-1.0) | `weights/hymotion/HY-Motion-1.0/{config.yml,latest.ckpt}` |
| [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | `weights/hymotion/Qwen3-8B` |
| [CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14) | `weights/hymotion/clip-vit-large-patch14` |

To reuse existing weights, set `MODEL_PATH`, `QWEN_MODEL_PATH` and `CLIP_MODEL_PATH` respectively. `MODEL_PATH` defaults to `weights/hymotion`.

Download the upstream rotation module and skeleton files once. To reuse an existing skeleton, set `HYMOTION_ASSETS_PATH` to the parent of `dump_wooden`.

```bash
src="$HOME/.local/share/lightx2v/hymotion-4e426f5a"
assets="${MODEL_PATH:-weights/hymotion}/assets/dump_wooden"
mkdir -p "$src/hymotion/utils" "$assets"
repo=Tencent-Hunyuan/HY-Motion-1.0
curl -fL -H 'Accept: application/vnd.github.raw+json' \
  "https://api.github.com/repos/$repo/contents/hymotion/utils/geometry.py?ref=4e426f5a1021cbcf7f375458c37b840ee7225229" \
  -o "$src/hymotion/utils/geometry.py"
rev=c71ea6c694d8f221c742ff435d9447fa88f91707
for name in v_template.bin j_template.bin skinWeights.bin skinIndice.bin kintree.bin; do
  curl -fL "https://media.githubusercontent.com/media/$repo/$rev/scripts/gradio/static/assets/dump_wooden/$name" \
    -o "$assets/$name"
done
```

## Generate one motion

Set `PYTHONPATH` in each new inference shell. This example saves motion data and metadata without the FBX SDK.

```bash
export PYTHONPATH="$HOME/.local/share/lightx2v/hymotion-4e426f5a${PYTHONPATH:+:$PYTHONPATH}"
PROMPT="A person walks forward and raises both arms." \
SEED=42 SAVE_RESULT_PATH=save_results/hymotion/walk.npz \
bash scripts/hymotion/run_hymotion.sh --num_frames 120 --output_format dict
```

Find `walk_000.npz` and `walk_meta.json` in `save_results/hymotion/`. The NPZ contains `gender`, `Rh`, `trans`, `poses` and `betas`. The default is 120 frames, with output limited to 20–360 frames. `--duration` in seconds overrides `--num_frames`.

### Export FBX

Install the Autodesk FBX Python SDK and `transforms3d`. Place the [upstream template and textures](https://github.com/Tencent-Hunyuan/HY-Motion-1.0/tree/master/assets/wooden_models) in `weights/hymotion/assets/wooden_models/`. To use another template path, set `HYMOTION_FBX_TEMPLATE_PATH`.

```bash
PROMPT="A person turns around." SAVE_RESULT_PATH=save_results/hymotion/turn.fbx \
bash scripts/hymotion/run_hymotion.sh --output_format fbx
```

The default `fbx` format also writes `turn_000.fbx` and `turn_000.txt`. If the `fbx` import fails or the template `boy_Rigging_smplx_tex.fbx` is missing, the runner still saves the NPZ and metadata.

## Batch generation

Use one `prompt#frames#numeric_id` per TXT line. You can also pass a JSON file or a directory. JSON groups entries by name, for example `{"demo": ["A person jumps.#90#1"]}`. IDs must be unique within each group in a file.

```bash
mkdir -p save_results/hymotion
printf '%s\n' 'A person walks forward.#120#1' 'A person jumps.#90#2' > save_results/hymotion/prompts.txt
INPUT_TEXT_DIR=save_results/hymotion/prompts.txt OUTPUT_DIR=save_results/hymotion/batch \
bash scripts/hymotion/run_hymotion.sh --seeds 42 43 --disable_rewrite --disable_duration_est --output_format dict
```

Each seed produces one motion. The first input generates `00000001_000.npz` and `00000001_001.npz`. Batch results and a summary go to the output directory.

### Local prompt rewriting and duration estimation

Both features default to off for direct prompts and on for batch files. Install bitsandbytes with 4-bit support and place [Text2MotionPrompter](https://huggingface.co/Text2MotionPrompter/Text2MotionPrompter) in `weights/hymotion/Text2MotionPrompter`. Set `HYMOTION_PROMPT_MODEL_PATH` to reuse weights stored elsewhere.

```bash
INPUT_TEXT_DIR=save_results/hymotion/prompts.txt OUTPUT_DIR=save_results/hymotion/rewrite \
bash scripts/hymotion/run_hymotion.sh --seeds 42 --output_format dict
```

## Compilation and CPU offload

The [default configuration](../../configs/hymotion/hymotion.json) enables compilation. To disable it, point `CONFIG_JSON` to a file containing `{"use_compile": false}`. To reduce device memory usage, offload Transformer blocks to the CPU.

```bash
CONFIG_JSON=configs/hymotion/hymotion_offload.json bash scripts/hymotion/run_hymotion.sh
```

## Other devices

Use the vendor PyTorch environment and replace the single-device launcher with `scripts/platforms/<device>/run_hymotion.sh`. Choose `mlu`, `metax` or `ascend_npu`.

Optional graph replay requires single-device, single-stream CFG inference with one seed. On MLU or MetaX, first run `bash scripts/hymotion/build_rope.sh mlu` or `bash scripts/hymotion/build_rope.sh metax`. Disable compilation and CPU offload for graph replay.

```bash
PROMPT="A person walks forward." CONFIG_JSON=configs/hymotion/hymotion_graph.json \
bash scripts/platforms/ascend_npu/run_hymotion.sh --num_frames 120
```

Set `HYMOTION_MLU_SMOOTH=0` to disable accelerated smoothing on MLU590. On Ascend 910B2C, optionally load CANN and run `bash scripts/platforms/ascend_npu/build_hymotion.sh` to build fused kernels.

[HY-Motion-1.0](https://github.com/Tencent-Hunyuan/HY-Motion-1.0) · [License](../../lightx2v/models/networks/hymotion/LICENSE.txt)
