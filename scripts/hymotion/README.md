# HY-Motion-1.0 text-to-motion

[English](README.md) | [简体中文](README_zh.md)

Generate human motion from a text prompt on one NVIDIA, Cambricon MLU, MetaX/Muxi or Ascend NPU device using BF16 inference. Run the commands below from the LightX2V repository root.

## Environment and weights

Complete the [LightX2V environment setup](../../docs/EN/source/getting_started/quickstart.md). The validated runtime uses PyTorch 2.6.0 / CUDA 12.4 and Transformers 4.53.3.

Motion decoding imports rotation helpers from the official HY-Motion module. Download it once and repeat the last line in each new inference shell.

```bash
rev=4e426f5a1021cbcf7f375458c37b840ee7225229
src_dir="$HOME/.local/share/lightx2v/hymotion-4e426f5a"
mkdir -p "$src_dir/hymotion/utils"
curl -fL -H 'Accept: application/vnd.github.raw+json' \
  "https://api.github.com/repos/Tencent-Hunyuan/HY-Motion-1.0/contents/hymotion/utils/geometry.py?ref=$rev" \
  -o "$src_dir/hymotion/utils/geometry.py"
export PYTHONPATH="$HOME/.local/share/lightx2v/hymotion-4e426f5a${PYTHONPATH:+:$PYTHONPATH}"
```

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
export MODEL_PATH=weights/hymotion
export QWEN_MODEL_PATH=weights/Qwen3-8B
export CLIP_MODEL_PATH=weights/clip-vit-large-patch14
PROMPT="A person walks forward and raises both arms." \
SEED=42 SAVE_RESULT_PATH=save_results/hymotion/result.npz \
bash scripts/hymotion/run_hymotion.sh --num_frames 120
```

`MODEL_PATH` may also point directly at the directory containing `config.yml` and `latest.ckpt`. Set `PYTHON_BIN` to select another interpreter.
The seed defaults to 42 and frame count to 120; native output length is clamped to 20–360 frames. Sampling steps, guidance and frame rate come from the model configuration. Use `CONFIG_JSON` to override fixed sampling settings.

## Outputs and batch input

The example writes `result_000.npz` and `result_meta.json` under `save_results/hymotion`. Each seed produces one numbered NPZ with `gender`, `Rh`, `trans` (F × 3), `poses` (F × 156) and `betas`. Without an explicit path, single prompts use a timestamp under `output/gradio`.

For FBX and prompt TXT files, install `transforms3d` and the Autodesk FBX Python SDK and set `HYMOTION_FBX_TEMPLATE_PATH` to the rigged template (default `$MODEL_PATH/assets/wooden_models/boy_Rigging_smplx_tex.fbx`). Use `--output_format dict` to skip FBX. Single requests return HTML in memory. Viewing it requires access to Three.js and WoodenModel assets.

For batch input, supply a TXT file (one `prompt#frames#id` per line), a JSON object mapping group names to lists of such lines, or a directory containing these files. Duplicate IDs across files get a file suffix. Within one group of one file, IDs must be unique.

```bash
INPUT_TEXT_DIR=prompts OUTPUT_DIR=save_results/hymotion bash scripts/hymotion/run_hymotion.sh --disable_rewrite --disable_duration_est --seeds 42 43
```

Single prompts disable rewriting and duration estimation by default. Batch mode enables both unless disabled as above. Set `HYMOTION_PROMPT_HOST` for a remote rewriter or `HYMOTION_PROMPT_MODEL_PATH` for local Text2MotionPrompter weights with 4-bit bitsandbytes.

## Execution modes

The default script uses `configs/hymotion/hymotion.json` with compilation enabled. Compilation and splitting CFG across devices can change rounding. For eager inference or a backend without compilation support, set `CONFIG_JSON` to a JSON file containing `{"use_compile": false}`. The following commands select block CPU offload, two-device CFG (guidance scale above 1), or the local server. Run the client in another terminal. It polls the task and prints a download URL for each artifact.

```bash
CONFIG_JSON=configs/hymotion/hymotion_offload.json bash scripts/hymotion/run_hymotion.sh
CUDA_VISIBLE_DEVICES=0,1 bash scripts/hymotion/run_hymotion_t2m_cfg.sh
bash scripts/hymotion/server/start_server.sh
python scripts/hymotion/server/post_t2m.py
```

## Accelerators

Use the vendor's PyTorch and device extensions. Matrix multiplication and attention use BF16. Normalization, integration, CFG and geometry use FP32. On Ascend the runner disables HF32 during generation and restores the previous settings on exit.

| Hardware | `PLATFORM` | Entry | Visible device variable |
| --- | --- | --- | --- |
| NVIDIA | `cuda` (default) | `scripts/hymotion/run_hymotion.sh` | `CUDA_VISIBLE_DEVICES` |
| Cambricon MLU590 | `cambricon_mlu` | `scripts/platforms/mlu/run_hymotion.sh` | `MLU_VISIBLE_DEVICES` |
| MetaX/Muxi C500 | `metax_cuda` | `scripts/platforms/metax/run_hymotion.sh` | `MACA_VISIBLE_DEVICES` / `CUDA_VISIBLE_DEVICES` |
| Ascend | `ascend_npu` | `scripts/platforms/ascend_npu/run_hymotion.sh` | `ASCEND_RT_VISIBLE_DEVICES` |

### Optional single-device graph replay

Use a source checkout, the vendor runtime and the weight paths above. The default configuration stays unchanged. For repeated single-seed requests with CFG, select `configs/hymotion/hymotion_graph.json`. Build only the kernel for your hardware, once, in the same checkout and runtime.

| Device | Build command | Captured work |
| --- | --- | --- |
| MLU590 | `bash scripts/hymotion/build_rope.sh mlu` with cncc and CNRT | MLUGraph covers one transformer step including conditioning and projection |
| MetaX C500 | `bash scripts/hymotion/build_rope.sh metax` with mxcc and MACA | CUDAGraph on MACA covers the 27 transformer blocks |
| Ascend 910B2C | Uses torch_npu by default. For 360 motion and 128 text positions, source CANN and run `bash scripts/platforms/ascend_npu/build_hymotion.sh` to enable fused attention, Q/K normalization and rotation, adaptive normalization and gated residuals | NPUGraph covers the 27 blocks and output projection |

```bash
# Choose mlu, metax or ascend_npu
device=ascend_npu
CONFIG_JSON=configs/hymotion/hymotion_graph.json bash scripts/platforms/$device/run_hymotion.sh --num_frames 120
```

The first eligible step warms up and captures the graph. Each replay refreshes the inputs, including the joint attention mask. Interleaved rotation uses FP32 arithmetic and returns BF16. CFG and Euler updates stay outside the graph. Use a single serial inference stream with resident weights. Compilation, CPU offload and parallel execution are incompatible. Other input shapes, changes in input dtype or streams use the original implementation.

The MLU590 build also compiles the nine-frame quaternion smoother. It computes the Markley average for 22 joints in FP32 outside graph replay. A small principal eigengap, lack of convergence or a missing kernel selects the original CPU path. Set `HYMOTION_MLU_SMOOTH=0` to disable smoothing acceleration independently.

[Tencent-Hunyuan/HY-Motion-1.0](https://github.com/Tencent-Hunyuan/HY-Motion-1.0) · [Model license](../../lightx2v/models/networks/hymotion/LICENSE.txt)
