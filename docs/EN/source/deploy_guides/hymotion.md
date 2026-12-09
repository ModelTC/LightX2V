# HY-Motion-1.0 text-to-motion

Generate a single person's 3D human motion from a text prompt on one NVIDIA A100. The runner saves a motion NPZ; it can also return the motion tensors through the Python pipeline. The main transformer/text matrix work uses BF16, while sampling, normalization and geometry preserve the native FP32 paths.

## Prepare inputs

Install LightX2V using the [quickstart](../getting_started/quickstart.md) in a CUDA/BF16 environment. The validated stack uses Python 3.10, PyTorch 2.6.0 with CUDA 12.4, and Transformers 4.53.3. The launcher selects the required runtime settings. For direct Python use, set `PLATFORM=cuda` and `DTYPE=BF16` before importing LightX2V.

Use the standard 1.0B motion checkpoint, Qwen3-8B, and CLIP ViT-L/14: [HY-Motion-1.0](https://huggingface.co/tencent/HY-Motion-1.0), [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B), [CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14). Replace `/models` below with your local storage directory. Existing downloads can be reused.

```bash
export MODEL_PATH=/models/HY-Motion-1.0
export QWEN_MODEL_PATH=/models/Qwen3-8B
export CLIP_MODEL_PATH=/models/clip-vit-large-patch14
python - <<'PYCODE'
import os
from huggingface_hub import snapshot_download

snapshot_download("tencent/HY-Motion-1.0", local_dir=os.environ["MODEL_PATH"],
                  allow_patterns=["HY-Motion-1.0/*", "LICENSE*", "NOTICE*"])
files = ["*.json", "*.safetensors", "*.txt", "*.jinja", "LICENSE*", "NOTICE*"]
snapshot_download("Qwen/Qwen3-8B", local_dir=os.environ["QWEN_MODEL_PATH"], allow_patterns=files)
snapshot_download("openai/clip-vit-large-patch14", local_dir=os.environ["CLIP_MODEL_PATH"], allow_patterns=files)
PYCODE
```

Five fixed skeleton files come from the [official inference assets](https://github.com/Tencent-Hunyuan/HY-Motion-1.0/tree/master/scripts/gradio/static/assets/dump_wooden). They are Git LFS objects; the following command downloads their binary contents from a pinned source revision. A raw Git LFS pointer is not a usable skeleton file.

```bash
source_url=https://media.githubusercontent.com/media/Tencent-Hunyuan/HY-Motion-1.0
source_rev=c71ea6c694d8f221c742ff435d9447fa88f91707
asset_path=scripts/gradio/static/assets/dump_wooden
mkdir -p "$MODEL_PATH/assets/dump_wooden"
for name in v_template.bin j_template.bin skinWeights.bin skinIndice.bin kintree.bin; do
  curl --fail --location "$source_url/$source_rev/$asset_path/$name" \
    --output "$MODEL_PATH/assets/dump_wooden/$name"
done
```

The resulting layout is:

```text
$MODEL_PATH/
  HY-Motion-1.0/config.yml
  HY-Motion-1.0/latest.ckpt
  assets/dump_wooden/{v_template.bin,j_template.bin,skinWeights.bin,skinIndice.bin,kintree.bin}
```

A directory containing `config.yml` and `latest.ckpt` directly is also accepted. Normalization mean/std are read from the checkpoint; separate statistics NPY files are unnecessary. To keep the skeleton elsewhere, set `HYMOTION_ASSETS_PATH` to the directory containing `dump_wooden`, or supply `body_model_path` in the deployment configuration. No assets are bundled in the inference code.

## Run

From the LightX2V repository root, keep the three model-path variables exported above and run:

```bash
CUDA_VISIBLE_DEVICES=0 \
PROMPT="A person walks forward and raises both arms." \
SEED=42 SAVE_RESULT_PATH=save_results/hymotion/walk.npz \
bash scripts/hymotion/run_hymotion.sh --num_frames 120
```

The seed defaults to 42 and frame count to 120. Native generation clamps requested lengths to 20–360 frames. Frame rate, sampling steps and guidance defaults come from the checkpoint configuration. An optional `CONFIG_JSON` can override `infer_steps` and `cfg_scale`; request defaults belong under `request_defaults`. Set `PYTHON_BIN` if the environment's interpreter is not named `python`.

## Python and service integration

Keep the same model paths and set the runtime environment before starting Python:

```bash
export PLATFORM=cuda DTYPE=BF16
```

```python
import os
from lightx2v import LightX2VPipeline

config = {
    "model_cls": "hymotion", "task": "t2m",
    "model_path": os.environ["MODEL_PATH"],
    "qwen_model_path": os.environ["QWEN_MODEL_PATH"],
    "clip_model_path": os.environ["CLIP_MODEL_PATH"],
}
with LightX2VPipeline(config) as pipe:
    result = pipe.generate(prompt="A person waves with the right hand.", seed=42,
                           num_frames=120, save_result_path="save_results/hymotion/wave.npz")
```

The standard runner and request Spec also expose `t2m` through the [task service](deploy_service.md). Use the generic `/v1/tasks/` interface for the `motion` NPZ artifact.

## Output and implementation

The NPZ contains `poses` (F × 156 axis-angle values for 52 joints), `trans` (F × 3), `betas`, `gender`, `Rh`, `mocap_framerate` and `num_frames`. Additional native fields are `latent_denorm`, `keypoints3d`, `rot6d`, `transl` and `root_rotations_mat`.

`weights/` constructs checkpoint-compatible tensor containers. `infer/` reads them explicitly for text encoding, transformer evaluation and postprocessing. The model uses `BaseTransformerModel`; registered LightX2V operators provide the matrix, normalization, attention and RoPE implementations.

The adapted upstream code is distributed with its model-specific `LICENSE.txt` and `NOTICE` under `lightx2v/models/networks/hymotion/`.
