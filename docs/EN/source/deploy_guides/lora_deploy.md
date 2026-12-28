# LoRA Model Deployment and Related Tools

`lora_mode` accepts `merge` (default), `separate`, and `consumer`. `separate` computes independent base/adapter branches and supports runtime adapter switching on supported models. `consumer` fuses their addition into MiniMax-H3's activation and residual kernels; other models reject it. H3 consumer supports CUDA eager and `use_compile: true`, including sequence parallelism, but not tensor parallelism or GEMM calibration. Modes are never switched automatically.

LoRA (Low-Rank Adaptation) is an efficient model fine-tuning technique that significantly reduces the number of trainable parameters through low-rank matrix decomposition. LightX2V fully supports LoRA technology, including LoRA inference, LoRA extraction, and LoRA merging functions.

## 🎯 LoRA Technical Features

- **Efficient Fine-tuning**: Dramatically reduces training parameters through low-rank adaptation
- **Flexible Deployment**: Supports dynamic loading and removal of LoRA weights
- **Multiple Formats**: Supports various LoRA weight formats and naming conventions
- **Comprehensive Tools**: Provides complete LoRA extraction and merging toolchain

## 📜 LoRA Inference Deployment

### Configuration File Method

Specify LoRA path in configuration file:

```json
{
  "lora_mode": "merge",
  "lora_configs": [
    {
      "path": "/path/to/your/lora.safetensors",
      "strength": 1.0
    }
  ]
}
```

**Configuration Parameter Description:**

- `lora_configs[].path`: Weight file path in each LoRA entry; static merging supports multiple entries
- `lora_configs[].strength`: LoRA strength coefficient, controls LoRA's influence on the original model

Execution mode is configured through **`lora_mode` in JSON**: `merge` (default), `separate`, or `consumer`. It is a startup setting shared by inference, the server, and cache export. Precision remains controlled by the `LORA_DTYPE` environment variable.

### LoRA precision

Use the environment variable `LORA_DTYPE=BF16|FP16|FP32` for all three modes. When unset, it follows `DTYPE` (normally BF16), independently of `SENSITIVE_LAYER_DTYPE`.

```bash
export DTYPE=BF16
export SENSITIVE_LAYER_DTYPE=FP32
export LORA_DTYPE=FP32
# Launch inference/server as usual; all torchrun ranks inherit these settings.
```

| Mode | What `LORA_DTYPE` controls | What keeps its existing dtype |
|---|---|---|
| `merge` | A/B weights, low-rank delta computation, and addition with the base (without lowering the base precision) | Stored merged base weights |
| `separate` | A/B weights and both LoRA GEMMs; add the result to the base output before rounding back | Base GEMM, quantization scheme, and layer output |
| `consumer` | Same branch precision and output-rounding boundary as `separate`; the sum is fused into its consumer | Base GEMM and downstream activation/residual precision |

FP32 LoRA does **not** make the whole model FP32. FP32 merge still rounds back to the stored base dtype, so it is not numerically equivalent to keeping a separate branch. FP32 branches require more memory/compute; no speedup or quality gain is guaranteed. For merge, multiple adapters are applied and rounded back individually in configuration order.

The JSON flag `lora_merge_force_fp32` has been removed: replace its former `true` setting with `export LORA_DTYPE=FP32`. Do not add `lora_dtype` to JSON. Set the environment before starting the process; changing it requires a restart. Standalone conversion tools retain their own dtype options.

When launching the Qwen Image 2512 T2I, Qwen Image Edit 2511 I2I, or Wan Animate LoRA preset from a custom CLI, Python, or serving entry point, set `LORA_DTYPE=FP32` before startup to reproduce its CPU merge precision.

### Command Line Method

Merge the `lora_configs` field above into a complete Wan config, then pass it through `--config_json`. The CLI has no separate LoRA path or strength options:

```bash
python -m lightx2v.infer \
  --model_cls wan2.1 \
  --task t2v \
  --model_path /path/to/model \
  --config_json /path/to/config.json \
  --prompt "Your prompt here"
```

### Multiple LoRAs Configuration

To use multiple LoRAs with different strengths, specify them in the config JSON file:

```json
{
  "lora_mode": "merge",
  "lora_configs": [
    {
      "path": "/path/to/first_lora.safetensors",
      "strength": 0.8
    },
    {
      "path": "/path/to/second_lora.safetensors",
      "strength": 0.5
    }
  ]
}
```

### Wan compatibility and Wan2.2 names

The JSON blocks on this page are fragments to merge into a complete model config. Wan defaults to static merging, which cannot be combined with `dit_quantized` or `lazy_load`. With `lora_mode: "separate"`, each submodel uses only the first matching LoRA entry; the multi-entry example does not imply dynamic stacking.

Wan2.2 MoE requires `name` to assign LoRA weights to the high-noise and low-noise models:

```json
{
    "lora_configs": [
        {
            "name": "high_noise_model",
            "path": "/path/to/high_noise_lora.safetensors",
            "strength": 1.0
        },
        {
            "name": "low_noise_model",
            "path": "/path/to/low_noise_lora.safetensors",
            "strength": 1.0
        }
    ]
}
```

### MiniMax-H3 native LoRAs

The published non-ComfyUI H3 Turbo files use `*.lora_A.default.weight` / `*.lora_B.default.weight`. Alpha priority is **per-layer alpha tensor → file metadata alpha → `lora_configs[].alpha`**. Config alpha is ignored where embedded alpha exists. Logs report source, value, and layer count. Rank is read from the factors; AdaLN and `norm_out.linear` need no separate settings. Files without any embedded alpha require config alpha.

H3 supports a single active adapter in `separate`/`consumer`, including FP8/INT8 base GEMMs; these modes do not merge into quantized weights. Consumer compatibility does not imply every quantization backend has been benchmarked. Compile compatibility also depends on the selected GEMM/attention backend.

When using persistent AdaLN caching, export with the same LoRA, strength, alpha, scheduler, **`lora_mode`**, and **`LORA_DTYPE`** as inference. Separate and consumer share modulation arithmetic/cache; merge uses a different cache. The cache fingerprint includes resolved alpha and LoRA dtype, and cached modulation updates are not applied twice. Prepare the replacement/base cache before switching/removing an adapter. See [H3 inference and cache commands](https://github.com/ModelTC/LightX2V/blob/main/scripts/minimax_h3/README.md).

### Supported LoRA Formats

LightX2V supports multiple LoRA weight naming conventions:

| Format Type | Weight Naming | Description |
|-------------|---------------|-------------|
| **Standard LoRA** | `lora_A.weight`, `lora_B.weight` | Standard LoRA matrix decomposition format |
| **Down/Up Format** | `lora_down.weight`, `lora_up.weight` | Another common naming convention |
| **Diff Format** | `diff` | `weight` difference values |
| **Bias Diff** | `diff_b` | `bias` weight difference values |
| **Modulation Diff** | `diff_m` | `modulation` weight difference values |

### Inference Script Examples

**Step Distillation LoRA Inference:**

```bash
# T2V LoRA Inference
bash scripts/wan/inference/distill/run_wan_t2v_distill_lora.sh

# I2V LoRA Inference
bash scripts/wan/inference/distill/run_wan_i2v_distill_lora.sh
```

### Using LoRA in API Service

Specify through the [config file](https://github.com/ModelTC/lightx2v/blob/main/configs/distill/wan21/wan_t2v_distill_lora_4step_cfg.json), then modify the startup command in [scripts/server/start_server.sh](https://github.com/ModelTC/lightx2v/blob/main/scripts/server/start_server.sh):

```bash
python -m lightx2v.server \
  --model_cls wan2.1 \
  --task t2v \
  --model_path $model_path \
  --config_json ${lightx2v_path}/configs/distill/wan21/wan_t2v_distill_lora_4step_cfg.json \
  --port 8000
```

## 🔧 LoRA extraction

Run from the repository root with two matching floating-point transformer components. This example extracts two Wan projections per block using FP32 SVD.

```bash
python tools/extract/extract_lora/extract_lora.py \
  --source models/wan/transformer --target out/student \
  --layers 'blocks.*.self_attn.q' 'blocks.*.self_attn.v' \
  --rank 32 --output out/wan_qv.safetensors
```

- [Choose layers and align layouts](https://github.com/ModelTC/LightX2V/blob/main/tools/extract/extract_lora/SKILL.md) for Wan or Qwen-Image 2.1. Each changed layer gets two factors and an FP32 alpha.
- [Export a student transformer](https://github.com/ModelTC/LightX2V/blob/main/tools/extract/export_student_weights/SKILL.md) from a training or RL checkpoint. Pass the exact component, such as `dist_state/student` or `actor`.
- [Reconstruct a Qwen-Image 2.1 LoRA](https://github.com/ModelTC/LightX2V/blob/main/tools/extract/reconstruct_lora/SKILL.md) using calibration traces. The guide covers native collection, single-GPU and distributed fitting, and comparison with the saved SVD baseline.

## 🔀 Merge LoRA offline

Use [merge LoRA](https://github.com/ModelTC/LightX2V/blob/main/tools/convert/merge_lora/SKILL.md) with a matching safetensors base before quantization.

```bash
python tools/convert/merge_lora/merge_lora.py \
  --source models/wan/transformer --lora_path out/wan_qv.safetensors \
  --lora_strength 1.0 --output out/merged.safetensors
```

Check that all intended projections were updated. A partial match can still produce a file. For older Qwen adapters check the `transformer.` prefix and split any fused MLP weights. Remove merged adapters from the inference configuration.
