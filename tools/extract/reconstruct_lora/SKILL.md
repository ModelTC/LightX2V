---
name: reconstruct-lora
description: Collect native Qwen-Image 2.1 calibration traces and reconstruct a LoRA by fitting temporal projections, input, transformer blocks and output. Compare against an SVD baseline.
---

# Reconstruct a Qwen-Image 2.1 LoRA

- **Only have two checkpoints or want a quick adapter?** Start with [plain SVD](../extract_lora/SKILL.md).
- **Already have native traces?** Check the target, schedule and request selection, then go to [reconstruction](#reconstruction).
- **Need traces?** Use the full tuned pipeline to collect them first. Reconstruction itself only reads transformer weights and traces.

Run from the repository root. Reserve separate prompts and reference images for evaluation.

## Collect calibration traces

[Collector](collect_qwen_image_21_traces.py) · [Native inference settings](qwen_image_21_calibration.json)

Use the native LightX2V inference environment. The target directory needs `transformer`, `text_encoder`, `processor`, `vae` and `scheduler`. Each JSONL row needs `prompt`, `target_height` and `target_width` in multiples of 32, plus optional `source_images` paths relative to the manifest. An empty list means text-to-image. One or more paths select single- or multi-reference editing.

```bash
python tools/extract/reconstruct_lora/collect_qwen_image_21_traces.py \
  --model_path models/tuned --manifest data/train.jsonl \
  --counts 1 1 1 --seed 42 --output out/traces --dry_run
```

The three counts are text-only, single-reference and multi-reference requests, in that order. Dry run checks startup configuration and selected paths without loading the model or writing traces. Remove `--dry_run` to collect. Sampling uses the seed, with `seed + manifest index` for inference. The supplied four-step configuration uses BF16 conditional inference. For a different schedule, edit a copy and pass `--config`. Explicit sigmas take priority. With static shifting, saved `sample_sigmas` are already shifted and must match the step count.

For a larger collection use a new shared directory and one worker per GPU. For example, `512 256 256` at four steps gives 4,096 samples.

```bash
torchrun --standalone --nproc_per_node=4 tools/extract/reconstruct_lora/collect_qwen_image_21_traces.py \
  --model_path models/tuned --manifest data/train.jsonl \
  --counts 512 256 256 --output out/full_traces
```

Check `calibration_selection.json` for `complete: true`, the exact file list, requests and effective config. Use a fresh directory after an interrupted collection. Each trace stores the text/reference condition, canvas, timesteps and pre-denoising latents. For a visual preview rerun the selected request with `save_result_path` in the native pipeline.

## Reconstruction

[Reconstruction script](reconstruct_qwen_image_21.py) · [Example JSON](qwen_image_21_reconstruction.json)

Use a Diffusers build with `diffusers.models.transformers.transformer_qwenimage21`. The [RL requirements](../../../lightx2v_rl/requirements/qwen_image21.txt) give a known revision. Collection and reconstruction can use separate environments.

```bash
mkdir -p out
cp tools/extract/reconstruct_lora/qwen_image_21_reconstruction.json out/run.json
```

Edit `out/run.json` before launching. Relative paths use the working directory.

- Set `source` and `target` to matching transformer components with [split Qwen MLPs](../extract_lora/SKILL.md#fused-qwen-mlps). Keep the source transformer's `config.json` beside its weights. The reference implementation uses causal conditioning and patch size 1.
- Set `calibration` to the collection directory. A single native v1 `.pt` or a directory of loose v1 traces works too. Keep each loose directory specific to one target and schedule. Each captured step becomes one sample. Use at least one sample per process.
- Choose a fresh `output` ending in `.safetensors` and a shared `work_dir` with space for rolling teacher and student features. At 1024 × 1024 with hidden width 4096 and BF16, just the target tokens for 4,096 samples take about 128 GiB **per feature stream**. Budget extra for reference tokens, text, QDrop and overlapping stages. Start with the small collection and a few iterations.
- Set `batch_size` to a positive multiple of the process count. Each rank processes one sample per forward and accumulates `batch_size / world_size` microsteps. Use `device` set to `cuda` with torchrun. `compute_dtype` controls the frozen model, `dtype` controls saved factors, and trainable factors stay FP32.
- The default initializes by SVD and saves `<stem>.svd.safetensors`. For repeat experiments add `initial_lora` pointing at that baseline. Its layer set, effective ranks and alpha must match. Reconstruction includes unchanged layers with random down and zero up to allow learning. Ordinary extraction skips these layers.

| Experiment | `temporal_mode` | `qdrop_student_prob` |
| --- | --- | --- |
| Sequential time projections, Q-Diffusion style | `sequential` | `1.0` |
| Joint time projections, TFMQ style | `joint` | `1.0` |
| Joint with QDrop | `joint` | `0.5` |

Choose one launch command per output.

```bash
python tools/extract/reconstruct_lora/reconstruct_qwen_image_21.py --config out/run.json
```

```bash
torchrun --standalone --nproc_per_node=4 tools/extract/reconstruct_lora/reconstruct_qwen_image_21.py --config out/run.json
```

## Check the result

Inspect `config.json`, `calibration.json` and `metrics.jsonl` in the printed run directory. Each fitted unit compares the final and initial mean of per-sample FP32 losses using pure student inputs, excluding DDP padding. A worse fit restores the initial factors. A stage's initial loss already reflects earlier updates.

[Merge](../../convert/merge_lora/SKILL.md) the baseline and the reconstructed adapter into **separate copies** of the same source. Verify full target coverage. Compare target-token predictions with the tuned transformer on identical inputs, then compare held-out generations from all three pipelines using the same sampler and seeds. Report both comparisons. Local rollback alone gives no end-to-end quality guarantee.

## Adapting the algorithm

Use [Qwen units](qwen_image_21_units.py) as the numerical reference. Sequential fitting supervises the first projection, embedding, modulation and scale in order. Joint fitting sums modulation and scale MSE. Both paths keep a separate zero-time condition row. Replay rounds timesteps in collection precision before division by 1000. Check text masks, reference order, RoPE and target tokens against the full differentiable model.

For another model, write its units and stage order separately. Reuse [fit_unit](fit_unit.py) with a differentiable unit defining `loss(prediction, record)` and an indexable sequence of device records. Freeze all but the current factors. Keep teacher and student feature chains separate through unselected blocks too. QDrop mixes only paired block/output inputs per element during training, leaving conditions and targets intact. Verify full-model parity on a tiny checkpoint before scaling up.
