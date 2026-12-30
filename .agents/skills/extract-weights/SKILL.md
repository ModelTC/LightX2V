---
name: extract-weights
description: Extract a LoRA from two LightX2V checkpoints, export full student weights from training or RL, or collect calibration traces and reconstruct a Qwen-Image 2.1 LoRA.
---

# Extract LightX2V weights

Choose the requested artifact. Run the commands from the repository root, with a fresh output path.

- **LoRA from two models** — [extract by SVD](../../../tools/extract/extract_lora/SKILL.md). Start here when you have matching floating-point weights and no calibration data.
- **Standalone transformer** — [export student weights](../../../tools/extract/export_student_weights/SKILL.md). Use this to inspect training shards, select a student role or restore omitted frozen weights.
- **LoRA fitted to model activations** — [reconstruct with Qwen-Image 2.1 traces](../../../tools/extract/reconstruct_lora/SKILL.md). Reuse existing traces or collect them from the target pipeline.

For a trained adapter that needs merging or for key conversion before extraction, use [convert-weights](../convert-weights/SKILL.md). Report the exact components, selected layers or restored tensors, output paths and checks performed.
