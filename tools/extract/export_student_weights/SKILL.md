---
name: export-student-weights
description: Export a full training or RL student transformer on CPU from DCP, FSDP2, PyTorch or safetensors. Inspect the schema and restore deliberately omitted frozen weights.
---

# Export student weights

[Export script](export_student_weights.py) · [Checkpoint reader](../checkpoint_reader.py)

## Choose the component

Pass the exact file or component directory. Check the trainer's save path and contents before choosing a role.

| Input | Pass to `--checkpoint` |
| --- | --- |
| Full student or transformer | A `.safetensors` file, its shard directory, or the component inside `student_consolidated/`, often `student_consolidated/transformer/` |
| Tensor state dict | `model_state.pt` or a tensor dictionary in a modern `.pt`, `.pth` or `.bin` file |
| PyTorch distributed checkpoint (DCP) | The directory with `.metadata`, usually `dist_state/student` for a separate role, or `dist_state` for `student_model` or `model` |
| RL actor | `global_step_100/actor` with `fsdp_config.json` and all model rank files |

DCP reads the student namespace before `model` and skips optimizer and fake-model roles. Use a PyTorch version compatible with the trainer. RL needs a one-dimensional FSDP2 mesh with shard or replica placements. Only open trusted actor checkpoints because DTensor rank files require pickle loading. For a trained adapter use [merge LoRA](../../convert/merge_lora/SKILL.md) first.

## Export and verify

Run one CPU process from the repository root. The base transformer supplies a schema and a fallback `config.json`. It can be omitted if the student is complete and has its own config, including `actor/huggingface/config.json`.

```bash
python tools/extract/export_student_weights/export_student_weights.py \
  --checkpoint runs/checkpoint-100/dist_state/student \
  --base_model models/base/transformer --output out/student
```

For an RL actor, replace `--checkpoint` with `--checkpoint runs/global_step_100/actor`. Dtypes are preserved unless you choose `--dtype bf16`, `fp16` or `fp32`. Each shard targets 2 GiB by default. Set `--max_shard_size_gb` to change it. A single tensor can exceed the limit.

Compare the student's keys and shapes to the base. If training intentionally omitted frozen tensors, verify their names against the training configuration before adding `--fill_missing_from_base`. Review `filled_from_base` in `export_manifest.json`. Unexpected omissions can indicate the wrong role or an incomplete checkpoint.

Reopen the fresh directory with `ModelWeights`. Check the index covers every tensor and compare representative trained and restored tensors after dtype conversion. The result contains transformer weights and config only. Use it as `--target` for [LoRA extraction](../extract_lora/SKILL.md) or as a component in a matching pipeline. For block-based lazy loading follow [shard by block](../../convert/shard/SKILL.md).
