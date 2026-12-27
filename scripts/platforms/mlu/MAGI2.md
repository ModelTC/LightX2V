# MAGI-2 on MLU590

Use eight 80 GB MLU590 cards in one host. Install the Cambricon builds of PyTorch, torch_mlu and torch_mlu_ops for the same runtime. The tested environment uses PyTorch 2.13.0, torch_mlu 1.34.1, torch_mlu_ops 1.13.0, Triton 3.4.0+mlu2.1.3 and Transformers 5.17.0. Install the [MAGI-2 dependencies and checkpoints](../../magi2/README.md) using the MLU PyTorch environment. CUDA FlashAttention is not needed.

Set `lightx2v_path` and `model_path` in the corresponding launcher. Both launchers select `cambricon_mlu` and use CNCL. Run one at a time on a host.

## MAGI-2

`model_path` must contain `base`, `text_encoder`, `vae`, `turbo_vae` and `ear_vae`. Symlinks are supported. The [configuration](../../../configs/platforms/mlu/magi2_8gpu.json) shares one eight-card group for Ulysses sequence parallelism and expert head parallelism. Leave block offload and pinned host memory enabled. Each rank's weight shard exceeds the capacity of one card. The text encoder and VAEs move onto the first card in separate stages.

```bash
bash scripts/platforms/mlu/run_magi2_8card.sh
```

The grouped MoE kernel uses 16384 tokens per head and chunk. Set `moe_chunk_size` to a smaller value to reduce peak memory, or set it to 0 for a single chunk. Set `moe_backend` to `torch` to compare with the portable implementation.

The example runs 16 Euler steps at 1280×720. The one-second request produces 26 frames at 25 fps and stereo audio at 44.1 kHz. To fix the first frame, edit the script to use `--task i2av` with `--image_path`. See the [MAGI-2 guide](../../magi2/README.md) for reference groups.

## MAGI-2 Preview

Point `model_path` to the Preview checkpoint. The [Preview configuration](../../../configs/platforms/mlu/magi2_preview_8gpu.json) uses CFG2, SP4, EP4 and stage offload. The first stage produces a low-resolution clip. The Refiner then increases spatial and temporal resolution.

```bash
bash scripts/platforms/mlu/run_magi2_preview_8card.sh
```
