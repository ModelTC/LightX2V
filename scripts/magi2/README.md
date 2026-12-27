# MAGI-2

[English](README.md) | [简体中文](README_zh.md)

Run from the LightX2V repository root with 8 GPUs, PyTorch 2.11+ and Triton 3.6+. Tested with Transformers 5.17.0 and 5.27.1.

## Download weights

```bash
src=/path/to/MAGI-2
hf download sand-ai/MAGI-2 --local-dir "$src"
hf download Qwen/Qwen3.5-27B --local-dir "$src/text_encoder"
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir "$src/vae"
hf download earlab/EAR_VAE pretrained_weight/ear_vae_44k.pyt --local-dir "$src/ear_vae"
```

## Run inference

In the launcher, set `lightx2v_path` to the repository root and `model_path` to the weights directory. Run the corresponding command below. The default preset is H100 BF16.

```bash
bash scripts/magi2/run_magi2_t2av_8gpu.sh      # Text to audio and video
bash scripts/magi2/run_magi2_i2av_8gpu.sh      # First frame to audio and video
bash scripts/magi2/run_magi2_ref_8gpu.sh       # Multimodal references
bash scripts/magi2/server/start_server_8gpu.sh # HTTP server
```

For the HTTP server, try the [text](server/post_magi2_t2av.py) or [image](server/post_magi2_i2av.py) client in another terminal.

## Presets

Set `--config_json` to the preset matching your GPU and weights. Adjust duration with `--seconds`, resolution with `--resolution` (540p or 720p) and frame rate with `--fps` (12.5 or 25).

| GPU | Configuration |
| --- | --- |
| H100 80 GB | [BF16](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_offload.json) · [FP8](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_fp8_offload.json) · [FP8 + Sage2](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_fp8_sage_attn2_triton.json) · [FP8 + Sparse Sage2](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_fp8_sage_attn2_sparse.json) |
| RTX 5090 32 GB | [BF16](../../configs/magi2/5090/magi2_5090_8gpu_sp8_ep8_bf16.json) · [FP8](../../configs/magi2/5090/magi2_5090_8gpu_sp8_ep8_fp8.json) · [NVFP4](../../configs/magi2/5090/magi2_5090_8gpu_sp8_ep8_nvfp4.json) |
| 240 GB per GPU | [BF16 fully resident](../../configs/magi2/magi2_8gpu_sp8_ep8.json) |

Dense Sage2 requires `sageattention` with `return_lse=True`. Sparse Sage2 defaults to `sage2_sparsity=0.8` and may affect output quality.

<details>
<summary>Convert BF16 weights to FP8 or NVFP4</summary>

Use the download directory as `src` and a separate empty directory as `dst`. After conversion, set `model_path` to `dst`.

**H100 FP8**

```bash
dst=/path/to/magi2-fp8
torchrun --standalone --nproc_per_node=8 -m tools.convert.quant_magi2 --model_path "$src" --output_path "$dst"
python -m tools.convert.quant_magi2_vae --model_path "$src" --output_path "$dst"
```

**RTX 5090 FP8 / NVFP4**

Both require the [SM120 CUDA extension](../../lightx2v_kernel/nvidia/cuda/README.md) and about 650 GiB of host RAM. For FP8, replace `--experts nvfp4` with `--experts fp8`. NVFP4 also requires FlashInfer.

```bash
dst=/path/to/magi2-5090
torchrun --standalone --nproc_per_node=8 -m tools.convert.quant_magi2 \
  --model_path "$src" --output_path "$dst" --scheme fp8-f16-accum --experts nvfp4
ln -s "$(realpath "$src/vae")" "$(realpath "$src/ear_vae")" "$dst/"
```

</details>
