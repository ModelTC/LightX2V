# MAGI-2

[English](README.md) | [简体中文](README_zh.md)

LightX2V 支持 8 卡 **MAGI-2**（`--model_cls magi2`）推理，采用 Ulysses 序列并行（`SP=8`）与 Multi-Head MoE 专家并行（`EP=8`）。

## 权重下载

按官方目录结构下载到同一目录（也可在配置 JSON 中通过 `base_ckpt`、`turbo_vae_ckpt`、`text_encoder_ckpt`、`video_vae_ckpt`、`audio_vae_ckpt`、`audio_latent_stats_path` 单独指定）：

```bash
hf download sand-ai/MAGI-2 --local-dir /path/to/MAGI-2
hf download Qwen/Qwen3.5-27B --local-dir /path/to/MAGI-2/text_encoder
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir /path/to/MAGI-2/vae
hf download earlab/EAR_VAE pretrained_weight/ear_vae_44k.pyt --local-dir /path/to/MAGI-2/ear_vae
```

> 要求 `DTYPE=BF16`（`scripts/base/base.sh` 默认值）和 `transformers==5.17.0`。

## 8 × H100（80 GB）

H100 的 Gluon MoE 和 `sage_attn2_triton` 需要 PyTorch 2.11 及以上、Triton 3.6 及以上。BF16 和 FP8 均请安装当前仓库的 NVIDIA Triton 算子包。

### 预设配置

| 配置 | 精度 | 注意力 | Offload | 默认参数 |
| --- | --- | --- | --- | --- |
| [BF16 Block Offload](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_offload.json) | BF16 | FlashAttention 3 | 按块卸载（Pre/Post 与第 0 层常驻） | 10s，16 步 |
| [FP8 Block Offload](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_fp8_offload.json) | FP8（`fp8-triton`） | FlashAttention 3 | 按块卸载 | 10s，16 步 |
| [FP8 长序列 Sage2](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_fp8_sage_attn2_triton.json) | FP8（`fp8-triton`） | `sage_attn2_triton`（SM90 Gluon + 负载均衡） | 按块卸载 | 30s，4 步 |
| [BF16 全常驻（8×240 GB）](../../configs/magi2/magi2_8gpu_sp8_ep8.json) | BF16 | FlashAttention 3 | 无（`cpu_offload=false`） | 10s，16 步 |

- H100 预设默认同时开启 `use_compile` 与 `warmup`。
- `sage_attn2_triton` 面向 SM90 长序列（有效 token 数 `300000`–`1048576`、SP=8，默认 `sage2_load_balance=true`），不满足条件时自动回退原版 `sage_attn2`。两种 Sage2 后端均需安装支持 `return_lse=True` 的 `sageattention`。

### BF16 命令行与 HTTP 服务

修改脚本中的 `lightx2v_path` 和 `model_path` 后运行：

```bash
# 命令行：文生音视频 / 首帧图生音视频 / 多模态参考
bash scripts/magi2/run_magi2_t2av_8gpu.sh
bash scripts/magi2/run_magi2_i2av_8gpu.sh
bash scripts/magi2/run_magi2_ref_8gpu.sh

# HTTP 服务
bash scripts/magi2/server/start_server_8gpu.sh
python scripts/magi2/server/post_magi2_t2av.py
python scripts/magi2/server/post_magi2_i2av.py
```

### FP8 安装、权重转换与推理

在仓库根目录安装 NVIDIA Triton 算子包（需要支持 Gluon 的 Triton）：

```bash
python -m pip install --no-build-isolation --no-deps -e lightx2v_kernel/nvidia/triton
```

将 BF16 权重转换到独立空目录（中断续转时可加 `--resume`）：

```bash
src=/path/to/MAGI-2
dst=/path/to/magi2-fp8
torchrun --standalone --nproc_per_node=8 tools/convert/quant_magi2.py --model_path "$src" --output_path "$dst"
python tools/convert/quant_magi2_vae.py --model_path "$src" --output_path "$dst"
```

运行 FP8 推理（保持 `DTYPE=BF16`，旧配置及权重索引中的 `fp8-sgl` 会自动映射到 `fp8-triton`）：

```bash
DTYPE=BF16 torchrun --standalone --nproc_per_node=8 -m lightx2v.infer   --model_cls magi2 --task t2av --model_path /path/to/magi2-fp8   --config_json configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_fp8_offload.json   --prompt "Waves wash over a rocky beach at dawn."   --save_result_path ./magi2-fp8.mp4
```

30 秒长序列推理可将 `--config_json` 替换为 `configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_fp8_sage_attn2_triton.json`。

## 8 × RTX 5090（32 GiB）

### 预设配置

| 配置 | 路由专家 | 注意力 | SP / EP 通信 |
| --- | --- | --- | --- |
| [BF16](../../configs/magi2/5090/magi2_5090_8gpu_sp8_ep8_bf16.json) | BF16 | SageAttention 2 | BF16 |
| [FP8](../../configs/magi2/5090/magi2_5090_8gpu_sp8_ep8_fp8.json) | FP8（`fp8-f16-accum`） | SageAttention 2 | FP8 |
| [NVFP4](../../configs/magi2/5090/magi2_5090_8gpu_sp8_ep8_nvfp4.json) | NVFP4 W4A4 | FlashInfer NVFP4 | FP8 |

- 三套配置均使用 SP8、EP8、按块卸载、EP 通信重叠和 Wan BF16 并行解码（默认 10 秒静音、16 步；默认关闭 `warmup` 和 `use_compile`）。
- FP8 与 NVFP4 使用 `fp8-f16-accum`（要求 LightX2V CUDA 扩展支持 SM120，锁页权重约需 650 GiB 主机内存）。
- 可选加速项：`"use_compile": true`、`"magi2_fullgraph": true` + `"magi2_slot_graph": true`（固定显存槽 CUDA Graph），或 `"taylor_skip_steps": [5, 7, 9, 11]`（可能影响画质）。

### 依赖安装

- **BF16 / FP8**：安装支持 `return_lse=True` 的 `sageattention`（测试版本 2.2）。
- **NVFP4**（测试环境 PyTorch 2.11、CUDA 13.0、Triton 3.6）：
  ```bash
  python -m pip install "flashinfer-python==0.7.8" "nvidia-cutlass-dsl[cu13]==4.8.1" ninja
  ```

### 转换权重并推理

直接从 BF16 权重转换（跑 BF16 可跳过；覆盖已有分片时加 `--overwrite`）：

```bash
src=/path/to/MAGI-2
fp8=/path/to/magi2-5090-fp8
nvfp4=/path/to/magi2-5090-nvfp4
export PYTHONPATH="$PWD:${PYTHONPATH:-}" DTYPE=BF16 PYTORCH_ALLOC_CONF=expandable_segments:True

torchrun --standalone --nproc_per_node=8 -m tools.convert.quant_magi2   --model_path "$src" --output_path "$fp8" --scheme fp8-f16-accum
torchrun --standalone --nproc_per_node=8 -m tools.convert.quant_magi2   --model_path "$src" --output_path "$nvfp4" --scheme fp8-f16-accum --components base --experts nvfp4
ln -s "$(realpath "$fp8/text_encoder")" "$nvfp4/text_encoder"
for path in "$fp8" "$nvfp4"; do
  for component in vae ear_vae; do
    ln -s "$(realpath "$src/$component")" "$path/$component"
  done
done

torchrun --standalone --nproc_per_node=8 -m lightx2v.infer   --model_cls magi2 --task t2av --model_path "$nvfp4"   --config_json configs/magi2/5090/magi2_5090_8gpu_sp8_ep8_nvfp4.json   --prompt "A mountain biker racing down a winding forest trail."   --save_result_path ./magi2-5090.mp4
```

## 常用参数

- **分辨率与帧率**：通过 `--resolution 540p|720p` 和 `--fps 12.5|25` 指定（默认 `720p`、`25 fps`），也可写入配置的 `request_defaults`。显式 `--size 高 宽`（16 的倍数）优先于预设。

| 宽高比 | 540p（宽 × 高） | 720p（宽 × 高） |
| --- | --- | --- |
| 16:9 / 9:16 | 896 × 512 / 512 × 896 | 1280 × 720 / 720 × 1280 |
| 4:3 / 3:4 | 832 × 624 / 624 × 832 | 1120 × 832 / 832 × 1120 |
| 1:1 / 21:9 | 720 × 720 / 1120 × 480 | 960 × 960 / 1472 × 640 |

- **常用配置字段**：
  - `attn_type`：`"flash_attn3"`（默认）、`"sage_attn2"`、`"sage_attn2_triton"`（SM90）或 `"flashinfer_nvfp4"`（5090）；`parallel.seq_p_attn_type` 保持 `"ulysses"`。
  - `pre_post_resident` / `first_block_resident`（默认 `true`）：控制按块卸载时的 GPU 常驻层；`cpu_offload_block_contiguous: true` 可将每个卸载块打包为单次连续 DMA 传输。
  - `vae_dtype`：Wan2.2 VAE 默认 BF16，设为 `"fp32"` 可切回 FP32 解码。
