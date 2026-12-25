# MAGI-2 与 MAGI-2-preview

[English](README.md) | [简体中文](README_zh.md)

LightX2V 同时支持 **MAGI-2 正式版**（`--model_cls magi2`）和历史 **MAGI-2-preview**（`--model_cls magi2-preview`）。

## MAGI-2 正式版（`--model_cls magi2`）

### 权重目录

按官方目录结构下载到同一目录（也可在配置 JSON 中通过 `base_ckpt`、`turbo_vae_ckpt`、`text_encoder_ckpt`、`video_vae_ckpt`、`audio_vae_ckpt`、`audio_latent_stats_path` 分别指定）：

```bash
hf download sand-ai/MAGI-2 --local-dir /path/to/MAGI-2
hf download Qwen/Qwen3.5-27B --local-dir /path/to/MAGI-2/text_encoder
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir /path/to/MAGI-2/vae
hf download earlab/EAR_VAE pretrained_weight/ear_vae_44k.pyt --local-dir /path/to/MAGI-2/ear_vae
```

### 精度、并行与 Offload 说明

- **计算精度**：要求 `DTYPE=BF16`（`scripts/base/base.sh` 默认值）。敏感投影、RMSNorm、mHC 系数与 MoE Router 内部固定保持 FP32，无需额外设置 `SENSITIVE_LAYER_DTYPE`。
- MAGI-2 的原版 Wan2.2 VAE 默认使用 BF16 编码和解码。要复现之前的 FP32 解码结果，在配置顶层设置 `"vae_dtype": "fp32"`。这个开关不影响 TurboVAE、音频 VAE 或 MAGI-2-preview。
- **DiT 注意力后端** 在 BF16 或 FP8 配置的顶层设置 `attn_type`，默认值为 `"flash_attn3"`。如需使用 SageAttention2，将其改成 `"attn_type": "sage_attn2"`，并安装支持 `return_lse=True` 的 `sageattention`。LightX2V 使用 `apply_with_lse` 返回的 LSE 修正输出，以保留 MAGI-2 的 Attention Sink。`attn_type` 仅影响正式版 DiT，Qwen、VAE 和 Preview 的注意力实现保持不变。序列并行配置 `parallel.seq_p_attn_type` 保持为 `"ulysses"`。
- **并行策略**
  - MAGI-2 正式版不使用 CFG（`parallel.cfg_p_size=1`）。8 卡配置采用 Ulysses 序列并行（`parallel.seq_p_size=8`）与 Multi-Head MoE 专家并行（`parallel.ep_size=8`）。Turbo-VAED 解码默认按时间窗 8 卡并行（`vae_decode_parallel=true`）。
  - 正式版与 Preview 的 `ep_size` 和 `overlap_ep` 都放在 `parallel` 字典中。`ep_size` 默认等于 `seq_p_size`，`overlap_ep` 默认开启，允许 EP 通信与计算重叠。
- **Offload 与常驻策略**：
  - **8×80GB H100** 使用[块级卸载配置](../../configs/magi2/magi2_8gpu_sp8_ep8_offload.json)，默认将 Pre、Post 和第 0 层常驻 GPU，从锁页主机内存异步预取第 1 至 39 层。Qwen3.5-27B 和各 VAE 按阶段卸载。
    - 在 `cpu_offload=true` 且 `offload_granularity="block"` 时，`pre_post_resident` 同时控制 Pre 和 Post，`first_block_resident` 独立控制第 0 层。两个开关都默认为 `true`。都设为 `false` 时，Pre、Post 和全部 40 层都按需加载。
    - 自定义配置请用这两个布尔开关替换旧的常驻显存预算。
  - **8×240GB 显卡**（[magi2_8gpu_sp8_ep8.json](../../configs/magi2/magi2_8gpu_sp8_ep8.json)）：DiT 全常驻（`"cpu_offload": false`），VAE 常驻（`"vae_cpu_offload": false`）。
  - **连续内存块 Offload**：默认关闭（`"cpu_offload_block_contiguous": false`），按张量异步拷贝。如需单次 DMA 整块异步传输，可在配置 JSON 中配合 `"cpu_offload": true` 与 `"offload_granularity": "block"` 设置 `"cpu_offload_block_contiguous": true`。
- **编译与预热**：H100 和全常驻配置默认同时开启 `"use_compile": true` 与 `"warmup": true`，两者均可在配置中单独设为 `false` 关闭。

### 8 张 RTX 5090（每卡 32 GiB）

| 配置 | DiT 路由专家 | 注意力 | SP / EP 通信 |
|---|---|---|---|
| [BF16](../../configs/magi2/magi2_5090_bf16.json) | BF16 | SageAttention 2 | BF16 |
| [FP8](../../configs/magi2/magi2_5090_fp8.json) | FP8，FP16 累加 | SageAttention 2 | FP8 |
| [NVFP4](../../configs/magi2/magi2_5090_nvfp4.json) | NVFP4 W4A4 | FlashInfer NVFP4 | FP8 |

三套配置都使用 SP8、EP8、按块卸载和 Wan BF16 并行解码，默认生成 10 秒静音视频，16 步。EP 通信与计算默认重叠。NVFP4 配置每次流水处理两个本地 Q 头。两套量化配置的稠密投影和文本编码器使用 FP8 输入、FP16 累加，要求 LightX2V CUDA 扩展支持 SM120。FP8 权重锁页约需 650 GiB 主机内存，加载还需额外空间。

#### 安装 FlashInfer NVFP4

在已装好 LightX2V 的独立环境中，从仓库根目录执行。下列版本用于 RTX 5090、PyTorch 2.11、CUDA 13.0 和 Triton 3.6。用 `nvcc --version` 确认 CUDA Toolkit 可用，首次运行会即时编译，需可写的缓存目录。可参考 [FlashInfer 安装说明](https://docs.flashinfer.ai/installation.html)。仅运行前两套配置时，安装支持 `return_lse` 的 SageAttention 2（测试版本 2.2），可跳过下列步骤。

```bash
python -m pip install "flashinfer-python==0.7.8" "nvidia-cutlass-dsl[cu13]==4.8.1" ninja
python - <<'PYTHON'
import torch
from flashinfer import nvfp4_attention_sm120_fwd
from lightx2v.common.ops.mm.fp8_f16_accum import fp8_f16_accum_mm_unavailable_reason

assert torch.cuda.get_device_capability() == (12, 0)
reason = fp8_f16_accum_mm_unavailable_reason()
if reason:
    raise RuntimeError(reason)
print(torch.__version__, torch.version.cuda, nvfp4_attention_sm120_fwd.__name__)
PYTHON
```

#### 转换权重并推理

在仓库根目录运行，设置 `src` 为完整的原始 BF16 权重目录，`fp8` 和 `nvfp4` 为新的输出目录。两个版本各自从 BF16 生成，共用一份 FP8 文本编码器和原始 VAE。旧的 `fp8-sgl` 权重需要重新转换。仅当需要替换现有输出分片时使用 `--overwrite`。

```bash
src=/path/to/MAGI-2-Dev
fp8=/path/to/magi2-fp8
nvfp4=/path/to/magi2-nvfp4
export PYTHONPATH="$PWD:${PYTHONPATH:-}" DTYPE=BF16 PYTORCH_ALLOC_CONF=expandable_segments:True
torchrun --standalone --nproc_per_node=8 -m tools.convert.quant_magi2 \
  --model_path "$src" --output_path "$fp8" --scheme fp8-f16-accum
torchrun --standalone --nproc_per_node=8 -m tools.convert.quant_magi2 \
  --model_path "$src" --output_path "$nvfp4" --scheme fp8-f16-accum --components base --experts nvfp4
ln -s "$(realpath "$fp8/text_encoder")" "$nvfp4/text_encoder"
for path in "$fp8" "$nvfp4"; do
  for component in vae ear_vae; do
    ln -s "$(realpath "$src/$component")" "$path/$component"
  done
done

model_path="$nvfp4"
torchrun --standalone --nproc_per_node=8 -m lightx2v.infer \
  --model_cls magi2 --task t2av --model_path "$model_path" \
  --config_json configs/magi2/magi2_5090_nvfp4.json \
  --prompt "A mountain biker racing down a winding forest trail." \
  --save_result_path ./magi2-5090.mp4
```

切换配置时同步修改 `model_path` 和 `--config_json`。BF16 直接用原始权重，已转换好的目录可跳过转换。NVFP4 注意力固定使用 3 个 wave。5090 默认每块 32768 行，兼容的 FP8 投影共用一次输入量化。默认关闭预热、编译和缓存。需要时在顶层加 `"taylor_skip_steps": [5, 7, 9, 11]` 启用一阶外推（可能影响画质），或设置 `"use_compile": true` 启用编译。使用固定显存槽的 CUDA Graph 还需 `"magi2_fullgraph": true` 和 `"magi2_slot_graph": true`，每卡输入须能装入一个分块。

### MAGI-2 FP8（8 × H100）

在仓库根目录安装 NVIDIA Triton 算子，然后用已有的 FP8 权重运行推理。配置沿用 SP8、EP8、按块卸载和 16 步采样。

```bash
python -m pip install -e lightx2v_kernel/nvidia/triton
DTYPE=BF16 torchrun --standalone --nproc_per_node=8 -m lightx2v.infer \
  --model_cls magi2 --task t2av --model_path /data/models/magi2-fp8 \
  --config_json configs/magi2/magi2_8gpu_sp8_ep8_fp8_offload.json \
  --prompt "Waves wash over a rocky beach at dawn." --save_result_path ./magi2-fp8.mp4
```

从原版权重转换时，使用独立的空输出目录，在仓库根目录运行下面两条命令。第一条命令可改用单进程 Python。仅在同一批转换中断后使用 `--resume` 跳过已完成的分片。

```bash
src=/path/to/MAGI-2-Dev
dst=/path/to/new-magi2-fp8
torchrun --standalone --nproc_per_node=8 tools/convert/quant_magi2.py --model_path "$src" --output_path "$dst"
python tools/convert/quant_magi2_vae.py --model_path "$src" --output_path "$dst"
```

- [FP8 配置](../../configs/magi2/magi2_8gpu_sp8_ep8_fp8_offload.json) 使用 `fp8-triton`，需要支持 Gluon 的 Triton。保留 `DTYPE=BF16`。旧配置及 DiT 和 Qwen 权重索引中的 `fp8-sgl` 会自动映射到 `fp8-triton`。
- DiT、Qwen 和 εar-VAE 的量化线性层使用每输出通道 E4M3 权重和逐 token 动态量化。路由专家使用 Triton 量化输入和 MAGI-2 的 Gluon/Triton FP8 分组矩阵乘。路由器、mHC 和归一化保留高精度。
- 三个 VAE 的主要卷积权重以 FP8 保存。H100 上加载时一次性反量化，Turbo 和 Wan 默认使用 BF16 卷积，εar 使用 FP32 卷积。该格式供 LightX2V 的正式版 MAGI-2 加载器使用。

### 命令行推理

修改脚本中的 `lightx2v_path` 和 `model_path` 后运行：

| 任务 | 脚本 | 8×80GB H100 配置（混合 Block Offload） | 8×240GB 全常驻配置 |
| --- | --- | --- | --- |
| 文生音视频（`t2av`） | [run_magi2_t2av_8gpu.sh](run_magi2_t2av_8gpu.sh) | [magi2_8gpu_sp8_ep8_offload.json](../../configs/magi2/magi2_8gpu_sp8_ep8_offload.json) | [magi2_8gpu_sp8_ep8.json](../../configs/magi2/magi2_8gpu_sp8_ep8.json) |
| 首帧图生音视频（`i2av`） | [run_magi2_i2av_8gpu.sh](run_magi2_i2av_8gpu.sh) | [magi2_8gpu_sp8_ep8_offload.json](../../configs/magi2/magi2_8gpu_sp8_ep8_offload.json) | [magi2_8gpu_sp8_ep8.json](../../configs/magi2/magi2_8gpu_sp8_ep8.json) |
| 多模态参考（图/视/音） | [run_magi2_ref_8gpu.sh](run_magi2_ref_8gpu.sh) | [magi2_8gpu_sp8_ep8_offload.json](../../configs/magi2/magi2_8gpu_sp8_ep8_offload.json) | [magi2_8gpu_sp8_ep8.json](../../configs/magi2/magi2_8gpu_sp8_ep8.json) |

```bash
bash scripts/magi2/run_magi2_t2av_8gpu.sh
bash scripts/magi2/run_magi2_i2av_8gpu.sh
bash scripts/magi2/run_magi2_ref_8gpu.sh
```

### HTTP 服务

启动 8 卡服务并在仓库根目录提交请求：

```bash
bash scripts/magi2/server/start_server_8gpu.sh
python scripts/magi2/server/post_magi2_t2av.py
python scripts/magi2/server/post_magi2_i2av.py
```

服务端返回 `task_id` 并将生成的 `.mp4` 写入 `save_result_path`，可通过 `GET /v1/tasks/{task_id}/status` 查询状态及 `GET /v1/tasks/{task_id}/result` 获取结果文件。

## MAGI-2-preview（`--model_cls magi2-preview`）

历史两阶段 Preview + Refiner 在 8 卡下采用 `CFG=2 × SP=4 × EP=4` 并行（[magi2_preview_8gpu_cfg2_sp4_ep4.json](../../configs/magi2/magi2_preview_8gpu_cfg2_sp4_ep4.json)）：

- 命令行：[run_magi2_preview_t2av_8gpu.sh](run_magi2_preview_t2av_8gpu.sh)、[run_magi2_preview_i2av_8gpu.sh](run_magi2_preview_i2av_8gpu.sh)
- HTTP 服务：[start_server_preview_8gpu.sh](server/start_server_preview_8gpu.sh)、[post_t2av.py](server/post_t2av.py)、[post_i2av.py](server/post_i2av.py)
