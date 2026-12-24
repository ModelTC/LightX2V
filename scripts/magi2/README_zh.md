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
- **编译与预热**：配置 JSON 默认同时开启 `"use_compile": true` 与 `"warmup": true`，两者均可在配置中单独设为 `false` 关闭。

### MAGI-2 FP8（8 × H100）

已有 FP8 目录时，直接运行以下命令。配置沿用 SP8、EP8、按块卸载和 16 步采样。`VIDEO_SECONDS`、`INFER_STEPS`、`PROMPT` 和 `SAVE_PATH` 仅覆盖本次请求。

```bash
MODEL_PATH=/data/models/magi2-fp8 bash scripts/magi2/run_magi2_t2av_8gpu_fp8.sh
```

从原版权重转换时，使用独立的空输出目录，在仓库根目录运行下面两条命令。第一条命令可改用单进程 Python。仅在同一批转换中断后使用 `--resume` 跳过已完成的分片。

```bash
src=/path/to/MAGI-2-Dev
dst=/path/to/new-magi2-fp8
torchrun --standalone --nproc_per_node=8 tools/convert/quant_magi2.py --model_path "$src" --output_path "$dst"
python tools/convert/quant_magi2_vae.py --model_path "$src" --output_path "$dst"
```

- [FP8 配置](../../configs/magi2/magi2_8gpu_sp8_ep8_fp8_offload.json) 使用 `fp8-sgl`，需要兼容的 `sgl_kernel` 和支持 Gluon 的 Triton。保留 `DTYPE=BF16`。加载器会读取 DiT 和 Qwen 索引中的量化标记。
- DiT、Qwen 和 εar-VAE 的量化线性层使用每输出通道 E4M3 权重和逐 token 动态量化。路由专家使用 SGL 量化输入和 MAGI-2 的 Gluon/Triton FP8 分组矩阵乘。路由器、mHC 和归一化保留高精度。
- 三个 VAE 的主要卷积权重以 FP8 保存。H100 上加载时一次性反量化，Turbo 以 BF16 卷积，Wan 和 εar 以 FP32 卷积。该格式供 LightX2V 的正式版 MAGI-2 加载器使用。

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
