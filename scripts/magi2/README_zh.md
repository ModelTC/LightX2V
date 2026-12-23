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
