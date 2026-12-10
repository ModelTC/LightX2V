# LightX2V 中的 MAGI-2-preview 推理指南

LightX2V 原生支持 `sand-ai/MAGI-2-preview` 音视频联合生成模型（支持 `t2av` 文生音视频与 `i2av` 图文生音视频），涵盖 **两阶段 1080p**（`1920x1088`，249 帧 @ 25 fps）和 **Preview 预览**（`896x512`，125 帧 @ 12.5 fps）两种模式。

## 模型目录结构

从 Hugging Face 下载官方权重到本地目录：

```bash
hf download sand-ai/MAGI-2-preview --local-dir /path/to/sand-ai/MAGI-2-preview
```

目录应包含以下子目录：
- `preview/` — 40 层多头 MoE + 4 流 mHC Preview DiT（`12` 个 MoE head × `256` experts）
- `refiner/` — 30 层稠密 GQA + 3D 块窗口 Refiner DiT
- `text_encoder/` — Qwen3.5-27B 文本编码器（仅在 Rank 0 流式运行）
- `vae/Wan2.2_VAE.pth` — Wan2.2 48 通道 VAE（用于 TI2V 首帧条件编码及非 TurboVAE 回退解码）
- `turbo_vae/` — 蒸馏 3D 因果 TurboVAE 解码器
- `stable-audio-open-1.0/` — Oobleck 音频解码器（`44.1 kHz` 立体声）

## 并行与显存配置

配置文件位于 `configs/magi2/`：

| 配置文件 | 卡数 | 并行拓扑 | Offload 策略 | 说明 |
| --- | --- | --- | --- | --- |
| `magi2_8gpu_sp8_ep4_compile.json` | 8 | `SP=8 × EP=4` | `stage_offload=true`（`35 GB` 常驻） | **8 卡 1080p 两阶段默认推荐配置**（`magi2_batched_cfg=true`、`use_compile=true`、`warmup=true`） |
| `magi2_8gpu_preview_sp8_ep4_compile.json` | 8 | `SP=8 × EP=4` | 常驻显存 | **8 卡 Preview `896x512` 默认推荐配置**（不加载 Refiner 权重） |
| `magi2_8gpu_sp8_ep4.json` | 8 | `SP=8 × EP=4` | `stage_offload=true`（`35 GB` 常驻） | 8 卡 1080p Eager 对比配置（`use_compile=false`、`warmup=false`） |
| `magi2_4gpu_sp4_ep4.json` | 4 | `SP=4 × EP=4` | `stage_offload=true` | 4 卡 1080p 两阶段推理 |
| `magi2_1gpu_block_offload.json` | 1 | 单卡 | 块级异步 Offload | 基于双类型 `EventSlotWeightAsyncStreamManager` 的单卡推理 |

在 80 GB 显存上运行 1080p 两阶段推理时，建议设置 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。若要关闭 CFG（每步仅单次前向），在配置中设置 `"enable_cfg": false` 或将请求参数中的 guidance scale 设为 `1.0` 即可。

## 性能对比基准（8× NVIDIA H100 80GB HBM3）

同一台 8× NVIDIA H100 80GB 实测（均设置 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`），稳态预热后评测，固定 T2AV 提示词 `"A cellist tunes up alone in a wood-panelled rehearsal room at dusk, then draws one long low note; dust turns in the last of the window light and the room's natural reverb settles around the sound."`，`seed=1101`，`generate_audio=true`。

### 模式 A — 两阶段 1080p（`1920x1088`，249 帧 @ 25 fps + 44.1 kHz 立体声音频，100 Preview + 5 Refiner 步）

| 阶段 / 指标 | LightX2V 开 CFG（`SP=8 × EP=4`，compile） | SGLang 开 CFG（`SP=8 × EP=4`，eager，`resident=0.5`） | LightX2V 关 CFG（`SP=8 × EP=4`，compile） | SGLang 关 CFG（`SP=8 × EP=4`，eager，`resident=0.5`） |
| --- | --- | --- | --- | --- |
| 文本编码（`Qwen3.5`） | **0.93 s** | 5.29 s | **0.98 s** | 9.52 s |
| Stage 1 Preview 去噪（100 步） | **112.13 s** | 259.56 s | **56.80 s** | 124.58 s |
| 阶段切换 / 权重交接 | 3.18 s | 0.02 s（逐层流式卸载） | 2.83 s | 0.02 s（逐层流式卸载） |
| Stage 2 Refiner 去噪（5 步） | **23.37 s** | 33.40 s | **12.71 s** | 17.24 s |
| 视频 + 音频解码 | **2.60 s**（`2.56 s` + `0.04 s`） | 12.96 s | **2.57 s**（`2.52 s` + `0.05 s`） | 12.89 s |
| 封装 / 保存耗时 | 1.78 s | — | 2.31 s | — |
| **生成 / 端到端总耗时** | **142.21 s** 生成（**143.99 s** 含封装） | 326.32 s 端到端 | **75.89 s** 生成（**78.20 s** 含封装） | 186.19 s 端到端 |
| **相对 SGLang 加速比** | **2.27× 更快** | 1.00× | **2.38× 更快** | 1.00× |
| 峰值显存 | 71.45 GiB（allocated） | **49.32 GiB**（`50504 MiB` reserved） | 67.11 GiB（allocated） | **49.16 GiB**（`50342 MiB` reserved） |

### 模式 B — 仅 Preview 模式（`896x512`，125 帧 @ 12.5 fps + 44.1 kHz 立体声音频，100 步）

| 阶段 / 指标 | LightX2V 开 CFG（`SP=8 × EP=4`，compile） | SGLang 开 CFG（`SP=8 × EP=4`，eager，`vae_cpu_offload=true`） | LightX2V 关 CFG（`SP=8 × EP=4`，compile） | SGLang 关 CFG（`SP=8 × EP=4`，eager，`vae_cpu_offload=true`） |
| --- | --- | --- | --- | --- |
| 文本编码（`Qwen3.5`） | 1.16 s | **0.89 s** | **0.89 s** | 0.92 s |
| Stage 1 Preview 去噪（100 步） | **111.96 s** | 166.58 s | **56.87 s** | 83.12 s |
| 视频 + 音频解码 | 5.38 s（`5.32 s` + `0.06 s`） | **2.73 s** | **0.32 s**（`0.27 s` + `0.05 s`） | 2.95 s |
| 封装 / 保存耗时 | 0.52 s | 0.52 s | 0.65 s | — |
| **生成 / 端到端总耗时** | **118.50 s** 生成（**119.02 s** 含封装） | 170.72 s 端到端 | **58.07 s** 生成（**58.73 s** 含封装） | 87.53 s 端到端 |
| **相对 SGLang 加速比** | **1.43× 更快** | 1.00× | **1.49× 更快** | 1.00× |
| 峰值显存 | 72.98 GiB（allocated） | **71.73 GiB**（`73454 MiB` reserved） | **71.45 GiB**（allocated） | 71.50 GiB（`73212 MiB` reserved） |

> 注：在 80 GB H100 上，SGLang 8 卡仅 Preview 模式若不开启 `vae_cpu_offload=true`（默认 `performance_mode="speed"`），第 2 个请求会在 `Magi2DecodingStage` 触发 CUDA OOM，因此 SGLang 模式 B 对比组开启了 `vae_cpu_offload=true`。按 SGLang MAGI-2 官方文档，8 卡采用 eager 模式（`enable_torch_compile=False`）。

## 快速开始（CLI）

运行前请先修改脚本顶部的 `lightx2v_path` 与 `model_path`：

```bash
# 8 卡 1080p T2AV（SP=8 × EP=4，默认编译优化）
bash scripts/magi2/run_magi2_t2av_8gpu.sh

# 8 卡 1080p TI2V (i2av)
bash scripts/magi2/run_magi2_i2av_8gpu.sh

# 8 卡 Preview 模式 (896x512，默认编译优化)
bash scripts/magi2/run_magi2_preview_8gpu.sh

# 单卡 CPU Block Offload
bash scripts/magi2/run_magi2_1gpu_offload.sh
```

## HTTP 服务

修改 `scripts/magi2/server/start_server_8gpu.sh` 顶部的 `lightx2v_path` 与 `model_path` 后，启动 8 卡服务端（通过 `magi2_8gpu_sp8_ep4_compile.json` 默认开启 `torch.compile` 与启动 `warmup`）：

```bash
bash scripts/magi2/server/start_server_8gpu.sh
```

提交 `t2av` 或 `i2av` 请求：

```bash
python scripts/magi2/server/post_t2av.py --output ./magi2_t2av.mp4
python scripts/magi2/server/post_i2av.py --image assets/inputs/imgs/img_0.jpg --output ./magi2_i2av.mp4
```

## 核心特性

- **高性能定制算子与 Gluon MoE**：Hopper SM90 Gluon Ping-Pong 上投影 + SwiGLU7 融合 MoE 算子、Triton 路由与 BF16×3 切分门控、BF16 Tensor Core 融合 mHC + PreNorm、融合 Sinkhorn + 输出混合、零拷贝 strided QK-Norm/RoPE/Ulysses 打包、`flash_attn` v3 Sink 注意力、`MagiAttention` 块窗口注意力、`B=2` Batched CFG 以及与共享专家通信计算重叠的 EP All-to-All。
- **阶段级与块级异步 Offload**：8 卡 80 GB 上采用低开销整块 pinned CPU 阶段切换，单卡采用双类型（dense/MoE）2-slot 异步块级预取。
- **Rank 0 Qwen3.5 编码与广播**：仅在 Rank 0 上按块流式执行 27B 文本编码并在结束后完全释放显存缓存。
- **多卡并行 TurboVAE 解码**：将独立时间窗口分配给各卡并行解码并在 GPU 上直接完成 `uint8` 量化，通过 `batch_isend_irecv` 汇聚至 Rank 0 复用 pinned 缓冲并精确封装（`25` / `12.5` fps 及 `44.1 kHz` 立体声 AAC）。
