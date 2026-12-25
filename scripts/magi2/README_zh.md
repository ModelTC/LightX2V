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
- **编译与预热**：配置 JSON 默认同时开启 `"use_compile": true` 与 `"warmup": true`，两者均可在配置中单独设为 `false` 关闭。

### 8 张 RTX 5090（每卡 32 GiB）

- 正式版 MAGI-2 可选用 [TaylorSeer](https://github.com/Shenyi-Z/TaylorSeer) 思路的一阶速度外推。配置顶层加 `"taylor_skip_steps": [6, 9]` 时，16 步 Euler 仍更新 16 次，其中第 6、9 步按视频和音频各自的时间表，用最近两次真实 DiT 输出外推，完整 forward 共 14 次。步号从 1 开始，必须严格递增、最多连续跳两步，并保留前两步和最后一步。省略或设为 `[]` 即关闭。缓存仅在单次请求内有效。外推可能改变画面和运动，切换步数时需重新选择跳步。

[5090 配置](../../configs/magi2/magi2_5090.json) 使用 8 卡 SP8 + EP8，要求支持 SM120 FP8 输入与 FP16 累加的 LightX2V CUDA 扩展。实测环境为 PyTorch 2.11 + CUDA 13.0、Triton 3.6、SageAttention 2.2、Transformers 5.17.0、tokenizers 0.23.3。FP8 权重按块卸载并锁页，8 个进程合计占用约 650 GiB 主机内存，另需预留加载空间。

在仓库根目录运行，设置 `src` 为完整的原始 BF16 权重目录，`fp8` 和 `nvfp4` 为新的输出目录。两个版本各自从 BF16 生成，共用一份 FP8 文本编码器和原始 VAE。旧的 `fp8-sgl` 权重需要重新转换。仅当需要替换现有输出分片时使用 `--overwrite`。

```bash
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

model_path="$fp8"  # or "$nvfp4"
MAGI2_MOE_MAX_H_GB=1 torchrun --standalone --nproc_per_node=8 --numa-binding=node scripts/magi2/benchmark.py \
  --model_cls magi2 --task t2av --model_path "$model_path" \
  --config_json configs/magi2/magi2_5090.json \
  --prompt 'A red sailboat crosses a calm lake at sunset, mountains reflected in the water.' \
  --save_result_path "save_results/$(basename "$model_path").mp4" \
  --warmups 0 --repeats 1 --durations 10 30 --json "save_results/$(basename "$model_path").json" \
  --save-latents "save_results/$(basename "$model_path").pt"
```

- [8 卡 5090 流水配置](../../configs/magi2/magi2_5090_overlap.json) 适用于 NVFP4 路由专家、FlashInfer 和 10 秒 720p 请求。使用上述 `$nvfp4` 权重，设置 `MAGI2_MOE_MAX_H_GB=2`。保留全部 16 次前向。默认配置仍可单独使用。
- [5090 编译配置](../../configs/magi2/magi2_5090_compile.json) 对 Dense 和 MoE 两类 DiT 块分别启用 Inductor 和 `magi2_fullgraph`。用 `TORCH_LOGS=graph_breaks,recompiles` 检查断图与重编译。首次调用包括编译时间，变更输入形状可能触发新图。
- [5090 编译与 CUDA Graph 配置](../../configs/magi2/magi2_5090_compile_graph.json) 通过 `magi2_slot_graph` 为每个固定显存槽单独捕获计算，保留原有权重预取流程。首次使用每个槽时预热，第二次捕获并回放。保持 Inductor 自动捕获关闭以避免嵌套。此配置用于全块卸载、无 LoRA 的 MAGI-2 Dev。每卡输入行数不得超过 `token_chunk_size`，更长序列请用普通编译配置。新序列会重新捕获。
- `parallel.sp_head_chunk=2` 按每批两个本地 Q 头流水执行 Ulysses。每卡需要一个 KV 头，分块必须整除本地 Q 头数。K/V 随首批发送，每层只打包一次。回传时融合反量化、门控和布局转换。设为 0 或省略即可关闭。`nvfp4_attn_waves=3` 将每次处理的查询块数上限设为 SM 数量的三倍，减少量化和注意力启动次数。长视频显存不足时先调回 1。
- 流水配置将本地 MLP 分块设为 32768，`parallel.ep_chunk_size` 设为 3584。开启 `share_moe_input_quant` 时，兼容的共享专家还会融合 SwiGLU7 与 FP8 量化。上述选项会增加临时显存，吞吐收益取决于输入长度。
- 可选的 `nvfp4_attn_scale_divisors` 控制注意力 Q/K/V 每 16 个值的 E4M3 缩放搜索，默认尝试 4 到 7 之间间隔 0.5 的所有除数。例如校准后的 `[4, 6, 6.5]` 只评估三个候选。缩小搜索范围会改变数值。该选项不修改专家权重和激活的全局增益。
- SM120 还可选 `attn_type="flashinfer_nvfp4"`。使用带有 SM120 NVFP4 前向接口的 [FlashInfer](https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/nvfp4_attention_sm120.py)。已在独立 CUDA 13 环境下验证 `flashinfer-python==0.7.8` 和 CUTLASS DSL 4.8.1。该后端和 `sage_attn3` 共用分组查询、NVFP4 量化、尾部掩码和 sink 校正，无需 Sage3 扩展。首次运行需要即时编译。
- `parallel.overlap_ep=true` 时，可设置 `parallel.ep_chunk_size`，让下一块分发、当前块计算和上一块回传重叠。八卡 5090 配合 FP8 通信、8192 行本地 MLP 分块，可先试 2048。省略该项会整块传输。专家算子的临时显存预算 `MAGI2_MOE_MAX_H_GB` 默认为 2 GiB。这两项都会影响峰值显存与速度。设置 `share_moe_input_quant=true` 可让 eager 和编译模式下的 FP8-F16 拆分投影和两路共享专家复用一次输入量化。分支分别量化时也能与通信重叠，复用没有稳定的速度优势，默认关闭。EP 流水和压缩传输仅用于不带 LoRA 的融合路径。
- 不生成音频且不含音频参考的请求会跳过音频 VAE 加载。原版 Wan2.2 视频 VAE 默认使用 BF16。
- 默认生成无声 720p 视频，16 步，25 fps。计时包含编码、去噪、原版 Wan2.2 BF16 VAE 并行解码和 MP4 写盘，排除模型加载。`--durations` 在同一进程依次跑多个时长，给各个输出加时长后缀。上例每个时长测一次，首个请求包含即时编译。在独立测量稳定状态时设置 `--warmups 1 --repeats 3`。没有 numactl 时可去掉 `--numa-binding=node`。
- `fp8-f16-accum` 使用通道权重上限 14 和逐 token 输入上限 7。路由专家将 SwiGLU7 与中间 FP8 量化融合。可选 `--experts nvfp4` 对路由专家使用原生 W4A4、打包 E2M1、每 16 项一组 E4M3 缩放和 1/448 权重全局乘数。两种模式都保留高精度路由、归一化和 mHC。
- `parallel.seq_p_quant_scheme` 和 `parallel.ep_quant_scheme` 分别控制 Ulysses 和专家通信。可选 `fp8`、`fp4`，省略后按原始精度传输。FP4 误差通常更高。`token_chunk_size` 限制前后投影和 MLP 的本地行数，注意力仍覆盖完整有效序列。长序列使用分块并在 eager 模式复用残差存储。
- `offload_resident_blocks` 优先于 `first_block_resident`。预算足够时优先常驻全部多模态层，避免额外的传输缓冲。若要测试原始 BF16 权重，移除四个 DiT 和文本编码器量化配置项及两个通信量化项。主机内存有限时设 `pin_cpu_weights=false`，可用 `pin_expert_down_blocks` 选择均匀分布的部分 MoE 层锁页缓存下投影，每层每卡约 1 GiB。
- 默认使用 `sage_attn2`。要在 SM120 上启用 `sage_attn3`，先安装 SageAttention3，并从包含 CUTLASS 子模块的源码构建专用扩展，设置 `sage_src` 为 SageAttention 源码根目录，`deps` 为扩展输出目录。MAGI-2 的 attention sink 需要正确的 LSE 和尾部掩码。构建脚本仅修改临时副本。

```bash
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH" LIBRARY_PATH="$CUDA_HOME/lib64/stubs:${LIBRARY_PATH:-}"
python scripts/magi2/build_sage3_lse.py "$sage_src/sageattention3_blackwell" "$deps"
export PYTHONPATH="$deps:$PYTHONPATH"
```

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
