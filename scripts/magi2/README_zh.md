# MAGI-2

[English](README.md) | [简体中文](README_zh.md)

以下命令在仓库根目录执行。8 卡 NVIDIA 预设需要 PyTorch 2.11+ 和 Triton 3.6+，已验证 Transformers 5.17.0 和 5.27.1。16 卡 MetaX 环境见下方 C500 说明。

## 下载权重

```bash
src=/path/to/MAGI-2
hf download sand-ai/MAGI-2 --local-dir "$src"
hf download Qwen/Qwen3.5-27B --local-dir "$src/text_encoder"
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir "$src/vae"
hf download earlab/EAR_VAE pretrained_weight/ear_vae_44k.pyt --local-dir "$src/ear_vae"
```

## 启动推理

以下脚本适用于 8 卡 NVIDIA 环境。在启动脚本中将 `lightx2v_path` 设为仓库根目录，`model_path` 设为权重目录，然后运行对应命令。默认使用 H100 BF16 配置。

```bash
bash scripts/magi2/run_magi2_t2av_8gpu.sh      # 文生音视频
bash scripts/magi2/run_magi2_i2av_8gpu.sh      # 首帧图生音视频
bash scripts/magi2/run_magi2_ref_8gpu.sh       # 多模态参考
bash scripts/magi2/server/start_server_8gpu.sh # HTTP 服务
```

启动 HTTP 服务后，可在另一终端运行[文生音视频](server/post_magi2_t2av.py)或[图生音视频](server/post_magi2_i2av.py)示例。

## 选择配置

将脚本中的 `--config_json` 改为与显卡和权重匹配的配置。用 `--seconds` 设置时长，`--resolution` 选择 540p 或 720p，`--fps` 选择 12.5 或 25。

| GPU | 配置 |
| --- | --- |
| H100 80 GB | [BF16](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_offload.json) · [FP8](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_fp8_offload.json) · [FP8 + Sage2](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_fp8_sage_attn2_triton.json) · [FP8 + 稀疏 Sage2](../../configs/magi2/h100/magi2_h100_8gpu_sp8_ep8_fp8_sage_attn2_sparse.json) |
| RTX 5090 32 GB | [BF16](../../configs/magi2/5090/magi2_5090_8gpu_sp8_ep8_bf16.json) · [FP8](../../configs/magi2/5090/magi2_5090_8gpu_sp8_ep8_fp8.json) · [NVFP4](../../configs/magi2/5090/magi2_5090_8gpu_sp8_ep8_nvfp4.json) |
| 单卡 240 GB | [BF16 全常驻](../../configs/magi2/magi2_8gpu_sp8_ep8.json) |
| Moore Threads S5000 | [BF16 卸载](../../configs/magi2/platforms/musa_s5000/magi2_8gpu_sp8_ep8_musa_offload.json) · [FP8](../../configs/magi2/platforms/musa_s5000/magi2_8gpu_sp8_ep8_musa_fp8.json) · [FP8 卸载](../../configs/magi2/platforms/musa_s5000/magi2_8gpu_sp8_ep8_musa_fp8_offload.json) |
| 海光 BW1000 | [8 卡 BF16](../../configs/magi2/platforms/hygon_bw1000/magi2_bw1000_8gpu_sp8_ep8_bf16.json) · [8 卡常驻服务](../../configs/magi2/platforms/hygon_bw1000/magi2_bw1000_8gpu_resident.json) · [16 卡常驻服务](../../configs/magi2/platforms/hygon_bw1000/magi2_bw1000_16gpu_resident.json) |
| MetaX C500 64 GiB × 16 | [BF16](../../configs/magi2/platforms/metax_c500/magi2_c500_16gpu_sp16_ep16_offload.json) |
| 寒武纪 MLU590 × 8 | [BF16 卸载](../../configs/magi2/platforms/mlu590/magi2_8gpu.json) |
| 壁仞 BR166M | [540p · 12.5 fps](../../configs/magi2/platforms/biren_br166m/magi2_biren_8gpu_sp8_ep8_540p_12p5hz.json) · [720p · 25 fps](../../configs/magi2/platforms/biren_br166m/magi2_biren_8gpu_sp8_ep8_720p_25hz.json) |

BR166M 使用 `PLATFORM=biren_supa`，需安装 `torch_br` 和 `lightx2v-patch-biren`。加载原始 BF16 权重时，仅对路由专家做 W8A16 量化。请移除脚本中的 `--seconds`、`--resolution` 和 `--fps`，以使用预设的 5 秒时长、分辨率和帧率。

S5000 使用 `PLATFORM=musa`，将 `model_path` 指向模型根目录。FP8 预设要求 `base/` 和 `text_encoder/` 都已离线量化为 E4M3，每个输出通道对应一个 FP32 缩放因子。索引支持 `fp8-sgl` 和 `fp8-triton`。推理时，线性层和 MoE 逐 token 动态量化激活值，注意力使用 BF16。

BW1000 将 `MODEL_PATH` 设为模型根目录后，可运行 [8 卡推理](run_magi2_t2av_hygon_8gpu.sh)或[常驻服务](server/start_hygon_resident.sh)。使用 16 卡时，两台机器都需设置 `NNODES=2` 和主节点地址 `MASTER_ADDR`，并分别将 `NODE_RANK` 设为 0 和 1。

MLU590 使用单机 8 卡、SP8 和 EP8。安装寒武纪版 PyTorch 和 `torch_mlu_ops` 后，设置 `MAGI2_MODEL_PATH` 为模型根目录，运行 [8 卡推理脚本](../platforms/mlu/run_magi2_8card.sh)。配置中的 `flash_attn3` 与 MUSA 使用相同的入口，在 MLU 上调用 `torch_mlu_ops` 的 FlashAttention。

稠密 Sage2 需要支持 `return_lse=True` 的 `sageattention`。稀疏 Sage2 默认 `sage2_sparsity=0.8`，可能影响生成质量。

## 量化权重

准备 FP8 或 NVFP4 权重时，请参考[量化 Skill](../../tools/convert/quantize/SKILL.md#other-models-and-backends)。

## 16 × MetaX C500（64 GiB）

[单机 BF16 配置](../../configs/magi2/platforms/metax_c500/magi2_c500_16gpu_sp16_ep16_offload.json)默认生成 10 秒 720p 音视频，使用 16 步 Euler 和并行 Turbo VAE 解码。请在仓库根目录运行，按上文准备完整权重。

- 本配置已在 MetaX 版 PyTorch 2.10 和 Transformers 5.17.0 上验证。还需要 FlashAttention 2.6.3（需返回 LSE）、`mcoplib` 和 `mctlassEx`。选择与 MACA 和 PyTorch 兼容的版本。音视频读写需要 PyAV、FFmpeg、OpenCV、Pillow 和 pillow-heif。
- 按高速互连域排列可见设备。SP16 将进程 0–7 和 8–15 分为两组，各自做 8 路 Ulysses，同列进程交换 KV。`parallel.ep_use_attn_mesh` 让 EP16 复用这张通信网格，每个进程负责一个 MoE 头。
- 22 层常驻，每层的 BF16 稠密投影在 8 卡组内分片。其余 18 层使用锁页内存预取，整机仅这部分权重就需要约 630 GiB。请为加载、编码器和运行时预留额外内存，并允许锁页。
- `MAGI2_MOE_MAX_H_GB` 控制每卡本地 MoE 每块的 Gate/Up 中间张量大小。MetaX 默认使用 0.5 GiB（8,192 个 token），设为 `0.25` 可降到 4,096 个 token。该预算只覆盖这个张量，独立于 EP 通信分块。
- 本配置开启 DiT 编译和逐层同步，单独关闭 Turbo VAE 编译。请保持权重和通信未量化，关闭 EP 分块、slot graph 与 LoRA。

```bash
export PLATFORM=metax_cuda DTYPE=BF16
export TORCHINDUCTOR_COMPILE_THREADS=1
torchrun --standalone --nproc_per_node=16 -m lightx2v.infer \
  --model_cls magi2 --task t2av --model_path "$src" \
  --config_json configs/magi2/platforms/metax_c500/magi2_c500_16gpu_sp16_ep16_offload.json \
  --prompt "A red sailboat crosses an alpine lake. Soft wind and rippling water." \
  --seconds 10 --aspect_ratio 16:9 --seed 42 \
  --save_result_path ./magi2-c500.mp4
```

测试 5–30 秒文生音视频和 10 秒多模态参考时，服务使用 18 层常驻，给长序列留出显存。下面用 `jq` 生成配置副本，仅修改 `offload_resident_blocks`。其余 22 层约需 770 GiB 锁页主机内存。启动服务后，通过 [T2AV 客户端](server/post_magi2_t2av.py) 提交请求。参考生成沿用 `task="t2av"`，在请求中按顺序添加 `reference_groups`，每组指定一个 `image_path` 或 `video_path`。请使用服务进程可读的路径。

```bash
jq '.offload_resident_blocks = 18' configs/magi2/platforms/metax_c500/magi2_c500_16gpu_sp16_ep16_offload.json > ./c500-service.json
PLATFORM=metax_cuda DTYPE=BF16 TORCHINDUCTOR_COMPILE_THREADS=1 \
  torchrun --standalone --nproc_per_node=16 -m lightx2v.server \
  --model_cls magi2 --model_path "$src" \
  --config_json ./c500-service.json --host 127.0.0.1 --port 8000
```

在安装 PyTorch 的 CPU 环境中运行 `python -m unittest discover -s tests/magi2` 检查分片和通信顺序。设置 `PLATFORM=metax_cuda DTYPE=BF16` 后，同一命令还会在单卡上检查配置加载、FA2、MoE 和 GELU，无需下载权重。
