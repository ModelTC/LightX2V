# Wan 2.1 共享 CPU block offload 使用指南

[English](README.md) | 简体中文

启动脚本：`run_wan_block_shared_offload.sh`。
配置文件：`configs/offload/block/wan_block_shared.json`。
默认运行 **I2V、NUMA 共享、8 卡、Ulysses SP8**。

直接修改脚本中的路径、显卡和推理参数，共享范围和并行设置修改 JSON。脚本固定设置参数，不自动推算卡数，也不转发 `bash 脚本.sh` 后追加的参数。`TASK`、`CONFIG_JSON`、`SHARED_CPU_WEIGHT_SCOPE`、`WAN_*` 环境变量不能覆盖此脚本的设置。若要在不修改脚本的情况下调整命令行参数，可直接运行完整的 `python -m torch.distributed.run ... -m lightx2v.infer ...` 命令。

## 准备与启动

如果需要**所有推理进程退出后再启动，仍然不读大权重文件**，使用下面的独立 CPU 权重服务，而不是本页的作业内 FP8 共享配置。

### 跨重启复用：Wan2.1 T2V

在仓库根目录激活 LightX2V 环境。终端 A 运行 [preload_wan21_t2v.sh](../../preload_wan21_t2v.sh)，脚本默认从 `/data/phd/hf_models` 找模型，并使用仓库里的匹配配置。

```bash
bash scripts/wan/preload_wan21_t2v.sh
```

自定义部署时，修改脚本顶部的 `model_path` 和 `config_json`。store 名取自推理配置的 `cpu_weight_store`。

保持终端 A 运行。在终端 B 用相同的模型和配置启动推理，可重复执行。推理可以早于 preload 启动或完成，worker 每秒重试连接同名服务，最多等待 20 分钟。到期仍未连上会报超时错误。结束后在终端 A 按 Ctrl-C。

```bash
MODEL=/data/phd/hf_models/Wan2.1-T2V-1.3B
DTYPE=BF16 SENSITIVE_LAYER_DTYPE=None python -m lightx2v.infer \
  --model_cls wan2.1 --task t2v --model_path "$MODEL" \
  --config_json configs/offload/block/wan_t2v_1_3b_store.json \
  --prompt "A cat walking in a garden" --seed 42 --save_result_path /tmp/wan21.mp4
```

- 默认配置在单卡上运行 2 步、5 帧。要让八卡共同运行一个 SP4 × CFG2 的 Wan 任务，preload 和推理使用同一份 store 配置，将 `parallel` 设为 `{"seq_p_size": 4, "seq_p_attn_type": "ulysses", "cfg_p_size": 2}`，开启 `enable_cfg`，并将引导系数设为大于 1。用 `torchrun --standalone --nproc_per_node=8 -m lightx2v.infer` 启动上面的推理命令。每个 rank 挂接本机的权重服务。多卡并行时保持 `cpu_offload_block_contiguous` 关闭。
- 服务只占主机内存。每个文件对应一个 SysV 段。DiT、T5 和 VAE 的 CPU 权重直接引用共享张量，上卡计算结束后重新绑定原来的 CPU 视图。preload 和推理使用相同的 `USE_CHANNELS_LAST_3D` 设置，以匹配 VAE 的权重布局。配置、tokenizer、检查文件身份的 `stat` 及每次推理所需的 H2D 仍然存在。1.3B 示例的常驻权重约为 13.46 GiB，预加载时还需要源 checkpoint 的临时内存。
- 只向同一用户、同一 IPC 和网络命名空间内的 worker 发布描述信息，不通过 socket 传张量。使用本地不可变 checkpoint；路径、inode、大小、修改时间或加载 dtype 不匹配会报错，不会回退读盘。更换 checkpoint 时先停旧服务再预加载。底层 `python -m lightx2v.common.offload.cpu_weight_store` 命令可用 `--numa-node N` 指定主机内存放置位置。
- 每次启动的 `Attached` 日志应显示新 PID、相同的 `shmid`。可在推理命令前加 `strace -f -e trace=open,openat,openat2` 核对不再打开上述权重。停止服务后新 worker 不再能挂接；所有进程都退出后内核自动回收共享段。

**对比启动时间**：在已安装 LightX2V 依赖的环境中，从仓库根目录执行。下面每条命令都启动新 Python 进程；计时不包含视频编码、写盘和进程退出。

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=4 DTYPE=BF16 SENSITIVE_LAYER_DTYPE=None
SCRIPT=scripts/wan/inference/shared_offload/wan_t2v_restart.py
python "$SCRIPT" baseline --model-path "$MODEL"
bash scripts/wan/preload_wan21_t2v.sh   # 独立终端运行，等 ready；前面已经 preload 则跳过
python "$SCRIPT" infer --model-path "$MODEL"     # 另一个终端，同样设置环境和变量
python "$SCRIPT" infer --model-path "$MODEL"
```

比较最后一行 JSON 的 `start_to_ready_s`（脚本开始，含 PyTorch 导入，到模型就绪）和 `start_to_first_video_s`（到首个解码结果）；`init_s` 只计 pipeline 构造到 CUDA 同步完成。`video_sha256` 用于对比固定输入的原始输出。**归零的是重启读取 checkpoint payload 的次数，不是进程启动时间**；首次部署还要算独立服务日志里的 `preload` 耗时。不要把开启 `strace` 的运行用于计时。

实测参考：RTX 4090、PyTorch 2.8.0+cu128、上述 BF16 验证配置，未清 OS 页缓存。普通新进程到 ready 为 82.99 s，常驻后的两个新进程为 9.98 / 10.03 s，三次视频张量 SHA-256 一致。另一次独立的 `strace` 验证中，普通进程打开三个 checkpoint 共 4 次，强杀 worker 再重启后为 0 次，复用了同一组 shmid。

**14B 重启验证**用 17 帧、480×832、4 步、CFG 6、4 个显存常驻 block，并启用 T5 和 VAE CPU offload 及 VAE 分块解码。原版 14B 的 6 个 DiT 分片、T5 和 VAE 共 64.28 GiB，BF16 权重服务的 8 个共享段共占 37.43 GiB 主机内存。在两个终端的仓库根目录分别定义以下函数。

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=4 DTYPE=BF16 SENSITIVE_LAYER_DTYPE=None
wan14b() {
  python scripts/wan/inference/shared_offload/wan_t2v_restart.py "$1" \
    --model-path /data/phd/hf_models/Wan2.1-T2V-14B \
    --config "${2:-configs/offload/block/wan_t2v_14b_store.json}"
}
```

先将 Wan2.1 preload 脚本顶部的 `model_path` 改为 `/data/phd/hf_models/Wan2.1-T2V-14B`，`config_json` 指向 `configs/offload/block/wan_t2v_14b_store.json`。终端 A 先运行 `wan14b baseline` 记录对照，再运行 `bash scripts/wan/preload_wan21_t2v.sh` 并保持前台运行。看到服务报告 8 个文件 ready 后，在终端 B 连续两次运行 `wan14b infer`。对照和重启使用相同的 seed 和提示词，最后一行 JSON 包含视频形状、数据类型和 SHA-256。完成后在终端 A 按 Ctrl-C 释放常驻内存。

要复现异常退出，在第一次 `infer` 显示 `step_index: 2 / 4` 时，从另一终端对该 worker 的 `Attached` 日志中的 PID 执行 `kill -KILL <PID>`，再运行 `wan14b infer`。长视频配置可复用同一服务。复制 14B JSON，将 `request_defaults.num_frames`、`infer_steps`、`sample_guide_scale`、`offload_resident_blocks` 依次设为 81、6、5、8。运行 `wan14b infer /path/to/81f.json`，停止服务后再运行 `wan14b baseline /path/to/81f.json`，即可对比同一组输入的结果。

在 RTX 4090、PyTorch 2.8.0+cu128 上，这两组普通启动各记录到 14 个权重文件打开事件，覆盖全部 8 个文件。强杀后启动的 17 帧和 81 帧 worker 都复用了同一组共享段，各记录到 0 个打开事件。两个视频张量的 SHA-256 均与各自的普通启动对照一致。

### 跨重启复用：Wan2.2-I2V-A14B

预加载两个噪声专家、T5 和 VAE。I2V 的输入帧编码和输出解码复用同一个 VAE。

```bash
bash scripts/wan22/preload_wan22_i2v.sh
```

在另一终端执行推理。若 preload 仍在加载，worker 会等待服务就绪。保持 preload 存活，重复推理命令即可验证重启。

```bash
MODEL=/data/phd/hf_models/Wan2.2-I2V-A14B
DTYPE=BF16 SENSITIVE_LAYER_DTYPE=None python -m lightx2v.infer \
  --model_cls wan2.2_moe --task i2v --model_path "$MODEL" \
  --config_json configs/offload/block/wan22_i2v_a14b_store.json \
  --image_path "$MODEL/examples/i2v_input.JPG" --prompt "A gentle breeze moves through the scene." \
  --seed 42 --save_result_path /tmp/wan22-i2v.mp4
```

### 作业内共享：Wan2.1 I2V FP8

1. 激活已安装项目依赖的 Python 环境。
2. 修改脚本顶部的 `lightx2v_path` 和 `model_path`，填写项目和权重目录。
3. 修改 JSON 中的 `dit_quantized_ckpt`、`t5_quantized_ckpt`、`clip_quantized_ckpt` 和 `vae_path`，使其指向实际权重。仅修改脚本的 `model_path` 不会改写这些路径。
4. 从项目根目录运行：

```bash
cd /path/to/LightX2V
bash scripts/wan/inference/shared_offload/run_wan_block_shared_offload.sh
```

默认配置需要模型配置、FP8-vLLM DiT `block_*.safetensors`、FP8 T5／CLIP 和 `Wan2.1_VAE.pth`。沿用 `scripts/base/base.sh` 的默认 BF16 推理，注意力后端为 FlashAttention 3。JSON 中的相对权重路径以运行时的工作目录为基准，因此使用上述仓库根目录启动方式；也可填写绝对路径。

## 修改显卡数量

同时修改脚本的 `CUDA_VISIBLE_DEVICES`、`--nproc_per_node` 和 JSON 的 `parallel.seq_p_size`，三者卡数一致：

| 卡数 | `CUDA_VISIBLE_DEVICES` | `--nproc_per_node` | `parallel.seq_p_size` | `parallel.vae_parallel` 示例值 |
| --- | --- | --- | --- | --- |
| 8（默认） | `0,1,2,3,4,5,6,7` | `8` | `8` | `true` |
| 4 | `0,1,2,3` | `4` | `4` | `false` |
| 2 | `2,5` | `2` | `2` | `false` |
| 1 | `0` | `1` | `1` | `false` |

例如使用第 2、5 号显卡：脚本改为 `export CUDA_VISIBLE_DEVICES=2,5` 和 `--nproc_per_node=2`，JSON 的 `parallel` 改为：

```json
{
  "seq_p_size": 2,
  "seq_p_attn_type": "ulysses",
  "cfg_p_size": 1,
  "vae_parallel": false
}
```

以上是 `parallel` 对象的内容，其余配置保留。修改后运行同一个 `bash` 命令。显卡列表直接在脚本里设置，不在命令前通过环境变量覆盖。

默认 14B 模型有 40 个注意力头，Ulysses SP 大小必须整除 40，对应 **1、2、4、5、8、10、20、40 卡**。这是头数整除条件，不代表任意布局都已验证；此脚本使用单机启动，实际还需有足够的可见 GPU、内存和显存。本配置不使用 TP 或 CFG 并行，CFG 引导仍启用。

表中非 8 卡示例将 `parallel.vae_parallel` 设为 `false`，便于先运行串行 VAE。这是示例设置，并非 VAE 只支持 8 卡；启用 VAE 并行还需考虑图像和 latent 的空间切分条件。

## 切换 host／NUMA

对应 JSON 配置默认使用 `"shared_cpu_weight_scope": "numa"`。切换 host 时，在同一份 JSON 中修改此字段：

```json
{
  "shared_cpu_weight_scope": "host"
}
```

其余 JSON 字段保留，修改后仍运行同一个启动脚本。共享范围属于启动配置，不作为命令行或单次请求参数。

host 在同机同一 IPC 域共享一份兼容的 DiT block CPU 权重；NUMA 按参与 GPU 所属的 NUMA 域建立副本。

## 修改任务与输入

默认 `--task i2v`，参考图直接填写在 `--image_path`。修改提示词、负面提示词和输出位置时，直接修改 `--prompt`、`--negative_prompt`、`--save_result_path`。

改为 T2V 时：

1. 将 `--task i2v` 改为 `--task t2v`，删除 `--image_path` 那一行。
2. 将 `model_path` 改为对应的 T2V 模型目录。
3. 准备匹配的 T2V 共享 offload JSON，并修改 `--config_json`。可复制默认 JSON，再更换 DiT、T5、VAE 路径，移除 I2V 专用的 CLIP 配置。
4. 同步修改提示词和输出文件名。

共享适配器要求 FP8-vLLM block 权重，不能仅修改任务名后继续使用 I2V checkpoint。上述卡数列表针对 14B 模型；T2V 的完整生成效果需用实际权重验证。

## 其他参数

| 修改位置 | 参数 | 默认值／用途 |
| --- | --- | --- |
| Shell 脚本 | `lightx2v_path`、`model_path` | 项目和模型目录 |
| 推理命令 | `--image_path`、`--prompt`、`--negative_prompt` | 首帧和提示词 |
| 推理命令 | `--save_result_path`、`--seed` | 输出文件和随机种子（默认 42） |
| JSON | `shared_cpu_weight_scope` | `numa`（默认）或 `host` |
| 推理命令 | `--config_json` | 配置文件路径 |
| JSON | `infer_steps`、`request_defaults.num_frames`、`request_defaults.size` | 40 步、81 帧、`[480, 832]`（高、宽） |

共享依赖 Linux SysV 和 CUDA pinned memory，严格 NUMA 绑定失败时会报错。当前共享路径不支持 TP、LoRA 或 lazy loading；T5、CLIP 和 VAE 未开启 CPU 权重共享，各 GPU 的激活和工作缓冲仍独立占用显存。
