# MAGI-2 Base 文生音视频

`magi2_dev` 使用 `base/` 下的单阶段权重。现有 `magi2` 继续加载 Preview。新版仅接入 `t2av`，不做提示词改写，也不请求外部接口。

## 容器内启动

在 `lightx2v_ws` 内执行。启动脚本选择 `pytorch_infer`，启动前检查可见 MLU 数量。没有 MLU 时退出，不会自动在 CPU 上跑主干。

```bash
cd /data/codes_magi2/LightX2V
MAGI2_HOST_CACHE=1 OUTPUT=save_results/magi2_dev_smoke.mp4 \
  bash scripts/magi2/run_magi2_dev_t2av_mlu.sh --size 64 96 --seconds 0.4 --infer_steps 1
```

这是用于检查加载、通信、去噪和音视频封装的短样本。要用原生调度运行 16 步，使用更适合模型的分辨率和描述细致的英文提示词。Dev 权重的画质与正式版有差异。

```bash
MAGI2_HOST_CACHE=1 PROMPT='A small waterfall flows over mossy rocks in a sunlit forest. The camera stays still. Clear water splashes with a soft, continuous rushing sound.' \
  bash scripts/magi2/run_magi2_dev_t2av_mlu.sh --size 720 1280 --seconds 1 --infer_steps 16 --seed 42
```

`--size` 顺序是高度和宽度。视频为 25 fps，长度按原生规则补齐到 `4k+2` 帧。输出为 H.264 和 44.1 kHz 双声道 AAC。可用下列命令查验两个流。

```bash
ffprobe -v error -show_entries stream=codec_type,codec_name,width,height,nb_frames,sample_rate,channels,duration -of json save_results/magi2_dev_smoke.mp4
```

## 依赖和参数

- 入口为 `python -m lightx2v.infer --model_cls magi2_dev --task t2av`。启动脚本用 torchrun 拉起 8 个进程，默认从 `configs/magi2/magi2_dev_mlu.json` 读配置。可用环境变量 `MAGI2_CONFIG` 指定其他配置文件，`MAGI2_CKPT_ROOT` 指定包含 `base` 和 `turbo_vae` 的权重根目录。
- 配置里的 `native_root` 指向原生 MAGI-2 源码目录。复用它的模型定义、输入序列、随机数、Euler 采样、音视频封装和解码器。保留其依赖，包括可导入的 flash_attn、ffmpeg 及模型文件。只读取原生目录。
- 本地 Qwen3.5-27B、EAR_VAE 与 Dev 权重分开放置，位置由 `text_encoder_ckpt`、`audio_vae_ckpt` 指定。纯文本路径按原生规则分词并提取倒数第三个隐藏状态。默认 rank 0 在 CPU 上做文本编码和 VAE 解码，DiT 在 MLU 上运行。
- `NPROC_PER_NODE` 可以为 1、2、4 或 8，推荐用 8。EP 和 Ulysses 都使用同一个 CNCL 进程组，无 CFG 和 Refiner。8 路时每个进程在每层持有 2 个 MoE 头，负责 8 个 Q 头和 1 个 KV 头。小卡数下单层和中间张量仍可能超过显存。
- `resident_gib` 设定每卡常驻权重预算，随附的 MLU 配置为 52 GiB，其他层按需拷贝。显存紧张时下调并缩小输出尺寸或时长。可设 `MAGI2_DEV_TORCH_ONLY=1` 排查分组 GEMM 或 FlashAttention 问题，仍在计算设备执行 PyTorch 算子。
- 直接映射网络盘会产生大量随机读取。单机且内存充足时，`MAGI2_HOST_CACHE=1` 在启动前将主干和 Qwen 的 safetensors 放入进程间共享的 Linux 内存文件，随进程退出释放。当前权重约占 951 GiB，另预留 128 GiB。默认不开启。

## 无卡回归测试

```bash
source /torch/venv3/pytorch_infer/bin/activate
export PYTHONPATH="$PWD:/data/codes_magi2/MAGI-2-main:$PYTHONPATH"
OMP_NUM_THREADS=1 python -m pytest -q scripts/magi2/tests/test_magi2_dev_ops.py
OMP_NUM_THREADS=1 python scripts/magi2/tests/check_magi2_dev_parallel.py
```

第一组检查带 sink 的 GQA 和路由专家数学，分组算子用 CPU 模拟。第二组以小模型验证 2、8 进程 Gloo 的权重分片、通信、流式层和单进程输出是否一致。它们不能验证硬件内核或 CNCL。

## MLU 算子验证

在单张空闲卡上直接调用 MLU FlashAttention 和分组 MoE 内核，与 CPU 参考值比较。下例选取机器上的第 6 号卡。

```bash
MLU_VISIBLE_DEVICES=6 OMP_NUM_THREADS=2 python -m pytest -q -rs -s scripts/magi2/tests/test_magi2_dev_mlu.py
```

可执行 `docker attach lightx2v_ws` 使用交互式 Bash，按 `Ctrl+P`、`Ctrl+Q` 顺序脱离。使用 `exit` 会结束作为容器主进程的 Bash。如需独立终端，可用 `docker exec -it lightx2v_ws /bin/bash`。
