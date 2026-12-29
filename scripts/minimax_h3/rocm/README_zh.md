# 在 Radeon 8060S 上运行 MiniMax-H3

[English](README.md) | [简体中文](README_zh.md)

这套实验配置面向单卡 gfx1151。DiT 使用 BF16 权重，合并四步 LoRA，视频 VAE 使用 FP16。**两份示例配置都显式启用近似稀疏注意力。** Ref2AV 还会缩小参考视频。其他 H3 配置保持原有行为。

## 准备环境和权重

实测环境为 Linux、128 GB 统一内存、PyTorch 2.11.0、ROCm 7.2.4、HIPRTC 和 Triton。请安装带 H3 依赖的 LightX2V，使用包含本次改动的源码。内核依赖 PyTorch 的私有编译接口 `torch.cuda._compile_kernel`，其他版本可能不兼容。

1. 下载 [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) 的 Diffusers 权重。将 `MODEL` 指向包含 `text_encoder`、`processor`、`tokenizer`、`vae`、`audio_vae` 和对应 Transformer 目录的路径。
2. 复制[首尾帧配置](../../../configs/minimax_h3/rocm/minimax_h3_fl2av_gfx1151.json)或[视频参考配置](../../../configs/minimax_h3/rocm/minimax_h3_ref2av_gfx1151.json)，替换所有 `/path/to/` 路径。从 [MiniMax-H3 Turbo](https://huggingface.co/lightx2v/Minimax-h3-Turbo) 选择下表中的 LoRA。两种模型分别设置 AdaLN 缓存目录。
3. 在仓库根目录执行下面的命令。每个分支首次使用前构建一次 AdaLN 缓存，只需准备自己用到的分支。构建和推理使用同一份配置、LoRA 和权重路径。

| 任务 | 分支和权重目录 | LoRA | Alpha | 视频偏移量 |
| --- | --- | --- | ---: | ---: |
| 提示词＋首图，可指定尾图 | `fl2av`，`transformer` | `minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors` | 128 | 6 |
| 提示词＋参考视频，可加人物或物品图 | `ref2av`，`transformer_ref` | `minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors` | 8 | 12 |

```bash
RUN=scripts/minimax_h3/rocm/run_gfx1151.sh
MODEL=/path/to/MiniMax-H3/diffusers
BASE=/path/to/keyframes.json
REF=/path/to/references.json
bash "$RUN" "$MODEL" "$BASE" cache-fl2av
bash "$RUN" "$MODEL" "$REF" cache-ref2av
```

## 生成视频

三个例子都是高 1344、宽 768、24 fps、243 帧，对应 10.125 秒。模型帧数按 `17*n+5` 对齐。脚本按任务选择模型分支，其他推理参数由 LightX2V 解析。请先创建输出目录。

```bash
# 单张首图
bash "$RUN" "$MODEL" "$BASE" i2av --image_path first.png \
  --prompt "纸灯笼在微风里轻轻摇摆。" \
  --size 1344 768 --num_frames 243 --seed 42 --save_result_path first.mp4

# 指定首尾帧
bash "$RUN" "$MODEL" "$BASE" fl2av --image_path first.png --last_frame_path last.png \
  --prompt "灯笼从庭院缓缓升起。" \
  --size 1344 768 --num_frames 243 --seed 42 --save_result_path ends.mp4

# 图片指定主体，视频提供动作参考。也可以只给参考图或只给视频。
bash "$RUN" "$MODEL" "$REF" ref2av --image_path subject.png --video_path motion.mp4 \
  --prompt "保留图片中的灯笼造型，运镜参考视频。" \
  --size 1344 768 --num_frames 243 --seed 42 --save_result_path reference.mp4
```

## 开关与适用范围

- `h3_rocm_wmma` 按顺序加载 VAE 编码器、Qwen3-VL、DiT 和解码器，使用双缓冲页锁定内存传输权重。DiT 把自适应归一化结果直接写入 128 × 16 分块，使用 WMMA 加速 Q/K/V 投影、注意力输出、门控残差和 SwiGLU 前馈网络。VAE 解码时临时打包 QKV、输出和前馈权重，仅加速 2,665 个 token 的分块，其余尺寸沿用原有投影。
- `h3_rocm_prefetch` 在处理条件输入时预读权重。希望减少磁盘读取时可以关闭。仅需视频编码加速时可单独设置 `"vae_encoder_conv_mode": "rocm_wmma"`。
- `h3_rocm_sparse` 单独控制稀疏注意力。设为 `false` 时，保留 WMMA 并使用全注意力。第 0、1、48、49 层始终用全注意力。第 2 至 47 层按每块 64 个 token 计算，四步的目标保留比例依次为 34%、18%、14%、11%，其中随机采样部分分别占 32%、22%、20%、18%。前缀查询使用全注意力，保留前缀键和相邻块。首尾帧分支按整段序列计算预算，参考视频分支先保留前缀，再给生成视频分配预算。因此实际保留比例随输入长度变化。随机采样使用由步数和层号确定的独立种子。
- `h3_reference_video_long_edge: 384` 限制参考视频长边，宽高对齐到 32。重采样后距目标只差 1 至 3 帧时会复制末帧补齐。输出分辨率保持不变。删除此字段可恢复原始预处理。缩小参考视频和稀疏采样都可能影响细节、动作和声音。
- `h3_reference_cache_dir` 复用图片和无声视频的潜变量，以及提示词嵌入。文件包含输入的衍生数据，请指定私有可信目录。删除字段即可停用复用。带音频的参考输入自动跳过这类缓存。修改编码器实现或预处理依赖后请清理缓存。AdaLN 缓存独立管理。

完整方案要求单进程单卡、BF16、即时执行、合并 LoRA、DiT 常驻 GPU，关闭量化，打包后总长度为 8,192 至 120,000 个 token。其他设备或负载请选常规 H3 配置。日志会显示 `gfx1151 WMMA`、token 数、稀疏开关、缓存命中情况和解码路径。计时请记录输入时长和输出规格，从启动进程计到文件写完，分开报告参考缓存为空和命中时的成绩。离线准备 AdaLN 的耗时另计。

## 算子测试

```bash
PLATFORM=amd_rocm python -m unittest -v lightx2v_platform.test.test_rocm_h3_conv3d \
  lightx2v_platform.test.test_rocm_h3_attention lightx2v_platform.test.test_rocm_h3_gemm \
  lightx2v_platform.test.test_rocm_h3_cache
```

测试使用合成输入，GPU 测例要求 gfx1151。比较稀疏与全注意力时，请保持权重、输入、种子和帧数相同，只改变 `h3_rocm_sparse`，分别检查画面、声音和速度。
