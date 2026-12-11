# MLU590 图像模型 LoRA 训练

在仓库根目录运行下列命令，`model` 可设为 `qwen-image-2512`、`longcat-image` 或 `z-image`。每次使用本机 8 张 MLU，读取 `/data/data/dataset_v1_32/train.jsonl`，训练 30 步。模型默认从 `/data/models` 加载。可以用 `MODEL_PATH`、`TRAIN_MANIFEST` 和 `OUTPUT_DIR` 覆盖对应路径。

```bash
cd lightx2v_train
model=qwen-image-2512
export PLATFORM=cambricon_mlu NEUWARE_HOME="${NEUWARE_HOME:-/usr/local/neuware}"
export LD_LIBRARY_PATH="$NEUWARE_HOME/lib64:$NEUWARE_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTORCH_MLU_ALLOC_CONF="${PYTORCH_MLU_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
if [[ "$model" == z-image ]]; then
    export PYTHONPATH="${LIGHTX2V_PLUGIN_ROOT:-/data/wushuo_metax/lightx2v_train_plugin}${PYTHONPATH:+:$PYTHONPATH}"
fi
torchrun --standalone --nproc-per-node=8 train.py --config "configs/train/flow/mlu590/$model.yaml"
```

Z-Image 通过外部插件 `lightx2v_train_plugin.z_image` 注册。上面的命令默认使用 `/data/wushuo_metax/lightx2v_train_plugin`，可用 `LIGHTX2V_PLUGIN_ROOT` 指向其他检出位置。

每次复测可把 `OUTPUT_DIR` 设为新的目录。训练日志为该目录下的 `train.log`。从第 5 步的完成时间到第 30 步的完成时间，除以 25，即为后 25 步的平均整步耗时。

### 融合策略

MLU 预设通过 `runtime.ops.fusion.mlu` 选择算子，兼容现有 YAML 中的 `runtime.ops.mlu_fusions`。显式给出新字段时，以新字段为准。设为 `[]` 可使用 Diffusers 的原始算子。三个预设都关闭梯度检查点（GC），保留各自的 attention 和 FSDP2 参数驻留设置。

| 模型 | MLU 算子 | 实现与启用条件 |
|---|---|---|
| Qwen-Image-2512 | `complex_rope`、`adaptive_layer_norm` | 拼接文本与图像序列，调用寒武纪 `torch_mlu_ops.apply_rotary` 旋转 Q/K，反向使用共轭旋转。图文两个分支都把冻结的逐样本 scale、shift 折进 affine LayerNorm。保留 Diffusers/PEFT 的 Q、K、V 投影。 |
| LongCat-Image | `adaptive_layer_norm` | 在双流和单流 AdaLayerNorm 中将归一化与调制合并，保留 Diffusers attention processor。 |
| Z-Image | `rms_norm` | 使用 MLU Inductor 编译 Transformer 块中的 RMSNorm，合并平方、归约、倒平方根和缩放，保留 Diffusers 在 BF16 权重乘法前的舍入。适用于冻结的 BF16 norm 权重。 |

调制 LayerNorm 快速路径用于每卡 batch 1、BF16 autocast、scale 和 shift 均无需梯度的训练。其他输入走常规归一化与调制。Qwen 使用固定 complex64 频率表，缺少厂商 RoPE 扩展时会记录日志并回退。Z-Image 首次训练包含 Inductor 编译时间。

### 双后端配置

三个预设分别列出 `runtime.ops.fusion.mlu` 和 `runtime.ops.fusion.metax`，加载时只选择当前设备的一行。分布式通信使用 `distributed.backend: auto`，由 `PLATFORM=cambricon_mlu` 或 `PLATFORM=metax_cuda` 选择 CNCL 或 NCCL。Qwen 和 LongCat 的模型绑定位于训练包的 `runtime/ops/fusion/{mlu,metax}/models/`，Z-Image 的绑定位于插件的 `z_image/ops/fusion/`。底层算子位于训练包对应的后端目录中。表中的性能数据来自 MLU590。

每个后端显式设置 `[]` 可关闭可选融合。缺省当前后端字段时，MLU 沿用 `mlu_fusions`，MetaX 沿用 `qwen_image_fusions`、`longcat_image_fusions` 或 Z-Image 的布尔字段 `z_image_fused_qk_rope`。旧 MetaX 配置的全参训练开关仍按原有模型默认值解析。全参训练也支持 Qwen 的 `trainable_scale_shift` 和 LongCat 的 `trainable_norm_rope`、`single_shared_projection_input`。LongCat 可单独选择 `text_rms_norm_fp32_grad`。Qwen 的确定性 attention 单独配置。Z-Image 的正式插件名为 `lightx2v_train_plugin.z_image`。旧 YAML 中的 `lightx2v_train.model_zoo.z_image` 也会加载同一外部插件。

在 MetaX 节点的仓库根目录执行以下命令，可用同一份配置启动 LongCat。

```bash
cd lightx2v_train
PLATFORM=metax_cuda OUTPUT_DIR=./output_train/longcat-metax \
    torchrun --standalone --nproc-per-node=8 train.py --config configs/train/flow/mlu590/longcat-image.yaml
```

这些预设的 GC 和参数驻留设置针对 MLU590 的 80 GiB 显存选择。已有 MetaX 作业可保留自己的 FSDP2、attention 和 GC 配置，单独迁移融合字段。

双后端迁移也在 8 卡 MLU590 和 8 卡 MetaX C500 上分别对照了各自的旧版本。各模型第 6–30 步的平均耗时、逐步 loss、梯度采样和峰值显存见[双后端迁移回归记录](/data/wushuo_mlu/exps/exps-1129/fusion-layout-regression/README.md)。

Z-Image 移至外部插件后，在同一数据集上复测 30 步，第 6–30 步平均为 MLU590 1.37896 秒/步、C500 2.54436 秒/步。[插件迁移前后对照](/data/wushuo_mlu/exps/exps-1129/z-image-plugin-migration/comparison.json)

### 测量口径

8 × MLU590-M9D（单卡 80 GiB），torch 2.13.0、torch-mlu 1.34.1、torch-mlu-ops 1.13.0、Diffusers 0.38.0、PEFT 0.18.1。FSDP2、BF16、LoRA rank/alpha 均为 16，每卡一张图，全局 batch 8，目标面积 1024²，随机种子 42。32 张原图在线做 VAE 和文本编码。每组单独跑 30 个优化器更新，按 rank 0 完成跨卡 loss 归约后的日志时间戳计算第 6–30 步的 25 个相邻时间差，再取算术平均。所有步均计入对应窗口。峰值显存取完整训练中八张卡的最大 allocated 值。

MetaX 移植基线和 MLU 版在同一套软硬件上运行。前者按各模型已有选择开启融合，Qwen 对前 23 个块做 GC，LongCat 关闭 GC，Z-Image 对前 8 个块做 GC。LongCat 移植基线配置了 RoPE，实际命中的是共享 QKV 输入转换和调制 LayerNorm。MLU 三组均在基线提交 `a091c9b8b` 单独应用交付补丁的源码树上测量。

### 真实数据整步结果

每列均为一次独立 30 步运行的第 6–30 步均值，单位为秒/步。加速比使用 MetaX 移植耗时除以 MLU 交付版耗时。同样关闭 GC 的 eager 对照用于估计融合本身的整步收益。

| 模型 | MetaX 移植 | eager，关闭 GC | MLU 首轮 | MLU 交付版复测 | 相对移植加速 | 相对 eager 耗时下降 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen-Image-2512 | 6.48724 | 1.88696 | 1.86484 | 1.86600 | 3.48× | 1.11% |
| LongCat-Image | 1.10928 | 1.02900 | 1.02348 | 1.02488 | 1.08× | 0.40% |
| Z-Image | 4.23648 | 1.51504 | 1.49244 | 1.38492 | 3.06× | 8.59% |

| 模型 | MetaX 移植峰值（GiB） | eager 关闭 GC 峰值（GiB） | MLU 交付版峰值（GiB） | 30 步逐步 loss 相对 eager 最大绝对差 |
|---|---:|---:|---:|---:|
| Qwen-Image-2512 | 39.01 | 57.00 | 57.07 | 0（日志保留六位小数） |
| LongCat-Image | 43.17 | 45.51 | 45.51 | 0.000034 |
| Z-Image | 45.28 | 51.26 | 39.81 | 0.000198 |

Qwen 的主要收益来自撤掉原移植策略，关闭 GC 后需要更多显存。LongCat 两次相对 eager 都只快约半个百分点。Z-Image 两轮都少用 11.45 GiB，首轮计时窗口内有三步超过 2 秒，复测复用了同一 Inductor 缓存目录；按各自的完整 25 步窗口，相对 eager 的耗时分别下降 1.49% 和 8.59%。

交付版每个模型都在 8 个 rank 上记录到了预设算子的实际调用，并检查了旧融合模块的加载情况。7 项回归测试在 MLU 上全部通过，包括 RoPE 前反向、调制 LayerNorm、带 attention mask 的 Qwen 块、两种特征宽度的 RMSNorm 和缺失厂商扩展时的回退。

本机实验目录保留逐步耗时、loss、每卡峰值和启动配置。各模型下的 `mlu-release/` 是交付版，`mlu-independent/` 是首轮独立实现。[交付结果 CSV](/data/wushuo_mlu/exps/exps-1129/mlu590_policy_30/release-results.csv) · [完整实验目录](/data/wushuo_mlu/exps/exps-1129/mlu590_policy_30) · [算子微测明细](/data/wushuo_mlu/exps/exps-1129/mlu590_policy_30/op-timings.json)

### GC 单因素对照

下面各组都关闭额外融合，只改变 GC。时间单位为秒/步，括号内为单卡峰值 GiB。LongCat 的前 10 块是额外测试的省显存设置。

| 模型 | 选择性 GC | 关闭 GC | 关闭 GC 的显存增量 |
|---|---:|---:|---:|
| Qwen-Image-2512 | 前 23 块，2.13580（46.07） | 1.88696（57.00） | +10.93 GiB |
| LongCat-Image | 前 10 块，1.26380（40.62） | 1.02900（45.51） | +4.90 GiB |
| Z-Image | 前 8 块，1.61304（45.28） | 1.51504（51.26） | +5.98 GiB |

### 算子前向加反向微测

单卡使用代表性合成输入，三种实现交错执行，每种测 30 次，取第 6–30 次 MLU Event 时间平均。表中单位为毫秒。单算子和训练整步分别计时。

| 算子 | 输入 | eager | MetaX 移植 | MLU |
|---|---|---:|---:|---:|
| Qwen 图文联合 Q/K RoPE | 图像 4096、文本 32、24 头、头维 128 | 1.2142 | 33.8158 | 0.8722 |
| 调制 LayerNorm，FP32 输出 | 4096 × 3072 | 0.4321 | 2.8768 | 0.3374 |
| 调制 LayerNorm，BF16 输出 | 4096 × 3072 | 0.5160 | 2.9150 | 0.4110 |
| Z-Image Q/K RMSNorm | 4128 token、30 头、头维 128 | 2.5661 | 28.2870 | 1.8872 |
| Z-Image Q/K RoPE 候选 | 4128 token、30 头、头维 128 | 0.9796 | 73.7178 | 0.9681 |

Z-Image 单开 MLU RoPE、关闭 GC 的整步为 1.51572 秒，eager 为 1.51504 秒，因此预设保留 Diffusers RoPE。
