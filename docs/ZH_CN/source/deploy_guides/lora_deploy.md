# LoRA 模型部署与相关工具

`lora_mode` 只有三个取值：`merge`（默认）、`separate`、`consumer`。`separate` 独立计算基座和适配器分支，支持的模型可在运行时切换适配器。`consumer` 将两路相加融合到 MiniMax-H3 的激活和残差算子；其他模型使用该模式会报错。H3 consumer 支持 CUDA eager 和 `use_compile: true`，可以使用序列并行，不支持张量并行和 GEMM 校准。不会自动切换为其他模式。

LoRA (Low-Rank Adaptation) 是一种高效的模型微调技术，通过低秩矩阵分解显著减少可训练参数数量。LightX2V 全面支持 LoRA 技术，包括 LoRA 推理、LoRA 提取和 LoRA 合并等功能。

## 🎯 LoRA 技术特性

- **灵活部署**：支持动态加载和移除 LoRA 权重
- **多种格式**：支持多种 LoRA 权重格式和命名约定
- **工具完善**：提供完整的 LoRA 提取、合并工具链

## 📜 LoRA 推理部署

### 配置文件方式

在配置文件中指定 LoRA 路径：

```json
{
  "lora_mode": "merge",
  "lora_configs": [
    {
      "path": "/path/to/your/lora.safetensors",
      "strength": 1.0
    }
  ]
}
```

**配置参数说明：**

- `lora_configs[].path`: 每个 LoRA 条目的权重文件路径；静态合并支持多个条目
- `lora_configs[].strength`: LoRA 强度系数，控制 LoRA 对原模型的影响程度

执行模式通过 **JSON 中的 `lora_mode`** 设置：`merge`（默认）、`separate` 或 `consumer`。它是推理、服务和 cache 导出共用的启动配置；精度仍由环境变量 `LORA_DTYPE` 控制。

### LoRA 精度

使用环境变量 `LORA_DTYPE=BF16|FP16|FP32`，三种模式共用。不设置时跟随 `DTYPE`（通常是 BF16），不跟随 `SENSITIVE_LAYER_DTYPE`。

```bash
export DTYPE=BF16
export SENSITIVE_LAYER_DTYPE=FP32
export LORA_DTYPE=FP32
# 然后正常启动推理或服务；torchrun 各 rank 继承这些设置。
```

| 模式 | `LORA_DTYPE` 控制什么 | 哪些 dtype 不变 |
|---|---|---|
| `merge` | A/B 权重、低秩增量计算及与基座相加的精度；相加不降低基座精度 | 合并后保存的基座权重 |
| `separate` | A/B 权重及两次 LoRA GEMM；与基座输出相加后再转回 | 基座 GEMM、量化方案和该层输出 |
| `consumer` | 与 `separate` 相同的分支精度和输出舍入边界，只把相加融合进后续算子 | 基座 GEMM 和后续激活／残差精度 |

FP32 LoRA **不会把整个模型转成 FP32**。FP32 merge 最后仍会转回基座 dtype，因此不等价于保留独立分支。FP32 分支增加显存与计算开销，不保证更快或画质更好。merge 多份 LoRA 时，按配置顺序逐份相加并转回基座 dtype。

旧 JSON 字段 `lora_merge_force_fp32` 已移除；原来设为 `true` 的场景改用 `export LORA_DTYPE=FP32`，JSON 中不新增 `lora_dtype`。环境变量需在启动前设置，修改后重启进程。独立权重转换工具仍使用各自的 dtype 参数。

通过自定义 CLI、Python 或服务入口启动 Qwen Image 2512 T2I、Qwen Image Edit 2511 I2I 或 Wan Animate 的 LoRA 预设时，请在启动前设置 `LORA_DTYPE=FP32`，以复现 CPU 合并精度。

### 命令行方式

先将上面的 `lora_configs` 字段合并到完整的 Wan 配置中，再通过 `--config_json` 启动。当前 CLI 不提供单独的 LoRA 路径或强度选项：

```bash
python -m lightx2v.infer \
  --model_cls wan2.1 \
  --task t2v \
  --model_path /path/to/model \
  --config_json /path/to/config.json \
  --prompt "Your prompt here"
```

### 多LoRA配置

要使用多个具有不同强度的LoRA，请在配置JSON文件中指定：

```json
{
  "lora_mode": "merge",
  "lora_configs": [
    {
      "path": "/path/to/first_lora.safetensors",
      "strength": 0.8
    },
    {
      "path": "/path/to/second_lora.safetensors",
      "strength": 0.5
    }
  ]
}
```

### Wan 的组合限制与 Wan2.2 命名

本页 JSON 是配置片段，需合并到对应模型的完整配置中。Wan 默认采用静态合并，不支持同时启用 `dit_quantized` 或 `lazy_load`。启用 `lora_mode: "separate"` 时，每个子模型仅使用匹配列表中的第一个 LoRA 条目；不要把多条目示例当成动态叠加。

Wan2.2 MoE 需要通过 `name` 将 LoRA 分配到高噪声和低噪声模型：

```json
{
    "lora_configs": [
        {
            "name": "high_noise_model",
            "path": "/path/to/high_noise_lora.safetensors",
            "strength": 1.0
        },
        {
            "name": "low_noise_model",
            "path": "/path/to/low_noise_lora.safetensors",
            "strength": 1.0
        }
    ]
}
```

### MiniMax-H3 原生 LoRA

H3 Turbo 发布的非 ComfyUI 权重使用 `*.lora_A.default.weight` / `*.lora_B.default.weight`。alpha 优先级为 **逐层 alpha tensor → 文件 metadata alpha → `lora_configs[].alpha`**；有内嵌 alpha 的层忽略配置值。日志打印来源、数值和层数。rank 从权重形状读取，AdaLN 和 `norm_out.linear` 不用额外设置；没有内嵌 alpha 的文件才需要配置 alpha。

H3 的 `separate`／`consumer` 支持单个激活 LoRA，可搭配 FP8／INT8 基座 GEMM，不向量化权重合并。接入 consumer 不代表每一种量化后端都已实测；编译兼容性还取决于所选 GEMM／attention 后端。

使用持久化 AdaLN cache 时，导出和推理必须使用相同的 LoRA、strength、alpha、调度器、**`lora_mode`** 及 **`LORA_DTYPE`**。separate 和 consumer 的调制计算相同、共用 cache；merge 单独区分。缓存标识包含解析后的 alpha 和 LoRA dtype，缓存中的调制层更新不会在线重复应用。切换／移除 LoRA 前先生成对应的新／基座 cache。命令见 [H3 推理与缓存说明](https://github.com/ModelTC/LightX2V/blob/main/scripts/minimax_h3/README_zh.md)。

### 支持的 LoRA 格式

LightX2V 支持多种 LoRA 权重命名约定：

| 格式类型 | 权重命名 | 说明 |
|----------|----------|------|
| **标准 LoRA** | `lora_A.weight`, `lora_B.weight` | 标准的 LoRA 矩阵分解格式 |
| **Down/Up 格式** | `lora_down.weight`, `lora_up.weight` | 另一种常见的命名约定 |
| **差值格式** | `diff` | `weight` 权重差值 |
| **偏置差值** | `diff_b` | `bias` 权重差值 |
| **调制差值** | `diff_m` | `modulation` 权重差值 |

### 推理脚本示例

**步数蒸馏 LoRA 推理：**

```bash
# T2V LoRA 推理
bash scripts/wan/inference/distill/run_wan_t2v_distill_lora.sh

# I2V LoRA 推理
bash scripts/wan/inference/distill/run_wan_i2v_distill_lora.sh
```

### API 服务中使用 LoRA

在 API 服务中通过 [config 文件](https://github.com/ModelTC/lightx2v/blob/main/configs/distill/wan21/wan_t2v_distill_lora_4step_cfg.json) 指定，对 [scripts/server/start_server.sh](https://github.com/ModelTC/lightx2v/blob/main/scripts/server/start_server.sh) 中的启动命令进行修改：

```bash
python -m lightx2v.server \
  --model_cls wan2.1 \
  --task t2v \
  --model_path $model_path \
  --config_json ${lightx2v_path}/configs/distill/wan21/wan_t2v_distill_lora_4step_cfg.json \
  --port 8000
```

## 🔧 提取 LoRA

在仓库根目录运行命令，指定键名和形状对应的两个浮点 Transformer 组件。下面的示例用 FP32 SVD 提取 Wan 每个 block 中的两个投影层。

```bash
python tools/extract/extract_lora/extract_lora.py \
  --source models/wan/transformer --target out/student \
  --layers 'blocks.*.self_attn.q' 'blocks.*.self_attn.v' \
  --rank 32 --output out/wan_qv.safetensors
```

- [选择层和对齐权重布局](https://github.com/ModelTC/LightX2V/blob/main/tools/extract/extract_lora/SKILL.md)提供 Wan 和 Qwen-Image 2.1 示例。每个有变化的选中层都会保存两个因子和一个 FP32 alpha。
- [导出学生权重](https://github.com/ModelTC/LightX2V/blob/main/tools/extract/export_student_weights/SKILL.md)可从训练或 RL 检查点生成独立的 Transformer 目录。请指定实际组件路径，例如 `dist_state/student` 或 `actor`。
- [重建 Qwen-Image 2.1 LoRA](https://github.com/ModelTC/LightX2V/blob/main/tools/extract/reconstruct_lora/SKILL.md)使用校准轨迹优化 LoRA。指南包含原生轨迹采集、单卡及分布式拟合，以及如何与单独保存的 SVD 基线比较。

## 🔀 离线合并 LoRA

在量化前，用[合并工具](https://github.com/ModelTC/LightX2V/blob/main/tools/convert/merge_lora/SKILL.md)把 LoRA 写入匹配的 safetensors 基座。

```bash
python tools/convert/merge_lora/merge_lora.py \
  --source models/wan/transformer --lora_path out/wan_qv.safetensors \
  --lora_strength 1.0 --output out/merged.safetensors
```

部分匹配也可能生成文件，请核对所有预期投影层是否都已更新。旧版 Qwen 适配器还需检查 `transformer.` 前缀，遇到融合的 MLP 权重请先拆分。使用合并后的模型时，请从推理配置中移除已经合入的适配器。
