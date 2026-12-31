# Wan2.2

[English](README.md) | [简体中文](README_zh.md)

设置所选脚本中的 `lightx2v_path`、`model_path` 和 `CUDA_VISIBLE_DEVICES`。以下命令使用仓库相对路径，也可使用脚本绝对路径。

## 环境与权重

先完成[环境安装](../../docs/ZH_CN/source/getting_started/quickstart.md)，按所选任务下载需要的基础模型和额外权重：

```bash
# 从huggingface下载
hf download Wan-AI/Wan2.2-T2V-A14B --local-dir Wan-AI/Wan2.2-T2V-A14B
hf download Wan-AI/Wan2.2-I2V-A14B --local-dir Wan-AI/Wan2.2-I2V-A14B

# 下载蒸馏模型
hf download lightx2v/Wan2.2-Distill-Models --local-dir lightx2v/Wan2.2-Distill-Models
hf download lightx2v/Wan2.2-Distill-Loras --local-dir lightx2v/Wan2.2-Distill-Loras
```

`model_path` 指向完整基础模型目录。所选 JSON 中的 checkpoint 和 LoRA 路径填写下载后的本地文件路径。

## 基础任务

| 任务 | 脚本 | 模型权重 |
| --- | --- | --- |
| MoE 文生视频 | `run_wan22_t2v.sh` | Wan2.2-T2V-A14B |
| MoE 图生视频 | `run_wan22_i2v.sh` | Wan2.2-I2V-A14B |
| MoE 首尾帧生视频 | `run_wan22_flf2v.sh` | Wan2.2-I2V-A14B |
| TI2V 文生视频 | `run_wan22_ti2v_t2v.sh` | Wan2.2-TI2V-5B |
| TI2V 图生视频 | `run_wan22_ti2v_i2v.sh` | Wan2.2-TI2V-5B |
| 图片与音频驱动视频 | `run_wan22_s2v.sh` | Wan2.2-S2V-14B |
| Animate2 | `run_wan22_animate2_distill.sh` | Wan2.2-Animate-2-14B 蒸馏权重 |

```bash
bash scripts/wan22/run_wan22_t2v.sh
```

输入、提示词、seed 和输出路径在脚本中修改；推理设置在 `--config_json` 指定的 JSON 中修改。请求默认值放在 JSON 的 `request_defaults` 子字典中，`size` 为 `[高, 宽]`。

切换到 `enable_cfg: false` 的配置时，移除脚本中的 `--negative_prompt`；服务请求也不传 `negative_prompt`，包括空字符串。

MoE 的 T2V、I2V 使用不同权重。TI2V 两种任务共用 [wan22_ti2v.json](../../configs/wan22/wan22_ti2v.json)。使用 RTX 4090 时，将 `cpu_offload` 和 `vae_offload_cache` 设为 `true`，并将 `self_attn_1_type` 和 `cross_attn_1_type` 都设为 `"flash_attn2"`。

### AMD ROCm MIOpen Conv3D 调优

Wan2.2 I2V 可以将 VAE 卷积的搜索结果写入可复用的 MIOpen user DB。两次运行必须使用同一个 `MIOPEN_USER_DB_PATH`。第一次执行 exhaustive search，耗时会明显更长；后续运行直接复用生成的数据库：

```bash
export model_path=/path/to/Wan2.2-I2V-A14B
export MIOPEN_USER_DB_PATH="$HOME/.cache/lightx2v/miopen/wan22_moe_i2v"

bash scripts/platforms/amd_rocm/run_wan22_moe_i2v_miopen.sh tune
bash scripts/platforms/amd_rocm/run_wan22_moe_i2v_miopen.sh run
```

两个模式都会启用 PyTorch 的 cuDNN 兼容后端，在 ROCm 上该后端会调用 MIOpen。只有 `tune` 会设置 `MIOPEN_FIND_ENFORCE=3`，`run` 会明确清除该变量。更换 GPU 架构、MIOpen 版本、帧数或分辨率后，如需重新调优，先删除数据库目录再执行 `tune`。

Animate2 直接接收参考图片和驱动视频。在 [单卡配置](../../configs/wan22/animate/wan22_animate2_distill.json) 中填写各组件的权重路径。

## 服务

选择一个 MoE T2V 服务入口，默认端口为 8000，单卡与 TP4 共用 `server/post_t2v.py`：

| 卡数 | 启动脚本 |
| --- | --- |
| 单卡 | `server/start_server_t2v.sh` |
| TP4 | `server/start_server_t2v_tp.sh` |

```bash
# 终端 1：启动服务
bash scripts/wan22/server/start_server_t2v.sh
```

```bash
# 终端 2：模型加载完成后提交请求
python scripts/wan22/server/post_t2v.py
```

I2V、FLF2V 将单卡服务的 `model_path`、`--task`、`--config_json` 改为对应离线脚本的设置，分别使用 `scripts/wan/server/post_i2v.py`、`post_flf2v.py`。任务在服务启动时确定。TI2V 还需设置 `--model_cls wan2.2`，使用对应权重和共用 JSON。

客户端修改 `url` 和 `message`。图片可传 Base64 或服务端可访问的绝对路径，输出位置通过 `save_result_path` 设置。

### Reuse

在 MoE T2V 或 I2V 基础 JSON 中添加 `"enable_reuse": true` 和 `"reuse_cache_path": "save_results/reuse_cache/wan22_moe_i2v"`。各任务使用独立的缓存目录。重启单卡服务，在客户端 `message` 中添加 `reuse`。

首次请求 `reuse=False`，复用输入编码时 `reuse=True`。提示词、帧数、尺寸及 I2V 图片路径和内容保持一致，可修改 seed；更换输入先用 `False`。

## 多卡

四卡 TP 示例使用 [wan22_t2v_tp.json](../../configs/wan22/wan22_t2v_tp.json)：

```bash
bash scripts/wan22/run_wan22_t2v_tp.sh
```

`CUDA_VISIBLE_DEVICES`、`torchrun --nproc_per_node` 与所选 JSON 保持一致。TP／CFG／SP 组合的进程数为 `tensor_p_size × cfg_p_size × seq_p_size`，未设置的维度按 1 计算；Ulysses 卡数须整除模型注意力头数。

Animate2 的 [八卡脚本](inference/run_wan22_animate2_distill_8gpu.sh) 使用 [SP8 配置](../../configs/wan22/animate/wan22_animate2_distill_8gpu.json)。

## 进阶功能

进阶脚本位于 `inference/`，通过 `--config_json` 选择其他配置。蒸馏、LoRA 和量化配置需填写匹配的本地权重路径。

### Compile

在 MoE T2V 或 I2V 基础 JSON 中添加 `"use_compile": true` 开启编译，添加 `"warmup": true` 开启启动预热。使用服务时，修改配置后需重启。

### 蒸馏

[离线蒸馏配置](../../configs/distill/wan22/) 对应 [inference/distill/](inference/distill/) 中的脚本。T2V 的 `run_wan22_t2v_distill.sh` 默认使用 LoRA，I2V 的 `run_wan22_i2v_distill.sh` 默认使用完整蒸馏权重。切换权重形式时，修改脚本的 `--config_json`。

| 权重形式 | T2V 配置 | I2V 配置 |
| --- | --- | --- |
| 完整蒸馏权重 | [wan22_t2v_distill.json](../../configs/distill/wan22/wan22_t2v_distill.json) | [wan22_i2v_distill_model.json](../../configs/distill/wan22/wan22_i2v_distill_model.json) |
| LoRA | [wan22_t2v_distill_lora.json](../../configs/distill/wan22/wan22_t2v_distill_lora.json) | [wan22_i2v_distill_with_lora.json](../../configs/distill/wan22/wan22_i2v_distill_with_lora.json) |
| NVFP4 + 稀疏注意力 | [wan22_t2v_distill_nvfp4_sparse_attn.json](../../configs/wan22/nvfp4/wan22_t2v_distill_nvfp4_sparse_attn.json) | [wan22_i2v_distill_nvfp4_sparse_attn.json](../../configs/wan22/nvfp4/wan22_i2v_distill_nvfp4_sparse_attn.json) |

单卡 NVFP4 推理复用上面的 T2V 或 I2V 蒸馏脚本。选择表中的稀疏注意力配置，填写高、低噪声 NVFP4 权重路径，并安装支持 SM120 NVFP4 的 [CUDA 扩展](../../lightx2v_kernel/nvidia/cuda/README.md)。

其他蒸馏入口也位于 `inference/distill/`：

| 任务／权重形式 | 脚本 |
| --- | --- |
| [FLF2V 完整蒸馏权重](../../configs/distill/wan22/wan22_flf2v_distill.json) | `run_wan22_flf2v_distill.sh` |
| T2V LoRA，CFG2 × SP4 | `run_wan22_t2v_distill_lora_4step_cfg_ulysses.sh` |

I2V 完整权重或 LoRA 使用 CFG2 × SP4 时，在对应单卡 JSON 中修改或添加：

```json
{
  "enable_cfg": true,
  "parallel": {
    "seq_p_size": 4,
    "seq_p_attn_type": "ulysses",
    "cfg_p_size": 2
  }
}
```

设置八张 GPU，将 `python -m lightx2v.infer` 改为 `torchrun --nproc_per_node=8 -m lightx2v.infer`。这些设置会同时开启 CFG 和并行推理，其他权重、采样设置沿用所选模型。

### RTX 4090D 配置

在对应脚本中设置 `--config_json` 和本地权重路径。完整蒸馏权重使用各自的高噪声、低噪声文件。第一代 Animate 的 [4090D 脚本](run_wan22_animate.sh) 需要 Wan2.2-Animate-14B 和四步 LoRA。脚本通过 `--mode retarget` [准备条件视频](../../tools/preprocess/wan_animate/SKILL.md)，推理时传入原参考图。

| 任务 | 配置 | 卡数 | 步数 |
| --- | --- | --- | --- |
| Animate | [wan22_animate_4090d.json](../../configs/wan22/4090/wan22_animate_4090d.json) | 1 | 4 |
| Animate2 | [wan22_animate2_distill_4090d.json](../../configs/wan22/4090/wan22_animate2_distill_4090d.json) | 8 (TP8) | 10 |
| FLF2V | [wan22_flf2v_distill_4090d.json](../../configs/wan22/4090/wan22_flf2v_distill_4090d.json) | 1 | 4 |
| I2V | [wan22_i2v_distill_4090d.json](../../configs/wan22/4090/wan22_i2v_distill_4090d.json) | 1 | 4 |
| T2V | [wan22_t2v_distill_4090d.json](../../configs/wan22/4090/wan22_t2v_distill_4090d.json) | 1 | 4 |

RTX 4090D 的 Animate2 配置使用 TP8 和 `sgl-kernel`，需要支持该算子的部署环境。使用当前主分支时请选择上文的单卡或八卡 SP8 配置。

### 其他示例

下表路径相对 `inference/`：

| 功能 | 入口 |
| --- | --- |
| S2V 姿态视频输入 | `run_wan22_s2v_pose_audio.sh` |
| CUDA RainFusion 四卡 | `distill/run_wan22_i2v_distill_4step_ulysses_rainfusion.sh` |
| 昇腾 INT8 + RainFusion 两卡 | `distill/run_wan22_i2v_distill_int8_4step_ulysses_npu.sh` |
| NVFP4 + 稀疏注意力，八卡 | [T2V](inference/nvfp4/run_wan22_t2v_nvfp4_sp_parallel.sh) · [I2V](inference/nvfp4/run_wan22_i2v_nvfp4_sp_parallel.sh) |

RainFusion、NPU、NVFP4 示例保留各自的算子和通信设置，需使用匹配的硬件与依赖；NPU 脚本通过 `ASCEND_RT_VISIBLE_DEVICES` 选择设备。

## Python API 示例

生成器创建、配置优先级、卸载和多次生成见 [Python API 指南](../../docs/ZH_CN/source/getting_started/python_api.md)。
安装后，修改所选文件中的路径，从仓库根目录运行。各示例保留各自的模型、采样和注意力设置；
改用 Shell 入口的 JSON 属于显式切换配置。

| 用法 | Python 入口 |
| --- | --- |
| MoE T2V | [wan22_t2v.py](inference/wan22_t2v.py) |
| MoE I2V + offload | [wan_i2v.py](inference/wan_i2v.py) |
| MoE I2V distilled | [wan_i2v_distilled.py](inference/distill/wan_i2v_distilled.py) |
| MoE I2V distilled LoRA | [wan_i2v_with_distill_loras.py](inference/distill/wan_i2v_with_distill_loras.py) |
| TI2V 5B | [wan22_ti2v_5b.py](inference/wan22_ti2v_5b.py) |

MoE 量化推理需要匹配的高噪声、低噪声 DiT 权重；量化 T5 使用 `t5_quantized_ckpt`。
在所选 JSON 中填写本地文件路径。需要 CPU offload 时设置 `cpu_offload` 和支持的
`offload_granularity`，见[参数卸载](../../docs/ZH_CN/source/deploy_guides/for_low_resource.md)。
