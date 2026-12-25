# LightX2V RL

LightX2V 的图像与视频强化学习模块，与 `lightx2v_train` 并列。图像训练支持 DiffusionART、LongCat-Geo、Flow-GRPO 等配方，可通过 Diffusers 和 DDP 独立运行。视频和蒸馏模型配方复用固定版本的 verl-omni 完成分布式调度、训练和权重同步。

| 能力 | 支持范围 |
| --- | --- |
| 算法 | CPS、Flow-GRPO、Geo-FSRL；Geo 对应 FewStepRL 中的 IMMB |
| 图像模型 | Qwen-Image-2.1-Turbo（T2I、单参考图 I2I），Qwen-Image-2512（多步 T2I LoRA），Z-Image-Turbo（少步 T2I LoRA），SDXL Base 1.0（DiffusionART T2I LoRA） |
| 视频模型 | Wan2.1 单 transformer T2V，使用完整 Diffusers 格式权重 |
| Reward | HPSv2.1、HPSv3、HPSv3++、VideoAlign、UnifiedReward-Edit-qwen35-9b、T2I Responses API、PickScore |
| 可选评测 | 官方 GenEval（T2I） |
| 训练后端 | verl-omni / FSDP2，Qwen-Image-2512 和 Z-Image-Turbo 使用 Diffusers / DDP。均支持独立 HTTP reward 服务 |

Qwen 使用官方 Diffusers pipeline，Wan rollout 复用 vLLM-Omni。原版 Qwen-Image-2512 的多步 T2I LoRA 训练另见 [Qwen-Image-2512 多步训练](#qwen-image-2512-多步训练)。LightX2V 原生加速推理后端、Wan2.2 双专家和 H3 尚需适配。

本文所有命令均在 **LightX2V 仓库根目录**执行，即包含 `lightx2v_rl/` 与 `third_party/` 的目录；仓库目录可以任意命名。配置中的本地资源路径相对仓库根目录解析。安装与启动命令使用 Bash。

[环境准备](#环境准备) · [模型与数据](#模型与数据) · [Reward 服务](#reward-服务) · [训练](#训练) · [日志与监控](#日志与监控) · [开发](#开发) · [常见问题](#常见问题)

## 环境准备

### 系统要求

- Linux、可用的 NVIDIA GPU 和与所安装 PyTorch / vLLM CUDA runtime 兼容的驱动。
- 推荐 Python 3.12；完整 verl-omni 训练运行时要求 Python ≥ 3.11。
- Git、curl、C/C++ 编译工具及与解释器匹配的 Python 开发头文件。
- 本地 UnifiedReward 每个实例需要一张支持原生 BF16 的 CUDA GPU。

GPU 数量、显存需求由模型、分辨率、batch 和评分服务决定。后文的单机与五节点配置是部署示例，不是安装环境的前提。驱动、CUDA 与容器的版本要求参见所固定版本的 [verl-omni 安装说明](../third_party/verl-omni/docs/start/install.md)；不同虚拟环境的 CUDA runtime 可能不同，需分别检查。

以 Ubuntu 24.04、系统 Python 3.12 为例，在容器内安装系统依赖：

```bash
apt-get update
apt-get install -y --no-install-recommends \
  python3.12 python3.12-dev python3-pip \
  git curl build-essential ca-certificates

python3.12 --version
nvidia-smi
```

其他发行版安装对应的软件包。使用其他 Python 版本时，开发头文件必须与解释器一致。系统依赖应预装到公共镜像，或在每个运行服务的节点安装；共享虚拟环境不包含这些系统依赖。

### 目录与缓存

模型、reward、数据和运行输出统一通过本模块下的目录访问：

```text
仓库根目录/
├── third_party/verl-omni/     # 固定版本的 submodule
└── lightx2v_rl/
    ├── .venv-rl/             # 训练与 rollout 环境
    ├── .venv-reward/         # 可选：HPSv3 / VideoAlign 环境
    ├── .venv-unifiedreward/  # 可选：UnifiedReward 环境
    ├── models/              # 生成模型、rewards/ 与下载缓存；可为软链接
    ├── data/                # 原始数据入口与适配后的清单
    └── outputs/             # 安装日志、训练日志、验证结果与 checkpoint
```

推荐将大文件放在共享存储，通过**相对软链接**接入。以下示例让模型实体保存在仓库同级的 `models/`；已有有效目录或链接时直接复用：

```bash
set -euo pipefail
mkdir -p ../models lightx2v_rl/data lightx2v_rl/outputs/setup
if [[ ! -e lightx2v_rl/models && ! -L lightx2v_rl/models ]]; then
  ln -s ../../models lightx2v_rl/models
fi
test -d lightx2v_rl/models

RL_MODELS_DIR="$(cd lightx2v_rl/models && pwd)"
export UV_CACHE_DIR="$RL_MODELS_DIR/.uv-cache"
export PIP_CACHE_DIR="$RL_MODELS_DIR/.pip-cache"
export HF_HOME="$RL_MODELS_DIR/.hf-runtime"
mkdir -p "$UV_CACHE_DIR" "$PIP_CACHE_DIR" "$HF_HOME"
```

在同一终端继续执行安装命令。缓存路径在运行时展开，避免安装脚本切换目录后写入其他位置，不包含固定挂载路径。新终端需要重新设置这些变量。模型下载脚本直接写入 `models/`，不使用 Hugging Face 默认权重缓存。

数据也可以按数据集分别建立相对软链接。迁移工作目录时保持链接与目标的相对关系。`weights/` 是旧 reward 路径的兼容入口，新配置统一使用 `models/rewards/`。

### Python 环境划分

训练和评分模型采用独立的 Python 环境，默认通过 HTTP 通信。只安装任务需要的 reward 环境。

| 环境 | 用途 | 依赖定义 |
| --- | --- | --- |
| `.venv-rl` | Ray、Actor、reference、rollout、评分客户端 | 固定 verl-omni + [模型依赖覆盖](requirements/qwen_image21.txt) |
| `.venv-reward` | HPSv3 / VideoAlign 服务 | [reward.txt](requirements/reward.txt)：Torch 2.8.0、Transformers 4.51.3、PEFT 0.17.0 |
| `.venv-unifiedreward` | UnifiedReward-Edit 本地评分 | [unifiedreward.txt](requirements/unifiedreward.txt)：PyTorch 2.11.0、Transformers 5.5.4 |

脚本显式选择目标解释器，无需激活环境。多机共享环境时，在一台兼容的 GPU 节点安装一次，其余节点复用；节点须使用兼容镜像、相同的共享挂载路径及可用的基础 Python。不要向正在被训练使用的环境安装包，也不要让多个节点同时修改同一环境。

### 安装训练环境

先检查 uv；镜像未提供时安装到本模块的工具目录：

```bash
if ! command -v uv >/dev/null 2>&1; then
  python3.12 -m pip install --target lightx2v_rl/.bootstrap-tools uv
  export PATH="$PWD/lightx2v_rl/.bootstrap-tools/bin:$PATH"
fi
uv --version

git submodule update --init third_party/verl-omni
```

使用父仓库记录的 submodule 版本。当前完整 GPU 安装入口为 `setup_qwen21_env.sh`：它安装公共 verl-omni / vLLM-Omni 训练栈、本模块，以及 QwenImage21 所需的依赖覆盖；Wan 适配也复用这套训练环境。

```bash
(
  set -euo pipefail
  if [[ ! -e lightx2v_rl/.venv-rl && ! -L lightx2v_rl/.venv-rl ]]; then
    uv venv --python "$(command -v python3.12)" --seed lightx2v_rl/.venv-rl
  fi
  bash lightx2v_rl/scripts/setup/setup_qwen21_env.sh \
    2>&1 | tee lightx2v_rl/outputs/setup/install_training.log
)
```

在 GPU 节点执行；脚本会检查 CUDA 和官方 QwenImage21 导入。依赖版本以安装脚本和 requirements 为准，避免单独升级 Torch、Diffusers、Transformers 或 vLLM，破坏组合兼容性。仅 `pip install -e lightx2v_rl` 不会安装完整训练栈。

安装脚本还会运行 `prepare_verl_omni.py`，应用本模块维护的通用接口补丁。准备完成后可只读检查：

```bash
lightx2v_rl/.venv-rl/bin/python \
  lightx2v_rl/scripts/setup/prepare_verl_omni.py --check
```

训练依赖这些补丁；`--check` 只验证、不修改文件，无需每个 iter 执行。首次准备或补丁更新后，可去掉 `--check` 应用补丁。submodule 中由此产生的工作区差异应保留。

### 安装可选 reward 环境

需要 HPSv3 或 VideoAlign 时执行：

```bash
(
  set -euo pipefail
  REWARD_PYTHON_VERSION="$(command -v python3.12)" \
  REWARD_BOOTSTRAP_PYTHON="$(command -v python3.12)" \
    bash lightx2v_rl/scripts/setup/setup_reward_env.sh \
    2>&1 | tee lightx2v_rl/outputs/setup/install_reward.log
)
```

需要 UnifiedReward-Edit 时执行：

```bash
(
  set -euo pipefail
  LIGHTX2V_SETUP_PYTHON="$(command -v python3.12)" \
    bash lightx2v_rl/scripts/setup/setup_unifiedreward_env.sh \
    2>&1 | tee lightx2v_rl/outputs/setup/install_unifiedreward.log
)
```

两者使用系统 Python 创建独立环境，优先通过 uv 安装，不依赖系统 `ensurepip`。仅部署 reward 服务时，准备好系统依赖、目录、缓存和 uv 后即可安装，无需先安装训练栈。安装完成只表示 Python 依赖就绪；模型权重需另行准备，服务也需单独启动。Qwen 默认配方同时使用 UnifiedReward 和 HPSv3，因此需要两套 reward 环境。

### 验证环境

在 GPU 节点执行。下面检查所有已创建的环境，未安装的可选环境会跳过：

```bash
set -euo pipefail
for RL_ENV in .venv-rl .venv-reward .venv-unifiedreward; do
  [[ -d "lightx2v_rl/$RL_ENV" ]] || continue
  "lightx2v_rl/$RL_ENV/bin/python" - <<'PY'
import sys
import torch
import transformers

print("Python:", sys.executable)
print("Torch:", torch.__version__, "CUDA runtime:", torch.version.cuda)
print("Transformers:", transformers.__version__)
print("CUDA:", torch.cuda.is_available(), "GPU count:", torch.cuda.device_count())
assert torch.cuda.is_available(), "CUDA unavailable"
PY
done

lightx2v_rl/.venv-rl/bin/python -m lightx2v_rl.train --config wan_geo --check-config
lightx2v_rl/.venv-rl/bin/python -m lightx2v_rl.train \
  --config qwen_image21_turbo_geo --check-config
```

`--check-config` 检查配置约束，不加载真实模型；开始训练前仍需准备权重、数据和评分服务。

## 模型与数据

### 资源约定

| 资源 | 默认入口，相对仓库根目录 |
| --- | --- |
| 生成模型 | `lightx2v_rl/models/<模型名>/` |
| HPSv2.1 | `lightx2v_rl/models/rewards/hpsv2.1/HPS_v2.1_compressed.pt` |
| HPSv3 | `lightx2v_rl/models/rewards/hpsv3/` |
| HPSv3++ | `lightx2v_rl/models/rewards/hpsv3_plus_plus/` |
| VideoAlign | `lightx2v_rl/models/rewards/videoalign/` |
| UnifiedReward-Edit | `lightx2v_rl/models/rewards/unifiedreward/` |
| 原始数据 / 适配后数据 | `lightx2v_rl/data/<数据集名>/` |

入口可以指向共享目录中的完整资源。下载与迁移工具生成的 `download-manifest.json` / `reward-assets.json` 用于启动前校验，应与权重一起保留。虚拟环境、模型、数据与运行输出均不提交到 Git。

### 生成模型与 UnifiedReward

提供 Qwen-Image-2.1-Turbo 和 UnifiedReward-Edit 的固定版本下载器，可续传并校验已有文件：

```bash
python3 lightx2v_rl/scripts/assets/download_qwen21_assets.py \
  --models qwen unifiedreward --connections 8
```

按需将 `--models` 改成 `qwen` 或 `unifiedreward`。默认分别保存到 `models/Qwen-Image-2.1-Turbo/`、`models/rewards/UnifiedReward-Edit-qwen35-9b/`，这里的 `models/` 指模块资源目录。下载 UnifiedReward 后建立服务使用的别名：

```bash
if [[ ! -e lightx2v_rl/models/rewards/unifiedreward && \
      ! -L lightx2v_rl/models/rewards/unifiedreward ]]; then
  ln -s UnifiedReward-Edit-qwen35-9b lightx2v_rl/models/rewards/unifiedreward
fi
```

也可设置 `LIGHTX2V_UNIFIEDREWARD_MODEL` 指向另一个已校验的本地快照。Wan 权重需另行准备完整 Diffusers 目录，包含模型配置、文本编码器和 VAE；训练时用 `actor_rollout_ref.model.path` 指定。

### HPS / VideoAlign 资产

HPSv2.1 使用 [xswu/HPSv2](https://huggingface.co/xswu/HPSv2) 发布的完整 ViT-H/14 checkpoint。单独部署原版 HPSv3 时，可直接使用 `hpsv3/HPSv3.safetensors` 和 `hpsv3/base_model/` 下的 Qwen2-VL-7B-Instruct 配置与 tokenizer。原版 HPSv3 checkpoint 已包含完整基座权重。

HPSv3++ 使用 [Junjun2333/HPSv3-PlusPlus](https://huggingface.co/Junjun2333/HPSv3-PlusPlus) 的 `hpsv3++.pth`，基座 Qwen3-VL-8B-Instruct 放在 `hpsv3_plus_plus/base_model/`。将 [官方推理源码](https://github.com/PlantPotatoOnMoon/HPSv3-PlusPlus/tree/b8e6372f4782f61d0137072833e2ad25836bda8f) 解压或检出到 `hpsv3_plus_plus/source/`，使 `source/hpsv3/model/qwen3vl_rm.py` 可读。

#### HPSv3 / VideoAlign 联合资产

服务读取包含 checkpoint、基座、tokenizer 和 `reward-assets.json` 的自包含 bundle。已有 bundle 可以直接复制或通过目录软链接接入，运行时不依赖 FewStepRL 仓库。

从已有 FewStepRL 资源整理 bundle 时，使用本地迁移工具：

```bash
python3 lightx2v_rl/scripts/assets/prepare_reward_assets.py \
  --source-root ../FewStepRL \
  --hf-cache ../models/.hf-runtime/hub
```

示例参数需替换成实际的相对目录。该工具**不下载权重**：源仓库需包含 VideoAlign checkpoint，本地 HF 缓存需包含 HPSv3 checkpoint、Qwen2-VL-7B 和 Qwen2-VL-2B 基座；可先加 `--dry-run` 查看缺失资源。默认产物位于 `lightx2v_rl/models/rewards/fewstep/`，当前 bundle 校验要求包含 HPSv3 与 VideoAlign 两套资产，服务可只加载其中一种。

准备好 bundle 后，首次建立默认入口：

```bash
for RL_REWARD_ENTRY in hpsv3 videoalign reward-assets.json; do
  if [[ ! -e "lightx2v_rl/models/rewards/$RL_REWARD_ENTRY" && \
        ! -L "lightx2v_rl/models/rewards/$RL_REWARD_ENTRY" ]]; then
    ln -s "fewstep/$RL_REWARD_ENTRY" "lightx2v_rl/models/rewards/$RL_REWARD_ENTRY"
  fi
done
python3 lightx2v_rl/scripts/assets/prepare_reward_assets.py --check
```

自定义 bundle 位置时，设置 `LIGHTX2V_RL_REWARD_ASSETS` 指向包含 `reward-assets.json`、`hpsv3/` 和 `videoalign/` 的目录。相对路径按仓库根目录解释。`--check --verify-hashes` 可进一步校验全部文件内容。

若使用仓库同级 `models/` 的共享布局，且两套评分模型的 bundle 与 UnifiedReward 均已准备，可用 `scripts/assets/link_reward_weights.py` 统一建立上述别名及旧 `weights/` 兼容链接，随后用 `--check` 验证。该工具要求全部目标已存在，不作为仅安装一种 reward 的前置步骤。

### 数据准备

数据清单通过 `data.train_files`、`data.val_files` 配置，适配器通过 `data.custom_cls` 选择。自定义数据集应明确 prompt、任务类型、参考图/视频和 reward 所需元数据。

SDXL Base 1.0、Z-Image-Turbo 和 Qwen-Image-2512 的 T2I 配方统一使用 DiffusionART 固定版本的 GenEval 数据。运行以下命令下载、校验并生成清单。多节点训练时，两台机器都需要能读取生成的文件。

```bash
python3 lightx2v_rl/scripts/assets/prepare_diffusionart_geneval.py
```

训练集 `lightx2v_rl/data/diffusionart_geneval/train.jsonl` 有 50,000 条记录。验证集 `val.jsonl` 有 2,212 条记录，对应 553 个不同提示词，每个提示词出现 4 次。评测使用原始顺序和标注，可视化按提示词去重。训练和评测使用的 reward 由所选配方决定。[DiffusionART 数据版本](https://huggingface.co/datasets/vanzl/DiffusionART-Prompts/tree/9d947fb510d67a8e5334ec1d8c7d8927f7658c08)

Qwen-Image-2.1-Turbo 的 T2I / I2I 配方提供 OpenGPT-4o-Image 适配器。以下示例假设原始数据保存在仓库同级目录：

```bash
test -d ../OpenGPT-4o-Image
if [[ ! -e lightx2v_rl/data/OpenGPT-4o-Image && \
      ! -L lightx2v_rl/data/OpenGPT-4o-Image ]]; then
  ln -s ../../../OpenGPT-4o-Image lightx2v_rl/data/OpenGPT-4o-Image
fi
lightx2v_rl/.venv-rl/bin/python lightx2v_rl/scripts/assets/prepare_opengpt4o.py \
  --validation-size 256 --seed 42
```

输出 `data/opengpt4o/train.jsonl`、`val_t2i.jsonl`、`val_i2i.jsonl` 及数据审计信息。划分按关联 prompt 和图像分组，减少训练/验证泄漏；默认联合训练只使用 T2I 与单参考图 I2I，多参考图样本单独保存。已有清单可直接复用，恢复训练时应保持清单和 sampler 配置一致。

对于上述共享布局，也可用 `scripts/assets/link_resources.py` 同时建立模型和原始数据链接；该工具要求两个源目录均已存在。它只建立入口，不下载或重新划分数据。

## Reward 服务

| Reward | 输入 | 可用指标 / 能力 |
| --- | --- | --- |
| HPSv2.1 | 图像或视频帧 + 文本 | `hpsv2_1`，ViT-H/14 余弦分数 |
| HPSv3 | 图像或视频帧 + 文本 | `hpsv3_standard`、`hpsv3_general`、`hpsv3_percentile` |
| HPSv3++ | 图像或视频帧 + 文本 | `hpsv3_plus_plus`，FiLM 条件化后的 μ |
| VideoAlign | 视频 + 文本 | `videoalign_mq` 运动质量、`videoalign_ta` 文本对齐、`videoalign_vq` 视觉质量 |
| UnifiedReward-Edit-qwen35-9b | prompt + 生成图；编辑时附一张参考图 | T2I 对齐/一致性/风格；I2I 编辑成功/内容保留 |

HPS 的视频用法是逐帧评分。HPSv3 `standard` 用原始 prompt，`general` 用固定文本 `A high-quality image`，两者取所有帧的均值。`percentile` 用原始 prompt，取最高的 30% 帧分数做均值，至少取一帧。HPSv2.1 和 HPSv3++ 都使用原始 prompt 并取帧均值。HPSv3++ 的归一化迭代条件 `hps_iteration` 可显式设为 `[0,1]` 内的值，默认 `0.0`。

训练时可选 `--reward-config hpsv2_1`、`hpsv3` 或 `hpsv3_plus_plus`，选中的 HPS 模型作为单项 reward。`hpsv3` 对图像默认选 `standard`，对视频默认选 `general`。也可以用对应指标名显式选择 HPSv3 的模式。图像组合配方可通过 `hps_metric` 覆盖版本或模式。

HPSv2.1 和原版 HPSv3 使用 `setup_reward_env.sh` 建立的环境。HPSv3++ 使用独立环境。以下命令启动 HPSv3++ 服务，另外两个版本使用 `--models hpsv2_1` 或 `--models hpsv3`。

```bash
bash lightx2v_rl/scripts/setup/setup_reward_env.sh hpsv3_plus_plus
CUDA_VISIBLE_DEVICES=0 bash lightx2v_rl/scripts/rewards/start_reward_server.sh \
  --models hpsv3_plus_plus --hps-device cuda:0 --port 8791
```

HPSv3 / VideoAlign 服务示例：

```bash
# 一个服务、两张 GPU，分别加载 HPSv3 和 VideoAlign。
CUDA_VISIBLE_DEVICES=0,1 bash lightx2v_rl/scripts/rewards/start_reward_server.sh \
  --models hpsv3,videoalign --hps-device cuda:0 --videoalign-device cuda:1 \
  --host 0.0.0.0 --port 8791
```

仅需要一种时，将 `--models` 改成 `hpsv3` 或 `videoalign`，并选择对应设备。默认使用 SDPA，无需额外安装 FlashAttention。健康检查：

```bash
lightx2v_rl/.venv-rl/bin/python -m lightx2v_rl.rewards.client \
  --endpoint http://127.0.0.1:8791
```

UnifiedReward-Edit 服务示例：

```bash
CUDA_VISIBLE_DEVICES=2 LIGHTX2V_UNIFIEDREWARD_HOST=0.0.0.0 \
  bash lightx2v_rl/scripts/rewards/start_unifiedreward_server.sh
```

默认端口 8792，服务模型名 `UnifiedReward`。可通过 `LIGHTX2V_UNIFIEDREWARD_PORT` 指定端口，每个实例使用一张 GPU。可用 `curl --fail http://127.0.0.1:8792/health` 检查服务。

这个 HPSv3 / VideoAlign 部署示例将训练与评分放在不同 GPU。脚本不会自动为 Ray 预留评分卡。远端客户端使用服务节点的实际地址，`0.0.0.0` 仅用于监听。一个 HPSv3 / VideoAlign 实例串行处理评分，可增加独立实例扩容。

评分组合由配方控制：

- Qwen 默认 `UnifiedReward_normalized + 0.5 × HPSv3_standard_raw`，同一图像的两项评分并发请求。0.5 是乘数，不代表固定贡献比例。T2I 的三个 1–5 分维度归一化为 `(均值 - 1) / 4`，I2I 的两个 0–25 分维度归一化为 `均值 / 25`。
- Wan 可选 `--reward-config hpsv3`、`videoalign`、`hpsv3_videoalign`。默认聚合为 `sum(weight_i × reward_i) / 指标数量`，VideoAlign 保留 checkpoint 的 z-score 标准化。

以上组合分数用于 reward 日志和 eval，训练默认采用 FewStepRL 的逐 reward advantage：每项未乘权重的分数先减去当前输入候选组的均值，再除以该项在本轮所有候选组中的最大标准差加 `epsilon`，最后按权重求和。这样先处理各项 reward 的尺度差异，再表达权重偏好；合并后不再次标准化，进入 policy loss 时仍按 `adv_clip_max` 裁剪。

```yaml
algorithm:
  weight_advantages: true
  reward_advantage:
    normalization: max_group_std
    epsilon: 0.0001
```

`normalization` 也可设为 `group`（各组自己的标准差）或 `global`（该项在本轮所有样本的标准差），三者都减去当前组的均值。`algorithm.norm_adv_by_std_in_grpo=false` 时仅做组内中心化。启动命令追加 `algorithm.weight_advantages=false` 可恢复先合成 scalar reward、再计算 GRPO advantage 的路径；该路径继续使用原有 `algorithm.global_std` 设置。

Qwen 的训练分量为 `unifiedreward_normalized` 和 `hps_calibrated`：UR 保持 `[0,1]` 归一化，HPS 使用 `(raw - hps_offset) / hps_scale`，默认即原始分数。两个分量各自计算 advantage 后，以 `1.0` 和 `0.5` 合并，HPS 权重仅应用一次。Wan 使用各指标的 `*_raw` 分量；这里的 raw 指未乘组合权重，VideoAlign 已有的 checkpoint 标准化仍然保留。内置配方中的 advantage 权重引用 reward 权重，修改 `reward.custom_reward_function.reward_kwargs` 下的对应权重即可同步调整；权重为零的项不参与 advantage，激活项缺失或分数非有限时直接报错。自定义 reward 需在 `algorithm.reward_advantage.weights` 中显式配置未加权分量名称及权重。

切换 advantage 策略不会改变原始 reward 日志、组合总分或 eval 的评分口径。评分失败或非有限结果会报错；UnifiedReward 有限的越界分数会先按量表裁剪，并保留原始值和裁剪指标。具体权重、指标与 endpoint 见 [Qwen 配置](lightx2v_rl/configs/qwen_image21_turbo/base.yaml) 和 [视频 reward 配置](lightx2v_rl/configs/rewards/)。

## 训练

### 配置入口

```bash
lightx2v_rl/.venv-rl/bin/python -m lightx2v_rl.train \
  --config qwen_image21_turbo_geo --print-config
```

`--config` 接受内置配方名或 YAML 路径，后接普通 `key=value` 覆盖，不使用 Hydra 的 `+` / `~` 前缀。切换算法时选择完整配方，保持 Actor、rollout 与 loss 参数一致。

| 模型 | Geo | CPS | Flow-GRPO |
| --- | --- | --- | --- |
| Qwen-Image-2.1-Turbo | `qwen_image21_turbo_geo` | `qwen_image21_turbo_cps` | `qwen_image21_turbo_flow_grpo` |
| Wan2.1 T2V | `wan_geo` | `wan_cps` | `wan_flow_grpo` |

默认训练 5000 iter，每 20 iter 验证一次，分别通过 `trainer.total_training_steps` 和 `trainer.test_freq` 调整。Qwen 默认训练前也验证，T2I / I2I 按 batch 1:1 交替；一个 iter 只处理一种任务。训练使用所选随机 bridge，验证使用确定性生成路径。

Qwen 训练默认开启 `actor_rollout_ref.rollout.pipeline.init_same_noise=true`：同一输入（prompt 与参考图）的候选共享初始噪声，各候选的 bridge 转移噪声保持独立，适用于 Geo、CPS 和 Flow-GRPO。开启时需配置 `actor_rollout_ref.rollout.seed`（默认 42），初始 seed 由它与训练步、任务、样本标识派生，不依赖 worker 分配；初始 latent 仍由官方 pipeline 生成。使用随机训练步选择时，同组也共享该步的位置。验证继续使用原有固定 seed 和官方确定性生成路径。设为 `false` 可恢复各候选独立初始噪声的行为。

### Qwen-Image-2512 多步训练

通过 `python -m lightx2v_rl.train --config qwen_image_2512_<算法>` 启动。配方覆盖 [DiffusionART 论文第 5.1 节](https://arxiv.org/html/2610.12572v1#S5.SS1) 的图像算法。

| 算法后缀 | 采样与训练目标 |
| --- | --- |
| `flow_grpo` | Flow-GRPO SDE，按 prompt 归一化的 advantage 和裁剪策略比率 |
| `flow_grpo_fast` | 连续窗口使用 CPS 随机转移，窗口外用 ODE |
| `dancegrpo` | DanceGRPO 随机转移，同 prompt 共享初始噪声，各轨迹独立选择重放步 |
| `flow_dppo` | Flow-GRPO SDE，按转移 KL 掩码过滤继续扩大漂移的更新 |
| `diffusionnft_on_policy` | DPM-Solver++ 生成终点，对前向加噪状态执行一次 NFT 更新 |
| `diffusionnft_ema` | EMA LoRA 生成和缓存旧预测，执行两次 NFT 更新后刷新 EMA |
| `diffusionart` | ODE 采样，按 prompt 聚合奖励协方差，做两次互斥的信赖域更新 |

DanceGRPO 有多项启用的 reward 时，先在 prompt 组内逐项中心化和标准化，再用各 reward 的配置权重融合。默认 `reward.multireward_normalization=group`，每项使用本组的总体标准差；也可设 `reward.multireward_normalization=max_group_std`，每项使用本轮所有 rank 的 prompt 组中最大的组内标准差。只启用一项 reward 时沿用标量训练路径。

这组配方使用 2512 原版权重、标量图像奖励和 BF16 LoRA。默认分辨率 512×512，每组 4 个候选、20 个去噪步。请准备完整的 `lightx2v_rl/models/Qwen-Image-2512`、上述 GenEval 清单和启用的图像评分服务。单个训练副本默认跨两张 GPU 放置 transformer，各副本通过 torchrun 做数据并行。该后端直接调用 Diffusers。

LongCat-Geo 使用 GenEval 数据集，训练和评测只算 PickScore。两台节点先将 `MASTER_ADDR` 设为 rank 0 节点的地址，再运行 `bash lightx2v_rl/scripts/train/train_qwen_image_2512_longcat_geo.sh 0 --swanlab`，第二节点传 `1`。默认每副本两卡，完整 rollout 20 步，从 `[0,2]` 选一步做 Geo 分叉和 matched 加权。SwanLab 默认项目为 `qwen-image-2512-rl`。两节点可统一设置 `QWEN_GPUS_PER_REPLICA=4`，让每副本可在四张卡上分片。

使用已有的 CUDA PyTorch ≥2.8 环境。若缺少其余依赖，在同一个环境中安装：

```bash
python -m pip install -e lightx2v_rl -r lightx2v_rl/requirements/qwen_image_2512.txt
```

在同一环境中先检查配置，再训练：

```bash
python -m lightx2v_rl.train --config qwen_image_2512_diffusionart --check-config
CUDA_VISIBLE_DEVICES=0,1 python -m lightx2v_rl.train \
  --config qwen_image_2512_diffusionart
```

也可用 `torchrun --standalone --nproc-per-node=4 -m lightx2v_rl.train` 启动 4 个副本。每个节点的进程数乘以 `training.gpus_per_replica` 须小于或等于可见 GPU 数。每个 checkpoint 包含可由 Diffusers 加载的 LoRA 和用于恢复训练的 `training_state.pt`。恢复时设置 `training.resume`，保持原模型、训练参数、数据和总进程数，并将 `training.rollouts` 设置为大于已完成的 rollout 数。

#### 使用 Responses API 做 T2I reward

Qwen-Image-2512 默认使用本地 UnifiedReward。设置 `reward.unifiedreward_backend=responses` 后，训练进程会把生成图和原始提示词发送到指定的 HTTPS Responses API。评分沿用原版 T2I 模板，归一化分数为 `(三项均分 - 1) / 4`。在此配方中设置 `reward.hps_weight=0` 即可只使用 API 分数。

在每个训练节点用 `TOKENHUB_BASE_URL` 提供服务的 HTTPS 基础地址，用 `TOKENHUB_MODEL` 提供支持图像输入的模型标识。客户端会在基础地址后追加 `/responses`。也可以在配方或启动命令中指定 `reward.unifiedreward_api_base_url` 和 `reward.unifiedreward_api_model`，每个显式配置项优先于对应的环境变量。

在训练环境中设置 `TOKENHUB_API_KEY` 或 `TOKENHUB_API_KEY_FILE`。两者都存在时优先使用前者。通过 SSH SOCKS5 出网的训练节点需启动各自可访问的隧道，安装 `lightx2v_rl[tokenhub-proxy]` 可选依赖，并把 `TOKENHUB_PROXY` 指向隧道入口，例如 `socks5h://127.0.0.1:18880`。SOCKS5 由代理侧解析目标域名。

```bash
# 将示例地址、模型标识和密钥文件路径替换为本次部署的实际值。
export TOKENHUB_BASE_URL='https://api.example.com/v1'
export TOKENHUB_MODEL='your-vision-model'
export TOKENHUB_API_KEY_FILE=/path/to/api-key.txt
# 使用 SOCKS5 时，在训练环境中安装可选依赖并设置隧道入口。
# python -m pip install -e 'lightx2v_rl[tokenhub-proxy]'
# export TOKENHUB_PROXY=socks5h://127.0.0.1:18880

CUDA_VISIBLE_DEVICES=0,1 python -m lightx2v_rl.train \
  --config qwen_image_2512_diffusionart \
  reward.unifiedreward_backend=responses reward.hps_weight=0 \
  reward.timeout_seconds=120 reward.max_concurrent_samples=4
```

并发限制按训练进程计算。连接错误和服务端临时错误会有限重试，默认最多额外尝试两次，可用 `reward.unifiedreward_api_max_retries` 调整。鉴权失败或缺少评分时，当前训练迭代报错。

### Z-Image-Turbo 少步训练

`z_image_turbo_geo` 默认使用 Geo-FSRL、512×512、每条 GenEval 提示词 4 张图。采样沿用官方 Turbo 固定 sigma 调度，关闭 CFG，执行 8 次有效去噪。其中一个非终点转移使用随机桥并做策略更新，其余转移使用 Euler。也可以选择 `z_image_turbo_cps` 或 `z_image_turbo_flow_grpo`。默认使用 Responses API 和原版 T2I 评分模板。[Z-Image-Turbo 官方模型卡](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo#-quick-start)

在已有 CUDA PyTorch 的环境中安装依赖。启动前按上一节配置 API 基础地址、模型标识和凭据。需要 SOCKS5 时也使用上一节的代理配置。

```bash
python -m pip install -e lightx2v_rl -r lightx2v_rl/requirements/z_image_turbo.txt
CUDA_VISIBLE_DEVICES=0 python -m lightx2v_rl.train --config z_image_turbo_geo
```

每个训练进程使用一张 GPU。多卡可用 `torchrun` 启动，每个进程各处理一组图，并发上限 `reward.max_concurrent_samples` 按进程生效。检查点同时保存 Diffusers LoRA 和 `training_state.pt`。续跑时用 `training.resume` 指向该状态文件，并将 `training.rollouts` 调到已完成次数之上。

#### Z-Image-Turbo · DiffusionART-Flash

两台节点先将 `MASTER_ADDR` 设为 rank 0 节点的地址，再从仓库根目录分别运行 `bash lightx2v_rl/scripts/train/train_z_image_turbo.sh 0` 和同一命令的 rank `1`。默认两节点各八卡，使用 `.venv-rl`，可覆盖 `LIGHTX2V_RL_PYTHON` 和 `MASTER_PORT`。单节点运行在命令前设置 `NNODES=1` 并使用 rank 0。

这套配置使用 GenEval 训练集、512×512、每 prompt 4 张、8 次有效 ODE 去噪，关闭 CFG。每个 rank 用同卡 PickScore 给自己生成的图片打分。每轮从前三个高噪声位置随机选两个做回放，所有 rank 共用这两个位置。用完整组的四张图计算协方差方向，再把候选对半分作两次更新。LoRA 和续跑检查点写入 `lightx2v_rl/outputs/z_image_turbo_diffusionart_flash_pickscore`。

两节点各八卡时，在 Z-Image Flash 启动命令的节点 rank 后加 `--multi-reward`。各 GPU 上的 reward 服务计算 GenEval、PickScore、CLIPScore 和 HPSv2.1，四项分数按跨 rank 的 `max_group_std` 归一化后等权融合。检查点写入 `lightx2v_rl/outputs/z_image_turbo_diffusionart_flash_multireward_geneval`。

两节点都加 `--multi-reward --swanlab` 可同步训练指标。默认项目为 `z-image-turbo-rl`，由全局 rank 0 记录四项 reward、loss、梯度范数和更新次数。

多 reward 配方在训练开始前及每 50 次成功的 optimizer update 后评测 GenEval 验证集。每条提示词按固定 seed 生成一张图，使用 CFG 1 和 8 步。SwanLab 的 `eval/validation/reward/raw/*` 按 optimizer update 记录四项分数。

每次 Z-Image eval 复用打分时生成的图片，将固定 32 条不同 prompt 的 PNG 和 `samples.json` 写入输出目录下的 `evaluation/update-*/`。图片和 prompt 保存在本地。用 `evaluation.num_visualizations=0` 关闭保存。

把启动器的节点 rank 后加上 `--algorithm longcat-geo --multi-reward --swanlab` 可跑 Z-Image LongCat-Geo。每个 prompt 组在 `[0,3]` 随机选一个 Geo 分叉步，其余去噪步走 Euler。8 步完整出图，只回放分叉步并做一次 optimizer update。所有候选位置都用 Geo 的 matched 权重，policy 使用几何因子乘 `0.5`，参考 KL 使用其平方。输出目录默认为 `lightx2v_rl/outputs/z_image_turbo_longcat_geo_matched_multireward_geneval`。

### SDXL Base 1.0 · 十六卡 RL

共用启动脚本 `train_image_16gpu.sh` 默认运行 SDXL DiffusionART 和 PickScore。Z-Image-Turbo 的多 reward 启动器和 Qwen-Image-2512 的 LongCat-Geo 启动器也会调用这个脚本。每个节点的运行日志保存在 `lightx2v_rl/outputs/<配方名>_node<rank>_<随机后缀>/`。

在两台八卡节点分别运行同一脚本。两边都将 `MASTER_ADDR` 设为 rank 0 节点的可达地址。默认端口为 `29651`，可在两边统一设置 `MASTER_PORT`。脚本优先使用 `.venv-rl/bin/python`，可通过 `LIGHTX2V_RL_PYTHON` 指定其他 CUDA Python。两台节点需要能读取仓库中的 SDXL、PickScore 和同一份 GenEval 数据清单。

```bash
export MASTER_ADDR=trainer-node-0
# rank 0
bash lightx2v_rl/scripts/train/train_image_16gpu.sh 0
# rank 1
bash lightx2v_rl/scripts/train/train_image_16gpu.sh 1
```

每个 rank 使用一张 GPU。每台节点在八张训练卡上各启动一个评分进程，节点内八个 rank 轮询本机的八个服务。所有 rank 先完成采样，再评分，再做 DDP 更新。脚本结束时关闭它启动的评分服务。训练检查点默认保存在 `lightx2v_rl/outputs/sdxl_diffusionart_pickscore`，可用 `training.output_dir=...` 改路径。脚本可追加 `--check-config` 做离线参数检查，或给两台节点传相同的 dotted overrides。

配置参照官方 SD3.5 Medium + PickScore 的公开训练候选。每轮用 64 条提示词、每条 18 张、512×512、10 步、CFG 1；在完整提示词组上做奖励协方差聚合，每组分到两个互不重叠的更新窗口。使用 FP16 AMP、LoRA rank 32 / alpha 64、AdamW LR 3e-4、参考噪声 0.8、KL 掩码阈值 1e-5 和 PickScore 原始 logit / 26，目标为 1000 次成功更新。默认每跨过 50 次更新，在 GenEval 的 2,212 条验证记录上以 40 步生成并打分；每跨过 200 次更新保存检查点。SDXL 沿用自身官方 Euler 调度，回放时把噪声预测换算到 ART 的线性速度坐标。原始训练候选的模型和提示词清单均为不同资产。[官方 DiffusionART 代码与训练候选](https://github.com/vanzll/DiffusionART/blob/f9cf46c2fb89f80a760a7f929b98c02e8363c252/configs/paper/image/sd3_pickscore_art.yaml)

要用 DiffusionART-Flash，在两台节点的命令后都加 `--flash`。默认仍生成完整 10 步，每轮从前 4 个去噪位置随机选 2 个用于两次更新。所有 rank 根据相同的训练 seed 和 rollout 序号选出同一对位置，续跑时可复现。训练日志的 `replay_positions` 从 0 编号。Flash 默认输出到 `lightx2v_rl/outputs/sdxl_diffusionart_flash_pickscore`。[官方 Flash 指南](https://github.com/vanzll/DiffusionART/blob/f9cf46c2fb89f80a760a7f929b98c02e8363c252/docs/art-flash.md)

旧启动命令可以继续传 `--geneval-data`，单 reward 运行会沿用该参数对应的输出目录。要单独生成 128 张 SDXL 官方推理样图，可在两台机器分别运行 `python lightx2v_rl/scripts/infer/run_sdxl_val128.py --node-rank 0` 和同一命令的 `--node-rank 1`。脚本从 GenEval 验证集按顺序取前 128 个不同提示词，每个生成一张 1024×1024 图像。

#### DiffusionART 四 reward

在两台节点都加 `--multi-reward` 可启用 GenEval、PickScore、CLIPScore、HPSv2.1。每轮从 GenEval 训练集采样 48 组、每组 24 张图。GenEval 使用训练的 dense score，准确率单独记录。四项按 `1, 26, 30, 1` 除法缩放，再按同一 prompt 分别用总体标准差加 `1e-4` 标准化，等权平均后计算协方差方向。训练与验证日志的 `reward` 是四项缩放分数之和。[官方四 reward 配方](https://github.com/vanzll/DiffusionART/blob/f9cf46c2fb89f80a760a7f929b98c02e8363c252/configs/paper/image/sd3_multireward_art.yaml)

默认使用 `reward.multireward_normalization=group`。做 LongCat-Video 风格的分母对照时，两台节点均追加 `reward.multireward_normalization=max_group_std`。每项 reward 仍减去各自的 prompt 组均值，分母改为该项 reward 在本轮所有 rank 的 prompt 组中的最大总体标准差加 `1e-4`。该选项也适用于 `--flash`。

```bash
# 主节点用 0，第二个节点用 1。
bash lightx2v_rl/scripts/train/train_image_16gpu.sh 0 --multi-reward
```

评分服务加载 `models/rewards/diffusionart-src/` 下固定版本的 DiffusionART 源码，也支持 `LIGHTX2V_DIFFUSIONART_SOURCE`。在 reward Python 中安装该 checkout 的 `third_party/hpsv2/hpsv2-1.2.0-2-py3-none-any.whl`。评分目录中需准备 PickScore、HPSv2.1 和固定版本 `32bd64288804d66eefd0ccbe215aa642df71cc41` 的 `openai/clip-vit-large-patch14`。GenEval 检测器通过独立 Python worker 运行，环境由 `GENEVAL_PYTHON` 指定，启动器默认使用 `.venv-geneval/bin/python`。本地 detector bundle 默认读取 `models/rewards/geneval/manifest.json`，可以用 `GENEVAL_MANIFEST` 和 `GENEVAL_MANIFEST_SHA256` 指定自备 bundle。[官方 GenEval 评分环境和检测器资产](https://github.com/vanzll/DiffusionART/blob/f9cf46c2fb89f80a760a7f929b98c02e8363c252/docs/geneval.md)

两台节点都可以用 `--cfg5` 选择 DiffusionART-Flash 的 CFG 5 配方。训练 rollout 和 GenEval 验证都使用 CFG 5。训练更新时用当前权重分别计算 cond 和 uncond，只有 cond 保留梯度。配置和输出目录独立，评测指标仍按数据集命名。

用 `--cfg5-full-grad` 选择同一套 CFG 5 配方的双分支回传版本。更新时 cond 和 uncond 都参与反传，输出保存到独立的 `sdxl_diffusionart_flash_cfg5_full_grad_*` 目录。如果显存不够，可以在两节点的命令末尾都加 `training.microbatch=4`，单独缩小反传批大小。

#### SwanLab 监控

两台节点的启动命令都加 `--swanlab`。全局 rank 0 使用 SwanLab SDK 的登录凭据，也可通过 `SWANLAB_API_KEY` 或 `LIGHTX2V_SWANLAB_KEY_FILE` 提供密钥。自托管实例可设置 `LIGHTX2V_SWANLAB_HOST`。SDXL 默认项目为 `lightx2v-rl`，可通过 `SWANLAB_PROJECT`、`SWANLAB_WORKSPACE` 和 `SWANLAB_EXPERIMENT_NAME` 覆盖。SDXL 的横轴使用 rollout 序号，同时记录实际优化器更新次数。

每次评测使用配置的 CFG，默认是 1。GenEval 验证集的分数写入 `eval/validation/`。评测去噪默认每卡每批 4 张，可用 `evaluation.batch_size` 调整。每次默认保存固定 32 个不同提示词的样图，用 `evaluation.num_visualizations` 调整数量，设为 0 可关闭。图片和记录 prompt、seed 的 `samples.json` 保存在训练输出目录的 `evaluation/update-*/`。SwanLab 和控制台的 `time/*_s` 包含出图、打分和可视化用时。

```bash
bash lightx2v_rl/scripts/train/train_image_16gpu.sh 0 --multi-reward --swanlab
```

#### SDXL 随机策略更新

两台节点用相同的 `--algorithm NAME` 配方，主节点传 rank 0，第二节点传 rank 1。可选 `flow_grpo`、`dancegrpo`、`flow_grpo_fast`（CPS）和 `flow_dppo`。例如：

```bash
bash lightx2v_rl/scripts/train/train_image_16gpu.sh 0 --algorithm flow_grpo --multi-reward --swanlab
```

四套配方都完整 rollout 10 步，默认 CFG 1、512×512，学习率 `1e-4`。训练在 SDXL 的线性噪声坐标里复用仓库的随机转移和策略比率实现，eval 继续使用 SDXL Euler。Flow-GRPO 和 Flow-DPPO 回放前 9 步，后者增加方向性 KL 掩码。DanceGRPO 同 prompt 共享初始噪声，每张图独立选 9 步回放。Flow-GRPO-Fast 每组只回放连续的 3 步 CPS 窗口，窗口外走 Euler，可调整 `sampling.cps_window`。各算法均使用独立输出目录；加 `--multi-reward` 后可通过 `reward.multireward_normalization=group` 或 `max_group_std` 选择逐项归一化方式。

DanceGRPO 的 `max_group_std` 对照可直接用 `--algorithm dancegrpo_max_group_std --multi-reward`，默认保存到独立的 `sdxl_dancegrpo_max_group_std_multireward_geneval` 输出目录。

#### SDXL · LongCat-Video 风格 GRPO

两台节点分别使用 rank 0 和 rank 1，均加 `--algorithm longcat --multi-reward --swanlab`。同 prompt 的候选共享初始 latent 和分叉前的 ODE 前缀。在 `sampling.sde_steps_range=[0,6]`（从 0 开始，两端都包含）随机选一步，只有该步对每张图独立注入噪声并回放。注入噪声的标准差上限为 `sampling.noise_cap=0.45`，截断后同步修正漂移。一轮做一次 optimizer update。

四项 reward 默认逐项使用 `max_group_std` 再等权融合。Policy 和参考 KL 分别按技术报告式 (7) 和 (8) 重加权。参考预测来自关闭 LoRA 的 SDXL Base 1.0，`training.reference_kl_beta=0.0003`。训练 rollout 使用 16 步，eval 使用 40 步，两者均为 CFG 1。训练与评测使用 SDXL 原生 Euler 调度。默认输出到 `lightx2v_rl/outputs/sdxl_longcat_multireward_geneval`。[LongCat-Video 技术报告](https://arxiv.org/html/2510.22200#S3.SS3)

用 `--algorithm longcat-geo --multi-reward --swanlab` 选择 Geo 混合噪声和 matched 加权。Rollout、policy replay 和参考 KL 在单步分叉处使用同一个 Geo 转移。Policy 使用 Geo 几何因子乘 `0.5`，参考 KL 使用其平方。默认输出到 `lightx2v_rl/outputs/sdxl_longcat_geo_matched_multireward_geneval`。

### PickScore reward

所有已接入 RL 的模型可用 `--reward-config pickscore`，包括 Qwen-Image-2.1-Turbo 的 T2I/I2I、Qwen-Image-2512、Z-Image-Turbo 和 Wan2.1 T2V。图像使用输出图和提示词，编辑任务使用原始编辑指令。此指标衡量文本与输出图的偏好匹配，源图保真度可同时用 UnifiedReward 评估。视频默认均匀抽取最多 8 帧并对 PickScore logits 取平均，每次评分返回 `pickscore_raw` 和加权分数。[PickScore 官方实现](https://github.com/yuvalkirstain/PickScore)

评分服务使用已有的 CUDA Python 和 Transformers 4 环境。可用 `LIGHTX2V_REWARD_PYTHON` 指定解释器，默认使用 `lightx2v_rl/.venv-reward/bin/python`。准备官方权重和处理器后启动服务。

```bash
hf download yuvalkirstain/PickScore_v1 config.json model.safetensors \
  --local-dir lightx2v_rl/models/rewards/PickScore_v1
hf download laion/CLIP-ViT-H-14-laion2B-s32B-b79K \
  config.json preprocessor_config.json tokenizer.json tokenizer_config.json special_tokens_map.json vocab.json merges.txt \
  --local-dir lightx2v_rl/models/rewards/PickScore-processor

CUDA_VISIBLE_DEVICES=0 bash lightx2v_rl/scripts/rewards/start_reward_server.sh \
  --models pickscore --pickscore-device cuda:0 --port 8791
```

在训练终端启动。Wan 仍需指定模型和训练/验证数据。多节点训练时，reward URL 应指向所有训练进程可达的服务。

```bash
python -m lightx2v_rl.train --config z_image_turbo_geo --reward-config pickscore \
  reward.pickscore_endpoint=http://127.0.0.1:8791
# Qwen-Image-2.1-Turbo 的地址覆盖键
# reward.custom_reward_function.reward_kwargs.pickscore_endpoint=http://reward-host:8791
# Wan 的地址覆盖键
# reward.custom_reward_function.reward_kwargs.endpoint=http://reward-host:8791
```

单独设置图像后端的 `pickscore_weight` 可保留其他评分项。Wan 可在同一个服务启用多个指标，并显式配置 `reward.custom_reward_function.reward_kwargs.weights` 和对应的 `algorithm.reward_advantage.weights`。

### 本地 reward 的 GPU 共置

PickScore、三个版本的 HPS、VideoAlign 与本地 UnifiedReward 支持独立 HTTP 服务和训练 GPU 共置。默认 `reward.placement=http`，沿用各配方的评分地址。TokenHub 等 Responses API 始终通过网络调用。

**Wan2.1 和 Qwen-Image-2.1-Turbo（verl-omni）** 使用 `reward.placement=colocate` 后，框架将现有评分配方交给 ActorRollout 资源池中的原生 reward workers。顺序为整批 rollout、rollout 休眠、共享 worker 池评分、reward 权重卸载到 CPU、actor 更新。每个空闲 worker 可以领取任意样本。`reward.colocate_devices` 可指定 ActorRollout 池内的 GPU bundle 索引，默认全部使用。`reward.colocate_dispatch_batch_size` 默认每次派发 1 条样本。

```bash
python -m lightx2v_rl.train --config qwen_image21_turbo_geo \
  --reward-config pickscore reward.placement=colocate 'reward.colocate_devices=[0,1]'
# Wan2.1 示例在原训练命令上加以下参数，同时保留模型路径和数据配置。
# --reward-config hpsv3_videoalign reward.placement=colocate
```

每个选中的 worker 都加载一份评分模型，空闲阶段的权重放在主机内存。可用 `reward.reward_python` 指定 HPSv2.1 / HPSv3 / VideoAlign 环境，用 `reward.hpsv3_plus_plus_python` 指定 HPSv3++ 环境，用 `reward.unifiedreward_python` 指定 UnifiedReward 的 Transformers 5 环境。也可使用 `LIGHTX2V_REWARD_PYTHON` 和 `LIGHTX2V_UNIFIEDREWARD_PYTHON`。混用多个评分模型时，应按每个 worker 的合计 CPU 和 GPU 内存选卡。独立和共置的 UnifiedReward 均使用 Transformers 加载本地 safetensors 权重。

独立服务继续使用 `scripts/rewards/start_unifiedreward_server.sh`。启动时会检查本地下载清单，默认监听 `127.0.0.1:8792`。支持 `GET /health` 和评分客户端使用的 `POST /v1/chat/completions` 子集。仅接收单条指令、内联 JPEG（文生图一张，图像编辑按原图和结果图顺序传两张），采用非流式贪心解码并关闭思考。每个实例串行推理，`LIGHTX2V_UNIFIEDREWARD_TP` 只支持 `1`，多卡可按评分池脚本启动多个实例。`LIGHTX2V_UNIFIEDREWARD_GPU_MEMORY` 设置单进程 PyTorch 显存分配上限比例，默认 `0.85`。`LIGHTX2V_UNIFIEDREWARD_MAX_MODEL_LEN` 限制输入和最大生成 token 数之和，默认 `65536`。

**Z-Image-Turbo 和 Qwen-Image-2512（独立 torchrun）** 复用现有 HTTP 服务，可将服务部署到部分训练卡上，让全部 rank 共用。设 `reward.placement=colocate` 后，所有 rank 完成 rollout 才开始打分，所有 rank 评分结束才开始更新。HTTP 服务权重常驻 GPU，单卡示例中的 `cuda:0` 指服务进程可见的第一张物理卡。

```bash
# 终端 1，在第一张训练卡上启动共享评分服务。
CUDA_VISIBLE_DEVICES=0 bash lightx2v_rl/scripts/rewards/start_reward_server.sh \
  --models pickscore --pickscore-device cuda:0 --port 8791

# 终端 2，两个训练 rank 使用同一评分池。
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 \
  -m lightx2v_rl.train --config z_image_turbo_geo --reward-config pickscore \
  reward.placement=colocate reward.pickscore_endpoint=http://127.0.0.1:8791
```

图像评分地址参数也接受 URL 列表，可用多个服务组成池。跨节点使用所有训练进程可访问的地址。

### 官方 GenEval

GenEval 是可选的离线 T2I 评测。生成使用官方提示词，检测与汇总由上游的 `evaluate_images.py` 和 `summary_scores.py` 执行。官方完整集包含 553 条提示词，默认每条生成 4 张。评分环境与生成环境可分开，已有官方格式的图像目录可直接执行 `evaluate`。[GenEval 官方仓库和环境说明](https://github.com/djghosh13/geneval)

```bash
git clone https://github.com/djghosh13/geneval.git lightx2v_rl/models/rewards/geneval-src
git -C lightx2v_rl/models/rewards/geneval-src checkout af4902f24d3ca90ebbb446dd9891a59e0f82725f
bash lightx2v_rl/models/rewards/geneval-src/evaluation/download_models.sh \
  lightx2v_rl/models/rewards/geneval-detector

python -m lightx2v_rl.evaluation.geneval generate \
  --model lightx2v_rl/models/Z-Image-Turbo --images lightx2v_rl/outputs/geneval_z_image_turbo \
  --pipeline-kwargs '{"height":1024,"width":1024,"num_inference_steps":9,"guidance_scale":0.0}'

python -m lightx2v_rl.evaluation.geneval evaluate \
  --python /path/to/geneval/bin/python --images lightx2v_rl/outputs/geneval_z_image_turbo \
  --detector lightx2v_rl/models/rewards/geneval-detector \
  --output lightx2v_rl/outputs/geneval_z_image_turbo/results.jsonl
```

可用 `--lora` 指定训练导出的 Diffusers 适配器。生成可按互不重叠的 `--start` / `--stop` 范围分卡运行。评测可用 `--clip-cache` 指向已有的 OpenCLIP 权重缓存，默认检查所有官方提示词及出图数量。调试子集时加 `--allow-partial`。输出包括逐图 `results.jsonl` 和官方汇总 `results.summary.txt`。

### Qwen：单机示例

此示例使用 4 张训练 GPU、1 张 HPSv3 GPU 和 1 张 UnifiedReward GPU。先完成模型与 OpenGPT-4o-Image 数据准备，在三个独立终端依次执行：

```bash
# 终端 1：HPSv3。
CUDA_VISIBLE_DEVICES=4 bash lightx2v_rl/scripts/rewards/start_reward_server.sh \
  --models hpsv3 --hps-device cuda:0 --port 8791

# 终端 2：UnifiedReward-Edit。
CUDA_VISIBLE_DEVICES=5 bash lightx2v_rl/scripts/rewards/start_unifiedreward_server.sh

# 终端 3：预检并训练。
CUDA_VISIBLE_DEVICES=0,1,2,3 lightx2v_rl/.venv-rl/bin/python \
  -m lightx2v_rl.models.qwen_image.preflight --config qwen_image21_turbo_geo
CUDA_VISIBLE_DEVICES=0,1,2,3 bash lightx2v_rl/scripts/train/train_qwen21.sh
```

通过 `LIGHTX2V_RL_CONFIG` 选择其他 Qwen 配方。默认每个输入生成 4 个候选；调整训练卡数时，同时检查 batch、mini-batch 和模型显存需求。

### Qwen：五节点示例

提供 5 台 × 8 卡的配方，按 H100 80G 规划：4 个训练节点共 32 卡，1 个评分节点运行 6 个 UnifiedReward 与 2 个 HPSv3 实例。这是固定部署配方，其他拓扑需要同步适配配置和启动器。

平台须在**每个节点执行同一条命令一次**，提供各节点一致的 `MASTER_ADDR`、`MASTER_PORT`，工作目录设为仓库根目录：

```bash
set -euo pipefail
export LIGHTX2V_RL_CONFIG=qwen_image21_turbo_geo_40gpu
export LIGHTX2V_RDZV_ID=qwen-rl-run-001

lightx2v_rl/.venv-rl/bin/python lightx2v_rl/scripts/setup/prepare_verl_omni.py --check
bash lightx2v_rl/scripts/train/train_qwen21_platform.sh
```

`LIGHTX2V_RDZV_ID` 每个作业取唯一值、所有节点一致；`MASTER_PORT` 不使用 Ray 的 6379。启动器内部每节点只运行一个协调进程，无需再套多进程 torchrun。协调 rank 0 启动 Ray head 和唯一训练 driver，rank 1–3 启动 Ray worker，rank 4 启动评分池。评分节点不加入训练 Ray 资源池。

`40gpu` 指申请总卡数，配置中的 `trainer.nnodes=4` 仅统计训练节点。其他算法对应 `qwen_image21_turbo_cps_40gpu`、`qwen_image21_turbo_flow_grpo_40gpu`。默认每 iter 为 32 个同任务输入、每输入 4 个候选、1 次 optimizer update。

该入口依赖平台向所有节点分发命令；在普通 SSH 会话只运行一次不会自动启动其他机器。手工部署可使用 `scripts/train/qwen21_cluster.sh` 和 `scripts/rewards/start_qwen21_reward_pool.sh`，参数见各脚本的 `--help`。

### Wan：视频训练示例

先启动所需的 HPSv3 / VideoAlign 服务，再指定本地模型与数据清单。以下路径是示例，需要准备对应文件：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 bash lightx2v_rl/scripts/train/train_wan_reward.sh \
  --config wan_geo --reward-config hpsv3_videoalign \
  trainer.n_gpus_per_node=4 \
  actor_rollout_ref.model.path=lightx2v_rl/models/wan-fewstep-diffusers \
  'data.train_files=[lightx2v_rl/data/wan/train.parquet]' \
  'data.val_files=[lightx2v_rl/data/wan/val.parquet]'
```

数据中的 `reward_model.ground_truth` 使用生成视频的原始 prompt。远端评分服务通过 `reward.custom_reward_function.reward_kwargs.endpoint` 指定。

## 日志与监控

默认输出到 console，W&B 为可选项。使用官方云端时，先登录或由平台提供 `WANDB_API_KEY`：

```bash
unset WANDB_BASE_URL
lightx2v_rl/.venv-rl/bin/wandb login
```

训练命令追加以下参数即可启用；默认 project 为 `lightx2v_rl`：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 bash lightx2v_rl/scripts/train/train_qwen21.sh \
  'trainer.logger=[console,wandb]' \
  trainer.project_name=lightx2v_rl \
  trainer.experiment_name=qwen_geo \
  trainer.log_val_generations=8
```

多机时将同样参数传给平台启动脚本。运行进程应能读取凭据；离线记录可设置 `WANDB_MODE=offline`。仅使用自建 W&B 时才需设置对应的 `WANDB_BASE_URL`。

默认采用精简指标视图，展示 reward、policy / KL loss、clip 比例、学习率、梯度及耗时；Qwen 按 T2I / I2I 区分训练和验证曲线。`time/rollout_and_reward_s` 包含生成与等待评分，不能视为纯推理耗时。完整原始指标另存为 `outputs/metrics/*.jsonl`。

Qwen 验证分项显示在 `eval_t2i/`、`eval_i2i/` 下：`reward` 为组合总分，`unifiedreward` 为未乘权重的归一化分数，`hpsv3_raw` 为未乘权重的 HPS 分数，`ur_clipped_fraction` 为评分越界裁剪比例。任务独有的原始维度保存在完整指标和验证明细中，不适用的维度不按零分参与均值。更新运行时补丁后需重新启动训练进程，新产生的 eval 才会记录这些明细。

| 内容 | 模块内位置 |
| --- | --- |
| 安装日志 | `outputs/setup/` |
| 平台协调及训练 stdout | `outputs/platform/<run>/rank<rank>-<pid>/` |
| 独立评分实例日志 | `outputs/reward_pool/<run-id>/` |
| 原始训练指标 | `outputs/metrics/` |
| checkpoint、验证结果 | 配方的 `trainer.default_local_dir`、`trainer.validation_data_dir` |

Ray Dashboard 默认监听 head 节点的 `127.0.0.1:8265`，通过平台端口转发或 SSH 隧道访问。平台需要按节点 IP 转发时，可在启动前设置 `LIGHTX2V_RAY_DASHBOARD_HOST=0.0.0.0`，配合平台访问控制。Ray 展示训练集群任务、Actor 和进程日志；独立 reward 节点需结合其服务日志与平台 GPU 监控查看。

## 开发

```text
lightx2v_rl/
├── lightx2v_rl/              # Python 源码
│   ├── algorithms/fewstep/  # CPS、Flow-GRPO、Geo 的共享数学实现
│   ├── rollout/             # 模型无关的轨迹字段与构建
│   ├── models/              # registry、qwen_image/、wan/ 等模型适配
│   ├── backends/verl_omni/   # 配置、loss 与通用运行时接入
│   ├── rewards/             # 评分模型、HTTP 协议、解析与聚合
│   ├── data/                # 数据集适配和采样器
│   ├── training/            # 配方组装、指标记录
│   ├── deployment/          # 集群启动与进程管理
│   └── configs/             # 公共、模型、算法、reward 与部署配方
├── scripts/{setup,assets,rewards,train}/
├── requirements/            # 环境依赖约束
└── patches/                 # 固定 verl-omni 的通用扩展补丁
```

顶层 `models/`、`data/` 是运行资源入口；Python 包内同名目录存放代码。

新增模型时，在 `lightx2v_rl/models/<模型族>/` 实现 Actor 重算、rollout 与条件输入适配，在 `models/registry.py` 注册 `ModelSpec`，通过配方的 `actor_rollout_ref.model.rl_adapter` 选择。模型特有的 timestep、sigma、参考输入和 checkpoint 契约归模型目录；共享 bridge、logprob 和 loss 归算法目录。

新增 reward 放在 `rewards/`，新增数据集放在 `data/`。算法和模型专属逻辑留在本模块，submodule 只维护必要的通用接口补丁。升级 verl-omni 时需重新验证补丁、配置和 Actor / rollout 数据契约。

共享 advantage 逻辑位于 `backends/verl_omni/advantage.py`，通过通用扩展接口接入训练器；各模型的分量名称与权重由配方配置。

## 常见问题

| 现象 | 处理 |
| --- | --- |
| `uv` 存在，但模型依赖导入失败 | uv 是安装工具；运行对应环境的安装脚本与验证命令 |
| `ensurepip is not available` | 安装 uv 后重跑；使用标准库 venv 时需安装匹配的 `python3.x-venv` |
| `Python.h: No such file or directory` | 在运行服务的节点安装与解释器匹配的 `python3.x-dev` |
| 无法导入 `QwenImage21Pipeline` | 执行 `bash lightx2v_rl/scripts/setup/repair_qwen21_diffusers.sh` 恢复固定官方 Diffusers |
| submodule 补丁检查失败 | 运行 `prepare_verl_omni.py` 应用补丁；保持父仓库记录的 submodule 版本 |
| 资源或 manifest 缺失 | 检查相对链接目标、下载/迁移完成状态，保留资产清单 |
| 多节点出现 rendezvous 断连 | 优先查看最早的训练或服务异常，以及对应节点日志；断连可能是作业退出的后续现象 |
| reward 连接失败 | 检查服务健康、endpoint、端口与节点网络；避免手工服务和平台入口重复占用同一端口 |

参考：[verl-omni 安装](../third_party/verl-omni/docs/start/install.md)、[diffusion v1 trainer](../third_party/verl-omni/docs/start/diffusion_v1.md)。
