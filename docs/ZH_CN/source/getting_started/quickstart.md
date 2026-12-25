# LightX2V 快速入门指南

环境安装完成后，继续[生成第一个视频](first_generation.md)，或使用 [Python API](python_api.md)。

欢迎使用 LightX2V！本指南将帮助您快速搭建环境并开始使用 LightX2V 进行视频生成。

## 📋 目录

- [系统要求](#system-requirements)
- [Linux 系统环境搭建](#linux-environment-setup)
  - [Docker 环境（推荐）](#docker-environment-recommended)
  - [Conda 环境搭建](#conda-environment-setup)
- [Windows 系统环境搭建](#windows-environment-setup)
- [推理使用](#inference-usage)

(system-requirements)=
## 🚀 系统要求

- **操作系统**: Linux (Ubuntu 18.04+) 或 Windows 10/11
- **Python**: 3.10 或更高版本
- **PyTorch** 需要 2.11 及以上版本。独立 NVIDIA Triton 算子包需要 Triton 3.6 及以上版本。
- **GPU**: 支持 CUDA 的 NVIDIA GPU；显存需求取决于模型与配置
- **内存**: 需容纳所选模型及 CPU offload 缓冲区
- **存储**: 至少 50GB 可用空间

(linux-environment-setup)=
## 🐧 Linux 系统环境搭建

(docker-environment-recommended)=
### 🐳 Docker 环境（推荐）

我们强烈推荐使用 Docker 环境，这是最简单快捷的安装方式。

#### 1. 拉取镜像

访问 LightX2V 的 [Docker Hub](https://hub.docker.com/r/lightx2v/lightx2v/tags)，选择一个最新日期的 tag，比如 `26052801-cu130`：

```bash
docker pull lightx2v/lightx2v:26052801-cu130
```

我们推荐使用`cuda130`环境，以获得更快的推理速度，若需要使用`cuda128`和`cuda124`环境，可以使用带`-cu128`和`-cu124`后缀的镜像版本：

```bash
docker pull lightx2v/lightx2v:26011201-cu128
docker pull lightx2v/lightx2v:25101501-cu124
```

#### 2. 启动并进入容器

在宿主机下载仓库；已有仓库时直接进入其根目录：

```bash
git clone https://github.com/ModelTC/LightX2V.git
cd LightX2V
```

将仓库挂载到容器中，并直接进入该目录。使用其他镜像时，替换最后一行的镜像名称：

```bash
docker run --gpus all -it --ipc=host --name lightx2v \
  -v "$PWD":/workspace/LightX2V -w /workspace/LightX2V \
  --entrypoint /bin/bash lightx2v/lightx2v:26052801-cu130
```

在容器内安装当前仓库，然后继续[生成第一个视频](first_generation.md)：

```bash
pip install -v -e .
pip install -e lightx2v_kernel/nvidia/triton
```

仓库目录中的模型和输出文件会保留在宿主机。退出容器后，可用 `docker start -ai lightx2v` 再次进入。

#### 3. 中国镜像源（可选）

对于中国大陆地区，如果拉取镜像时网络不稳定，可以从阿里云上拉取：

```bash
# cuda130
docker pull registry.cn-hangzhou.aliyuncs.com/yongyang/lightx2v:26052801-cu130

# cuda128
docker pull registry.cn-hangzhou.aliyuncs.com/yongyang/lightx2v:26011201-cu128

# cuda124
docker pull registry.cn-hangzhou.aliyuncs.com/yongyang/lightx2v:25101501-cu124
```

(conda-environment-setup)=
### 🐍 Conda 环境搭建

如果您希望使用 Conda 自行搭建环境，请按照以下步骤操作：

#### 步骤 1: 克隆项目

```bash
# 下载项目代码
git clone https://github.com/ModelTC/LightX2V.git
cd LightX2V
```

#### 步骤 2: 创建 conda 虚拟环境

```bash
# 创建并激活 conda 环境
conda create -n lightx2v python=3.11 -y
conda activate lightx2v
```

#### 步骤 3: 安装依赖及代码

```bash
pip install -v -e .
```

#### 步骤 4: 安装注意力机制算子

**选项 A: Flash Attention 2**
```bash
test -d flash-attention || git clone https://github.com/Dao-AILab/flash-attention.git --recursive
(cd flash-attention && python setup.py install)
```

**选项 B: Flash Attention 3（用于 Hopper 架构显卡）**
```bash
test -d flash-attention || git clone https://github.com/Dao-AILab/flash-attention.git --recursive
(cd flash-attention/hopper && python setup.py install)
```

**选项 C: SageAttention 2（推荐）**
```bash
git clone https://github.com/thu-ml/SageAttention.git
(cd SageAttention && CUDA_ARCHITECTURES="8.0,8.6,8.9,9.0,12.0" EXT_PARALLEL=4 NVCC_APPEND_FLAGS="--threads 8" MAX_JOBS=32 pip install -v -e .)
```

#### 步骤 5: 安装量化算子（可选）

**普通 FP8 和 INT8**

在仓库根目录安装独立的 NVIDIA Triton 算子包。该包也提供 RMSNorm。普通量化无需手动编译 CUDA 扩展，首次执行时 Triton 会即时编译。

```bash
pip install -e lightx2v_kernel/nvidia/triton
python -c "from lightx2v_kernel_nvidia_triton import fp8_linear, int8_linear"
```

请按权重格式将量化模式设为 `fp8-triton` 或 `int8-triton`。A100 仅支持这两种模式中的 `int8-triton`，请求 FP8 会报错。指定专用累加模式时，另需安装匹配架构的 `lightx2v-kernel-nvidia-cuda`，详见[量化指南](../method_tutorials/quantization.md)。

**可选的 Q8 Kernels**

适用于 Ada 架构显卡（如 RTX 4090、L40S 等）。

```bash
git clone https://github.com/KONAKONA666/q8_kernels.git
(cd q8_kernels && git submodule update --init --recursive && python setup.py install)
```

> 💡 **提示**:
> - 仅当配置不使用 Triton 量化或 RMSNorm 等算子时才可跳过独立算子包。
> - 量化模型可以从 [LightX2V HuggingFace](https://huggingface.co/lightx2v) 下载
> - 更多量化相关信息请参考 [量化文档](../method_tutorials/quantization.md)

#### 步骤 6: 验证安装
```python
import lightx2v
print("LightX2V 导入成功")
```

(windows-environment-setup)=
## 🪟 Windows 系统环境搭建

Windows 系统仅支持 Conda 环境搭建方式，请按照以下步骤操作：

### 🐍 Conda 环境搭建

#### 步骤 1: 检查 CUDA 版本

首先确认您的 GPU 驱动和 CUDA 版本：

```bat
nvidia-smi
```

`nvidia-smi` 中的 **CUDA Version** 表示驱动支持的最高 CUDA 版本，不一定是本机安装的 Toolkit 版本。用 `nvcc --version` 查看本地 Toolkit，用 `python -c "import torch; print(torch.version.cuda)"` 查看 PyTorch 使用的 CUDA 版本。选择相互兼容的包即可，不要求这三个值完全一致，详见 [NVIDIA 定义](https://docs.nvidia.com/deploy/nvidia-smi/index.html#cuda-umd-version)。

#### 步骤 2: 创建 Python 环境

```bat
REM 创建新环境（推荐 Python 3.12）
conda create -n lightx2v python=3.12 -y

REM 激活环境
conda activate lightx2v
```

> 💡 **提示**: 建议使用 Python 3.10 或更高版本以获得最佳兼容性。

#### 步骤 3: 安装 PyTorch 框架

**方法一：下载官方 wheel 包（推荐）**

1. 访问 [PyTorch 官方下载页面](https://download.pytorch.org/whl/torch/)
2. 选择对应版本的 wheel 包，注意匹配以下参数：
   - **Python 版本**: 与您的环境一致
   - **CUDA 版本**: 与您的 GPU 驱动匹配
   - **平台**: 选择 Windows 版本

**示例（Python 3.12 + PyTorch 2.11 + CUDA 13.0）：**

```bat
REM 下载并安装 PyTorch
pip install torch-2.11.0+cu130-cp312-cp312-win_amd64.whl

REM 安装配套包
pip install torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu130
```

**方法二：使用 pip 直接安装**

```bat
REM CUDA 13.0 版本示例
pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu130
```

#### 步骤 4: 克隆项目并安装依赖

```bat
REM 克隆项目代码
git clone https://github.com/ModelTC/LightX2V.git
cd LightX2V

pip install -v -e .
```

#### 步骤 5: 安装注意力机制算子

**选项 A: Flash Attention 2**

```bat
pip install flash-attn==2.7.2.post1
```

**选项 B: SageAttention 2（强烈推荐）**

**下载源：**
- [Windows 专用版本 1](https://github.com/woct0rdho/SageAttention/releases)
- [Windows 专用版本 2](https://github.com/sdbds/SageAttention-for-windows/releases)

```bat
REM 请在存放与当前 Python 和 PyTorch 版本匹配的 SageAttention wheel 的目录中执行。
pip install --no-index --find-links . sageattention
```

> ⚠️ **注意**: SageAttention 的 CUDA 版本可以不严格对齐，但 Python 和 PyTorch 版本必须匹配。

#### 步骤 6 (可选): 安装量化算子

**普通 FP8 和 INT8**

如需试用 Windows 路径，先确认当前环境已安装兼容的 PyTorch 2.11+ 和 `triton-windows` 3.6+。由于 Windows 包的发行名与 Linux 不同，先检查导入，再从仓库根目录安装算子包。此路径尚未在 Windows 实机验证。

```bat
python -c "import torch, triton; print(torch.__version__, triton.__version__)"
pip install --no-deps -e lightx2v_kernel/nvidia/triton
python -c "from lightx2v_kernel_nvidia_triton import fp8_linear, int8_linear"
```

**可选的 Q8 Kernels**

对于 RTX 40 系显卡，推荐安装 `q8_kernel==0.1.0`：

```bat
git clone https://github.com/KONAKONA666/q8_kernels.git
pushd q8_kernels
git submodule update --init --recursive
python setup.py install
popd
```

对于其他显卡，推荐安装 `q8_kernel==0.5.0`，请参考 [LTX-Video-Q8-Kernels](https://github.com/Lightricks/LTX-Video-Q8-Kernels)。

> 💡 **提示**:
> - 建议使用默认的 Triton kernel 进行推理
> - 量化模型可以从 [LightX2V HuggingFace](https://huggingface.co/lightx2v) 下载
> - 更多量化相关信息请参考 [量化文档](../method_tutorials/quantization.md)

#### 步骤 7: 验证安装
```python
import lightx2v
print("LightX2V 导入成功")
```

(inference-usage)=
## 🎯 推理使用

### 📥 模型准备

在开始推理之前，您需要提前下载好模型文件。我们推荐：

- **下载源**: 从 [LightX2V 官方 Hugging Face](https://huggingface.co/lightx2v/)或者其他开源模型库下载模型
- **存储位置**: 建议将模型存储在 SSD 磁盘上以获得更好的读取性能
- **可用模型**: 包括 Wan2.1-I2V、Wan2.1-T2V 等多种模型，支持不同分辨率和功能

### 📁 配置文件与脚本

推理会用到的配置文件都在[这里](https://github.com/ModelTC/LightX2V/tree/main/configs)，脚本都在[这里](https://github.com/ModelTC/LightX2V/tree/main/scripts)。

需要将下载的模型路径配置到运行脚本中。除了脚本中的输入参数，`--config_json` 指向的配置文件中也会包含一些必要参数，您可以根据需要自行修改。

### 🚀 开始推理

#### Linux 环境

```bash
# 修改脚本中的路径后运行
bash scripts/wan/run_wan_t2v.sh
```

#### Windows 环境

```bat
REM 使用 Windows 批处理脚本
scripts\win\run_wan_t2v.bat
```
#### Python脚本启动

```python
import json
from pathlib import Path

from lightx2v import LightX2VPipeline

config = json.loads(Path("configs/wan/wan_t2v.json").read_text())
config.update({
    "model_cls": "wan2.1",
    "model_path": "/path/to/Wan2.1-T2V-14B",
    "task": "t2v",
})

with LightX2VPipeline(config) as pipe:
    pipe.generate(
        seed=42,
        prompt="Two anthropomorphic cats wearing boxing gloves on a spotlighted stage.",
        negative_prompt="blurry, low quality",
        save_result_path="save_results/output.mp4",
    )
```


## 📞 获取帮助

如果您在安装或使用过程中遇到问题，请：

1. 在 [GitHub Issues](https://github.com/ModelTC/LightX2V/issues) 中搜索相关问题
2. 提交新的 Issue 描述您的问题

---

🎉 **恭喜！** 现在您已经成功搭建了 LightX2V 环境，可以开始享受视频生成的乐趣了！
