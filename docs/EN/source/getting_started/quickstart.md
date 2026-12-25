# LightX2V Quick Start Guide

After setup, follow [Generate your first video](first_generation.md), or use the [Python API](python_api.md).

Welcome to LightX2V! This guide will help you quickly set up the environment and start using LightX2V for video generation.

## 📋 Table of Contents

- [System Requirements](#system-requirements)
- [Linux Environment Setup](#linux-environment-setup)
  - [Docker Environment (Recommended)](#docker-environment-recommended)
  - [Conda Environment Setup](#conda-environment-setup)
- [Windows Environment Setup](#windows-environment-setup)
- [Inference Usage](#inference-usage)

(system-requirements)=
## 🚀 System Requirements

- **Operating System**: Linux (Ubuntu 18.04+) or Windows 10/11
- **Python**: 3.10 or higher
- **PyTorch** 2.11 or later. The standalone NVIDIA Triton package requires Triton 3.6 or later.
- **GPU**: NVIDIA GPU with CUDA support; required VRAM depends on the model and configuration
- **Memory**: Enough host RAM for the selected model, including CPU offload buffers
- **Storage**: At least 50GB available space

(linux-environment-setup)=
## 🐧 Linux Environment Setup

(docker-environment-recommended)=
### 🐳 Docker Environment (Recommended)

We strongly recommend using the Docker environment, which is the simplest and fastest installation method.

#### 1. Pull Image

Visit LightX2V's [Docker Hub](https://hub.docker.com/r/lightx2v/lightx2v/tags), select a tag with the latest date, such as `26052801-cu130`:

```bash
docker pull lightx2v/lightx2v:26052801-cu130
```

We recommend using the `cuda130` environment for faster inference speed. If you need to use the `cuda128` and `cuda124` environment, you can use image versions with the `-cu128` and `-cu124` suffix:

```bash
docker pull lightx2v/lightx2v:26011201-cu128
docker pull lightx2v/lightx2v:25101501-cu124
```

#### 2. Start and enter the container

Clone the repository on the host, or enter its root directory if it already exists:

```bash
git clone https://github.com/ModelTC/LightX2V.git
cd LightX2V
```

Mount the repository and open a shell in its directory. Replace the image name on the last line if you selected another image:

```bash
docker run --gpus all -it --ipc=host --name lightx2v \
  -v "$PWD":/workspace/LightX2V -w /workspace/LightX2V \
  --entrypoint /bin/bash lightx2v/lightx2v:26052801-cu130
```

Inside the container, install the current checkout, then continue with [Generate Your First Video](first_generation.md):

```bash
pip install -v -e .
pip install -e lightx2v_kernel/nvidia/triton
```

Models and outputs stored in the repository directory persist on the host. After exiting, use `docker start -ai lightx2v` to enter the container again.

#### 3. China Mirror Source (Optional)

For mainland China, if the network is unstable when pulling images, you can pull from Alibaba Cloud:

```bash
# cuda130
docker pull registry.cn-hangzhou.aliyuncs.com/yongyang/lightx2v:26052801-cu130

# cuda128
docker pull registry.cn-hangzhou.aliyuncs.com/yongyang/lightx2v:26011201-cu128

# cuda124
docker pull registry.cn-hangzhou.aliyuncs.com/yongyang/lightx2v:25101501-cu124
```

(conda-environment-setup)=
### 🐍 Conda Environment Setup

If you prefer to set up the environment yourself using Conda, please follow these steps:

#### Step 1: Clone Repository

```bash
# Download project code
git clone https://github.com/ModelTC/LightX2V.git
cd LightX2V
```

#### Step 2: Create Conda Virtual Environment

```bash
# Create and activate conda environment
conda create -n lightx2v python=3.11 -y
conda activate lightx2v
```

#### Step 3: Install Dependencies

```bash
pip install -v -e .
```

#### Step 4: Install Attention Operators

**Option A: Flash Attention 2**
```bash
test -d flash-attention || git clone https://github.com/Dao-AILab/flash-attention.git --recursive
(cd flash-attention && python setup.py install)
```

**Option B: Flash Attention 3 (for Hopper architecture GPUs)**
```bash
test -d flash-attention || git clone https://github.com/Dao-AILab/flash-attention.git --recursive
(cd flash-attention/hopper && python setup.py install)
```

**Option C: SageAttention 2 (Recommended)**
```bash
git clone https://github.com/thu-ml/SageAttention.git
(cd SageAttention && CUDA_ARCHITECTURES="8.0,8.6,8.9,9.0,12.0" EXT_PARALLEL=4 NVCC_APPEND_FLAGS="--threads 8" MAX_JOBS=32 pip install -v -e .)
```

#### Step 5: Install Quantization Operators (Optional)

**Standard FP8 and INT8**

Install the standalone NVIDIA Triton package from the repository root. It also provides RMSNorm. Standard quantization requires no manual CUDA extension build. Triton compiles kernels on first use.

```bash
pip install -e lightx2v_kernel/nvidia/triton
python -c "from lightx2v_kernel_nvidia_triton import fp8_linear, int8_linear"
```

Select `fp8-triton` or `int8-triton` to match the weights. On A100, choose `int8-triton`. Requesting FP8 raises an error. Dedicated accumulation modes additionally require a matching `lightx2v-kernel-nvidia-cuda` build. See the [quantization guide](../method_tutorials/quantization.md).

**Optional Q8 kernels**

Suitable for Ada architecture GPUs (such as RTX 4090, L40S, etc.).

```bash
git clone https://github.com/KONAKONA666/q8_kernels.git
(cd q8_kernels && git submodule update --init --recursive && python setup.py install)
```

> 💡 **Note**:
> - You can skip the standalone package when the configuration uses neither Triton quantization nor other operations from that package, such as RMSNorm.
> - Quantized models can be downloaded from [LightX2V HuggingFace](https://huggingface.co/lightx2v)
> - For more quantization information, please refer to the [Quantization Documentation](../method_tutorials/quantization.md)

#### Step 6: Verify Installation

```python
import lightx2v
print("LightX2V imported successfully")
```

(windows-environment-setup)=
## 🪟 Windows Environment Setup

Windows systems only support Conda environment setup. Please follow these steps:

### 🐍 Conda Environment Setup

#### Step 1: Check CUDA Version

First, confirm your GPU driver and CUDA version:

```bat
nvidia-smi
```

The **CUDA Version** shown by `nvidia-smi` is the maximum CUDA version supported by the driver, not necessarily the installed toolkit. Use `nvcc --version` for the local toolkit and `python -c "import torch; print(torch.version.cuda)"` for the CUDA version used by PyTorch. Select compatible packages rather than requiring all three values to be identical. See [NVIDIA's definition](https://docs.nvidia.com/deploy/nvidia-smi/index.html#cuda-umd-version).

#### Step 2: Create Python Environment

```bat
REM Create new environment (Python 3.12 recommended)
conda create -n lightx2v python=3.12 -y

REM Activate environment
conda activate lightx2v
```

> 💡 **Note**: Python 3.10 or higher is recommended for best compatibility.

#### Step 3: Install PyTorch Framework

**Method 1: Download Official Wheel Package (Recommended)**

1. Visit the [PyTorch Official Download Page](https://download.pytorch.org/whl/torch/)
2. Select the corresponding version wheel package, paying attention to matching:
   - **Python Version**: Consistent with your environment
   - **CUDA Version**: Matches your GPU driver
   - **Platform**: Select Windows version

**Example (Python 3.12 + PyTorch 2.11 + CUDA 13.0):**

```bat
REM Download and install PyTorch
pip install torch-2.11.0+cu130-cp312-cp312-win_amd64.whl

REM Install supporting packages
pip install torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu130
```

**Method 2: Direct Installation via pip**

```bat
REM CUDA 13.0 version example
pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu130
```

#### Step 4: Clone Repository and Install Dependencies

```bat
REM Clone project code
git clone https://github.com/ModelTC/LightX2V.git
cd LightX2V

pip install -v -e .
```

#### Step 5: Install Attention Mechanism Operators

**Option A: Flash Attention 2**

```bat
pip install flash-attn==2.7.2.post1
```

**Option B: SageAttention 2 (Strongly Recommended)**

**Download Sources:**
- [Windows Special Version 1](https://github.com/woct0rdho/SageAttention/releases)
- [Windows Special Version 2](https://github.com/sdbds/SageAttention-for-windows/releases)

```bat
REM Run this in the folder containing the SageAttention wheel for your Python and PyTorch versions.
pip install --no-index --find-links . sageattention
```

> ⚠️ **Note**: SageAttention's CUDA version doesn't need to be strictly aligned, but Python and PyTorch versions must match.

#### Step 6: Install Quantization Operators (Optional)

**Standard FP8 and INT8**

To try the Windows path, first install compatible builds of PyTorch 2.11+ and `triton-windows` 3.6+. The Windows Triton distribution has a different package name, so check the imports before installing the standalone package from the repository root. This path has not been verified on Windows.

```bat
python -c "import torch, triton; print(torch.__version__, triton.__version__)"
pip install --no-deps -e lightx2v_kernel/nvidia/triton
python -c "from lightx2v_kernel_nvidia_triton import fp8_linear, int8_linear"
```

**Optional Q8 kernels**

For RTX 40 series GPUs, it is recommended to install `q8_kernel==0.1.0`:

```bat
git clone https://github.com/KONAKONA666/q8_kernels.git
pushd q8_kernels
git submodule update --init --recursive
python setup.py install
popd
```

For other GPUs, it is recommended to install `q8_kernel==0.5.0`. Please refer to [LTX-Video-Q8-Kernels](https://github.com/Lightricks/LTX-Video-Q8-Kernels).

> 💡 **Note**:
> - It is recommended to use the default Triton kernel for inference
> - Quantized models can be downloaded from [LightX2V HuggingFace](https://huggingface.co/lightx2v)
> - For more quantization information, please refer to the [Quantization Documentation](../method_tutorials/quantization.md)

#### Step 7: Verify Installation

```python
import lightx2v
```

(inference-usage)=
## 🎯 Inference Usage

### 📥 Model Preparation

Before starting inference, you need to download the model files in advance. We recommend:

- **Download Source**: Download models from [LightX2V Official Hugging Face](https://huggingface.co/lightx2v/) or other open-source model repositories
- **Storage Location**: It's recommended to store models on SSD disks for better read performance
- **Available Models**: Including Wan2.1-I2V, Wan2.1-T2V, and other models supporting different resolutions and functionalities

### 📁 Configuration Files and Scripts

The configuration files used for inference are available [here](https://github.com/ModelTC/LightX2V/tree/main/configs), and scripts are available [here](https://github.com/ModelTC/LightX2V/tree/main/scripts).

You need to configure the downloaded model path in the run script. In addition to the input arguments in the script, there are also some necessary parameters in the configuration file specified by `--config_json`. You can modify them as needed.

### 🚀 Start Inference

#### Linux Environment

```bash
# Run after modifying the path in the script
bash scripts/wan/run_wan_t2v.sh
```

#### Windows Environment

```bat
REM Use Windows batch script
scripts\win\run_wan_t2v.bat
```

#### Python Script Launch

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

> 💡 **More Examples**: For more usage examples including quantization, offloading, caching, and other advanced configurations, please refer to the [Python API guide](python_api.md).

## 📞 Get Help

If you encounter problems during installation or usage, please:

1. Search for related issues in [GitHub Issues](https://github.com/ModelTC/LightX2V/issues)
2. Submit a new Issue describing your problem

---

🎉 **Congratulations!** You have successfully set up the LightX2V environment and can now start enjoying video generation!
