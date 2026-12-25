# LightX2V Kernels

Kernel projects are organized by hardware backend. Build and install each project
from its own directory:

| Backend | Source directory | Python package | Build instructions |
| --- | --- | --- | --- |
| NVIDIA Triton | `nvidia/triton/` | `lightx2v_kernel_nvidia_triton` | [Installation and tuning](nvidia/triton/README.md) |
| NVIDIA CUDA | `nvidia/cuda/` | `lightx2v_kernel_nvidia_cuda` | [CUDA README](nvidia/cuda/README.md) |
| Intel XPU | `intel_xpu/` | `sycl_kernels` | [Intel XPU README](intel_xpu/README.md) |
| Apple Metal | `apple/` | `lightx2v_kernel_apple` | [Apple README](apple/README.md) |
| Cambricon MLU | `cambricon_mlu/` | `lightx2v_kernel_mlu` | [MLU README](cambricon_mlu/README.md) |
