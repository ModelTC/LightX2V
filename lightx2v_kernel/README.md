# LightX2V Kernels

LightX2V includes the NVIDIA Triton kernels. Native extensions have separate build instructions.

| Backend | Source directory | Python package | Guide |
| --- | --- | --- | --- |
| NVIDIA Triton | `nvidia/triton/` | `lightx2v_kernel.nvidia.triton` | [Usage and tuning](nvidia/triton/README.md) |
| NVIDIA CUDA | `nvidia/cuda/` | `lightx2v_kernel_nvidia_cuda` | [CUDA README](nvidia/cuda/README.md) |
| Intel XPU | `intel_xpu/` | `sycl_kernels` | [Intel XPU README](intel_xpu/README.md) |
| Apple Metal | `apple/` | `lightx2v_kernel_apple` | [Apple README](apple/README.md) |
