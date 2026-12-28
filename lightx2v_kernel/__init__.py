"""LightX2V kernels shared with the main Python distribution."""

from pkgutil import extend_path

# Older NVIDIA wheels also provide lightx2v_kernel.common_ops, gemm and conv3d.
# Keep those modules discoverable without loading CUDA during a Triton import.
__path__ = extend_path(__path__, __name__)
