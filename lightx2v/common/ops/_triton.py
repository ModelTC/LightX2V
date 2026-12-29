"""Optional Triton support for pointwise kernels."""

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = tl = None

TRITON_POINTWISE_DEVICES = ("cuda", "xpu") if triton is not None else ()
