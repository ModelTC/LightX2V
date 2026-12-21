"""Per-token AdaLN modulation and residual gating from small conditioning tables."""

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


def indexed_affine(x, scale, bias, indices, *, modulate):
    if x.device.type != "cpu" and triton is not None:
        return _indexed_affine_cuda(x, scale, bias, indices, modulate)
    scale = scale.index_select(0, indices)
    if modulate:
        return x * (1.0 + scale) + bias.index_select(0, indices)
    return bias + scale * x


if triton is not None:
    _PRODUCT_DTYPES = {torch.bfloat16: tl.bfloat16, torch.float16: tl.float16, torch.float32: tl.float32}

    @triton.jit
    def _indexed_affine_kernel(
        X,
        Scale,
        Bias,
        Indices,
        Out,
        WIDTH: tl.constexpr,
        X_STRIDE: tl.constexpr,
        SCALE_STRIDE: tl.constexpr,
        BIAS_STRIDE: tl.constexpr,
        INDEX_STRIDE: tl.constexpr,
        PRODUCT_DTYPE: tl.constexpr,
        MODULATE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = col < WIDTH
        index = tl.load(Indices + row * INDEX_STRIDE).to(tl.int64)
        x = tl.load(X + row * X_STRIDE[0] + col * X_STRIDE[1], mask, 0).to(tl.float32)
        scale = tl.load(Scale + index * SCALE_STRIDE[0] + col * SCALE_STRIDE[1], mask, 0)
        if MODULATE:
            # Eager rounds both 1 + scale and the product before adding the shift.
            factor = (1.0 + scale.to(tl.float32)).to(scale.dtype).to(tl.float32)
            bias_row = index
        else:
            factor = scale.to(tl.float32)
            bias_row = row
        bias = tl.load(Bias + bias_row * BIAS_STRIDE[0] + col * BIAS_STRIDE[1], mask, 0).to(tl.float32)
        product = (x * factor).to(PRODUCT_DTYPE).to(tl.float32)
        tl.store(Out + row * WIDTH + col, product + bias, mask)

    @torch.library.custom_op("lightx2v::indexed_affine", mutates_args=(), device_types=("cuda", "xpu"))
    def _indexed_affine_cuda(x: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor, indices: torch.Tensor, modulate: bool) -> torch.Tensor:
        out = _affine_output(x, scale, bias, indices, modulate)
        rows, width = x.shape
        if out.numel():
            block = min(2048, triton.next_power_of_2(width))
            product_dtype = _PRODUCT_DTYPES[torch.promote_types(x.dtype, scale.dtype)]
            with torch.get_device_module(x.device).device(x.device):
                _indexed_affine_kernel[(rows, triton.cdiv(width, block))](
                    x, scale, bias, indices, out, width, x.stride(), scale.stride(), bias.stride(), indices.stride(0), product_dtype, modulate, block, enable_fp_fusion=False
                )
        return out

    @_indexed_affine_cuda.register_fake
    def _affine_output(x, scale, bias, indices, modulate):
        dtype = torch.promote_types(torch.promote_types(x.dtype, scale.dtype), bias.dtype)
        return x.new_empty(x.shape, dtype=dtype)
