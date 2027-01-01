"""Per-token AdaLN modulation and residual gating from small conditioning tables."""

import torch

from ._triton import TRITON_POINTWISE_DEVICES, is_plain_npu_nd, npu_num_vectorcore, tl, triton


def indexed_affine(x, scale, bias, indices, *, modulate):
    if x.device.type in TRITON_POINTWISE_DEVICES and (
        x.device.type != "npu" or (not torch.is_grad_enabled() and x.stride(-1) == 1 and scale.stride(-1) == 1 and bias.stride(-1) == 1 and is_plain_npu_nd(x, scale, bias, indices))
    ):
        return _indexed_affine_triton(x, scale, bias, indices, modulate)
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

    @triton.jit(do_not_specialize=["rows", "num_programs"])
    def _indexed_affine_npu_kernel(
        X,
        Scale,
        Bias,
        Indices,
        Out,
        rows,
        num_programs,
        WIDTH: tl.constexpr,
        X_STRIDE_R,
        SCALE_STRIDE_R,
        BIAS_STRIDE_R,
        INDEX_STRIDE,
        PRODUCT_DTYPE: tl.constexpr,
        MODULATE: tl.constexpr,
        BLOCK: tl.constexpr,
        TILES_PER_ROW: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        total_tiles = rows.to(tl.int64) * TILES_PER_ROW
        c_offs = tl.arange(0, BLOCK)
        tile_idx = pid
        while tile_idx < total_tiles:
            row = tile_idx // TILES_PER_ROW
            tile = (tile_idx % TILES_PER_ROW).to(tl.int32)
            col = tile * BLOCK + c_offs
            mask = col < WIDTH
            index = tl.load(Indices + row * INDEX_STRIDE).to(tl.int64)
            x_row_ptr = X + row * X_STRIDE_R
            scale_row_ptr = Scale + index * SCALE_STRIDE_R
            x = tl.load(x_row_ptr + col, mask, 0).to(tl.float32)
            scale = tl.load(scale_row_ptr + col, mask, 0)
            if MODULATE:
                factor = (1.0 + scale.to(tl.float32)).to(scale.dtype).to(tl.float32)
                bias_row_ptr = Bias + index * BIAS_STRIDE_R
            else:
                factor = scale.to(tl.float32)
                bias_row_ptr = Bias + row * BIAS_STRIDE_R
            bias = tl.load(bias_row_ptr + col, mask, 0).to(tl.float32)
            product = (x * factor).to(PRODUCT_DTYPE).to(tl.float32)
            tl.store(Out + row * WIDTH + col, product + bias, mask)
            tile_idx += num_programs

    @torch.library.custom_op("lightx2v::indexed_affine", mutates_args=(), device_types=None)
    def _indexed_affine_triton(x: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor, indices: torch.Tensor, modulate: bool) -> torch.Tensor:
        out = _affine_output(x, scale, bias, indices, modulate)
        rows, width = x.shape
        if out.numel():
            product_dtype = _PRODUCT_DTYPES[torch.promote_types(x.dtype, scale.dtype)]
            if x.device.type == "npu":
                # Pick the largest power-of-2 tile <= 2048 dividing width to avoid masked tail stalls on A2.
                block = max(16, min(2048, triton.next_power_of_2(width)))
                if width % block != 0:
                    div_block = block
                    while div_block > 64 and width % div_block != 0:
                        div_block //= 2
                    if width % div_block == 0:
                        block = div_block
                tiles_per_row = triton.cdiv(width, block)
                dev_idx = x.device.index if x.device.index is not None else torch.npu.current_device()
                num_programs = min(npu_num_vectorcore(dev_idx) * 8, rows * tiles_per_row, 65535)
                with torch.get_device_module(x.device).device(x.device):
                    _indexed_affine_npu_kernel[(num_programs,)](
                        x,
                        scale,
                        bias,
                        indices,
                        out,
                        rows,
                        num_programs,
                        WIDTH=width,
                        X_STRIDE_R=x.stride(0),
                        SCALE_STRIDE_R=scale.stride(0),
                        BIAS_STRIDE_R=bias.stride(0),
                        INDEX_STRIDE=indices.stride(0),
                        PRODUCT_DTYPE=product_dtype,
                        MODULATE=modulate,
                        BLOCK=block,
                        TILES_PER_ROW=tiles_per_row,
                    )
            else:
                block = min(2048, triton.next_power_of_2(width))
                with torch.get_device_module(x.device).device(x.device):
                    _indexed_affine_kernel[(rows, triton.cdiv(width, block))](
                        x, scale, bias, indices, out, width, x.stride(), scale.stride(), bias.stride(), indices.stride(0), product_dtype, modulate, block, enable_fp_fusion=False
                    )
        return out

    @_indexed_affine_triton.register_fake
    def _affine_output(x, scale, bias, indices, modulate):
        dtype = torch.promote_types(torch.promote_types(x.dtype, scale.dtype), bias.dtype)
        return x.new_empty(x.shape, dtype=dtype)
