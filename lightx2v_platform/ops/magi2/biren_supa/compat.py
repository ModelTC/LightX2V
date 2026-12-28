# SPDX-License-Identifier: Apache-2.0
"""SUPA workarounds for native PyTorch operators used by Qwen and TurboVAE."""

import torch
import torch.nn.functional as F


def install():
    # BR166M has no backend for RepeatInterleave, which PyTorch's math SDPA invokes
    # when enable_gqa=True (e.g. Qwen3.5-27B text encoder). Expand KV via view/expand instead.
    if not getattr(F.scaled_dot_product_attention, "_biren_gqa_patched", False):
        _orig_sdpa = F.scaled_dot_product_attention

        def _biren_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
            if enable_gqa and query.device.type == "supa" and key.shape[-3] != query.shape[-3]:
                g = query.shape[-3] // key.shape[-3]
                k_shape = list(key.shape)
                v_shape = list(value.shape)
                key = key.unsqueeze(-3).expand(*k_shape[:-3], k_shape[-3], g, k_shape[-2], k_shape[-1]).reshape(*k_shape[:-3], query.shape[-3], k_shape[-2], k_shape[-1]).contiguous()
                value = value.unsqueeze(-3).expand(*v_shape[:-3], v_shape[-3], g, v_shape[-2], v_shape[-1]).reshape(*v_shape[:-3], query.shape[-3], v_shape[-2], v_shape[-1]).contiguous()
                enable_gqa = False
            return _orig_sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa)

        _biren_sdpa._biren_gqa_patched = True
        F.scaled_dot_product_attention = _biren_sdpa

    # BR166M conv1d kernel rejects BF16/FP32 or BF16 depthwise conv1d (used in Qwen3.5 GatedDeltaNet).
    if not getattr(F.conv1d, "_biren_conv1d_patched", False):
        _orig_conv1d = F.conv1d

        def _biren_conv1d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
            if input.device.type == "supa":
                s = stride[0] if isinstance(stride, (tuple, list)) else stride
                pad = padding[0] if isinstance(padding, (tuple, list)) else padding
                dil = dilation[0] if isinstance(dilation, (tuple, list)) else dilation
                # Depthwise conv1d (used by Qwen3.5 GatedDeltaNet): BR166M native conv1d hits UMA16 error.
                if input.ndim == 3 and groups == input.shape[1] == weight.shape[0] and weight.shape[1] == 1 and s == 1 and dil == 1 and isinstance(pad, int):
                    orig_dtype = input.dtype
                    x = input.float()
                    w = weight.float()
                    if pad > 0:
                        x = F.pad(x, (pad, pad))
                    k = w.shape[2]
                    l_out = x.shape[2] - k + 1
                    acc = x[:, :, 0:l_out] * w[:, 0, 0].view(1, -1, 1)
                    for ki in range(1, k):
                        acc = acc + x[:, :, ki : ki + l_out] * w[:, 0, ki].view(1, -1, 1)
                    if bias is not None:
                        acc = acc + bias.float().view(1, -1, 1)
                    return acc.to(orig_dtype)
            return _orig_conv1d(input, weight, bias=bias, stride=stride, padding=padding, dilation=dilation, groups=groups)

        _biren_conv1d._biren_conv1d_patched = True
        F.conv1d = _biren_conv1d

    # BR166M cumsum only supports 1D/2D/3D tensors (Qwen3.5 GatedDeltaNet calls 4D cumsum(dim=3)).
    if not getattr(torch.Tensor.cumsum, "_biren_cumsum_patched", False):
        _orig_tensor_cumsum = torch.Tensor.cumsum
        _orig_torch_cumsum = torch.cumsum

        def _biren_cumsum(t, dim, *, dtype=None):
            if t.device.type == "supa" and t.ndim > 3 and t.numel() and isinstance(dim, int):
                source = t.movedim(dim, -1).contiguous()
                rows = source.view(-1, source.size(-1))
                result = _orig_tensor_cumsum(rows, -1, dtype=dtype)
                return result.view_as(source).movedim(-1, dim).contiguous()
            return _orig_tensor_cumsum(t, dim, dtype=dtype)

        def _biren_torch_cumsum(input, dim, *, dtype=None, out=None):
            if out is None and input.device.type == "supa" and input.ndim > 3:
                return _biren_cumsum(input, dim, dtype=dtype)
            return _orig_torch_cumsum(input, dim, dtype=dtype, out=out)

        _biren_cumsum._biren_cumsum_patched = True
        torch.Tensor.cumsum = _biren_cumsum
        torch.cumsum = _biren_torch_cumsum

    # BR166M stock Conv3d hits SUDNN reorder segfault; decompose along T into K_t Conv2d calls.
    if not getattr(F.conv3d, "_biren_conv3d_patched", False):
        from torch.nn.modules.utils import _triple

        _orig_conv3d = F.conv3d
        _orig_nn_conv3d_fwd = torch.nn.Conv3d._conv_forward

        def _biren_conv3d_via_conv2d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
            if input.device.type != "supa" or input.ndim != 5 or isinstance(padding, str):
                return _orig_conv3d(input, weight, bias, stride, padding, dilation, groups)
            s_t, s_h, s_w = _triple(stride)
            p_t, p_h, p_w = _triple(padding)
            d_t, d_h, d_w = _triple(dilation)
            n, c_in, t, h, w = input.shape
            c_out, _, k_t, _, _ = weight.shape
            x = F.pad(input, (0, 0, 0, 0, p_t, p_t)) if p_t > 0 else input
            t_cur = x.shape[2]
            t_out = (t_cur - d_t * (k_t - 1) - 1) // s_t + 1
            out_2d = None
            for kt in range(k_t):
                t0 = kt * d_t
                t_end = t0 + t_out * s_t
                if n == 1:
                    x_t = x[0, :, t0:t_end:s_t].transpose(0, 1).contiguous()
                else:
                    x_t = x[:, :, t0:t_end:s_t].permute(0, 2, 1, 3, 4).contiguous().reshape(n * t_out, c_in, h, w)
                w_t = weight[:, :, kt].contiguous()
                y_t = F.conv2d(
                    x_t,
                    w_t,
                    bias if kt == 0 else None,
                    stride=(s_h, s_w),
                    padding=(p_h, p_w),
                    dilation=(d_h, d_w),
                    groups=groups,
                )
                out_2d = y_t if out_2d is None else (out_2d + y_t)
            h_out, w_out = out_2d.shape[-2], out_2d.shape[-1]
            if n == 1:
                return out_2d.transpose(0, 1).contiguous().unsqueeze(0)
            return out_2d.view(n, t_out, c_out, h_out, w_out).permute(0, 2, 1, 3, 4).contiguous()

        _biren_conv3d_via_conv2d._biren_conv3d_patched = True
        F.conv3d = _biren_conv3d_via_conv2d

        def _biren_nn_conv3d_forward(self, input, weight, bias):
            if input.device.type == "supa":
                if self.padding_mode != "zeros":
                    input = F.pad(input, self._reversed_padding_repeated_twice, mode=self.padding_mode)
                    return F.conv3d(input, weight, bias, self.stride, (0, 0, 0), self.dilation, self.groups)
                return F.conv3d(input, weight, bias, self.stride, self.padding, self.dilation, self.groups)
            return _orig_nn_conv3d_fwd(self, input, weight, bias)

        torch.nn.Conv3d._conv_forward = _biren_nn_conv3d_forward
