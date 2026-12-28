# SPDX-License-Identifier: Apache-2.0
import torch
import torch_mlu_ops as tmo

from lightx2v_platform.ops.activation.cambricon_mlu.swiglu7 import swiglu7


def _experts(x, ids, probs, gate_up, down):
    experts = len(gate_up)
    expand, combine, counts, _ = tmo.moe_gen_idx(ids.int().contiguous(), experts)
    hidden = tmo.group_gemm(x.contiguous(), gate_up, counts, expand, None, None, None, len(x))
    act = swiglu7(hidden)
    del hidden
    values = tmo.group_gemm(act, down, counts, None, None, None, None, len(x))
    del act
    return tmo.moe_combine_result(values, probs, combine, None, None, 0, experts)


def grouped_moe(x, ids, probs, gate_up, down, chunk_size):
    tokens, heads, _ = x.shape
    step = chunk_size or max(tokens, 1)
    out = torch.empty_like(x)
    for head, (gu, dw) in enumerate(zip(gate_up.chunk(heads), down.chunk(heads))):
        for start in range(0, tokens, step):
            rows = slice(start, start + step)
            out[rows, head] = _experts(x[rows, head], ids[head, rows], probs[head, rows], gu, dw)
    return out
