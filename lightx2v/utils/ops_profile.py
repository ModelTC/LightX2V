"""Request-local inference work, counted on the current accelerator and calling thread."""

import os
from collections import Counter
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from functools import partial
from math import prod
from time import perf_counter

import torch
from loguru import logger
from torch.utils._python_dispatch import TorchDispatchMode

from lightx2v.common.ops.compute_stats import attention_flops, convolution_flops, gemm_flops
from lightx2v.utils.core_op_stats import ops_local

try:
    from torch._higher_order_ops.triton_kernel_wrap import triton_kernel_wrapper_mutation
except ImportError:
    triton_kernel_wrapper_mutation = None

# Match actual dispatcher schemas. Extensions are optional; looking up their names
# here must not import a backend or require its kernels on other platforms.
_GEMM = {
    "aten::mm": 0,
    "aten::bmm": 0,
    "aten::addmm": 1,
    "aten::baddbmm": 1,
    "aten::_scaled_mm": 0,
    "aten::_int_mm": 0,
    "lightx2v_kernel::cutlass_scaled_fp8_mm_f16_accum_sm90": 0,
    "lightx2v_kernel::cutlass_scaled_fp8_mm_f16_accum_sm120": 0,
    "lightx2v_kernel::cutlass_scaled_fp8_mm_f32_accum_sm90": 0,
}
_ACCUM = {
    "aten::_int_mm": torch.int32,
    "lightx2v_kernel::cutlass_scaled_fp8_mm_f16_accum_sm90": torch.float16,
    "lightx2v_kernel::cutlass_scaled_fp8_mm_f16_accum_sm120": torch.float16,
    "lightx2v_kernel::cutlass_scaled_fp8_mm_f32_accum_sm90": torch.float32,
}
_CONV = {"aten::convolution", "aten::_convolution", "aten::cudnn_convolution", "aten::convolution_overrideable", "aten::_slow_conv2d_forward"}
_SDPA = {
    "aten::_scaled_dot_product_flash_attention",
    "aten::_scaled_dot_product_flash_attention_for_cpu",
    "aten::_scaled_dot_product_efficient_attention",
    "aten::_scaled_dot_product_cudnn_attention",
}
_MLU_XFORMERS = "xformers_cutlass::efficient_attention_forward_cutlass"
_NPU_FUSION_ATTENTION = "npu::npu_fusion_attention"
_MLU_SAGE = "lightx2v::mlu_sage_attention"
_MLU_FLASH = {"torch_mlu_ops::aot_flash_attention", "torch_mlu_ops::flash_attention"}
_FLASH = _MLU_FLASH | {_MLU_SAGE, "flash_attn::_flash_attn_forward", "flash_attn::_flash_attn_varlen_forward", "flash_attn_3::_flash_attn_forward"}


def _token_pairs(sq, sk, causal, bottom_right):
    if not causal:
        return sq * sk
    diagonal = min(sq, sk)
    rectangle = sq * max(sk - sq, 0) if bottom_right else sk * max(sq - sk, 0)
    return diagonal * (diagonal + 1) // 2 + rectangle


def _dense_pairs(q, k, causal, flash, bottom_right):
    seq, head = (1, 2) if flash else (2, 1)
    return q.shape[0] * q.shape[head] * _token_pairs(q.shape[seq], k.shape[seq], causal, bottom_right)


def _mlu_xformers_pairs(q, k, options):
    # MLU xFormers computes dense BSHD attention even with additive bias.
    if q.ndim != 4 or k.ndim != 4 or any(options.get(key) is not None for key in ("cu_seqlens_q", "cu_seqlens_k", "seqused_k")):
        return None
    if options.get("window_left", -1) >= 0 or options.get("window_right", -1) >= 0:
        return None
    return _dense_pairs(q, k, options.get("is_causal", False), flash=True, bottom_right=not options.get("is_topleft", False))


def _npu_fusion_attention_pairs(q, k, options):
    if options.get("sparse_mode", 0) or any(options.get(key) is not None for key in ("atten_mask", "padding_mask", "prefix")):
        return None
    layout = options.get("input_layout")
    q_ends = options.get("actual_seq_qlen")
    k_ends = options.get("actual_seq_kvlen")
    if layout == "BNSD" and not q_ends and not k_ends:
        return _dense_pairs(q, k, causal=False, flash=False, bottom_right=False)
    if layout != "TND" or not q_ends or not k_ends or len(q_ends) != len(k_ends):
        return None
    # TND provides cumulative end offsets as host integers, without a leading zero.
    pairs = q_start = k_start = 0
    for q_end, k_end in zip(q_ends, k_ends):
        pairs += (q_end - q_start) * (k_end - k_start)
        q_start, k_start = q_end, k_end
    return q.shape[1] * pairs


def _attention_pairs(q, k, options, flash):
    # SDPA uses BHSD and an upper-left causal triangle. FlashAttention uses
    # BSHD (or packed SHD) and aligns unequal-length causal sequences at the end.
    if any(options.get(key) is not None for key in ("attn_bias", "attn_mask", "page_table", "block_table", "leftpad_k", "seqused_q", "seqused_k", "k_new", "qv")):
        return None
    causal = options.get("causal", options.get("is_causal", False))
    allowed_right = (-1, 0) if causal else (-1,)
    if options.get("window_size_left", -1) >= 0 or options.get("window_size_right", -1) not in allowed_right or options.get("attention_chunk", 0):
        return None
    if flash and (q.ndim == 3 or k.ndim == 3):
        cu_q, cu_k = options.get("cu_seqlens_q"), options.get("cu_seqlens_k")
        if q.ndim != k.ndim or cu_q is None or cu_k is None:
            return None
        if cu_q.numel() == cu_k.numel() == 2:
            return q.shape[1] * _token_pairs(q.shape[0], k.shape[0], causal, True)
        # Packed lengths can live on device. Do not synchronize to read them.
        if cu_q.device.type == cu_k.device.type == "cpu":
            return q.shape[1] * sum(_token_pairs(sq, sk, causal, True) for sq, sk in zip(cu_q.diff().tolist(), cu_k.diff().tolist(), strict=True))
        return None
    return _dense_pairs(q, k, causal, flash, bottom_right=flash)


def _dtype_name(dtype):
    return str(dtype).removeprefix("torch.") if dtype is not None else "unknown"


class _OpsCounter(TorchDispatchMode):
    def __init__(self, device):
        super().__init__()
        self.device = device
        self.counts = Counter()
        self.gaps = Counter()
        self.observations = 0
        self.inside_owner = False

    def on_device(self, tensor):
        return tensor.device.type == self.device.type and (self.device.index is None or tensor.device.index == self.device.index)

    def add(self, kind, lhs, rhs, accum, ops):
        self.counts[kind, lhs, rhs, accum] += ops
        self.observations += 1

    def add_linear(self, a, output, lhs_dtype, rhs_dtype, accum=None):
        ops = gemm_flops(prod(a.shape[:-1]), output.shape[-1], a.shape[-1])
        self.add("gemm", lhs_dtype, rhs_dtype, accum, ops)

    def call_owned(self, method, *args, **kwargs):
        self.inside_owner = True
        try:
            return method(*args, **kwargs)
        finally:
            self.inside_owner = False

    def call_core(self, op, method, parameters, args, kwargs):
        if self.inside_owner:
            return method(op, *args, **kwargs)
        if op.compute_family == "moe":
            # The owning expert contract excludes the routing/combine matmuls.
            result = self.call_owned(method, op, *args, **kwargs)
            values = parameters.bind(op, *args, **kwargs).arguments
            x = values["input"]
            if self.on_device(x):
                facts = op.compute_stats(values, result)
                if "work" in facts:
                    self.add("moe", x.dtype, x.dtype, None, facts["work"]["logical_flops"])
                else:
                    self.gaps[type(op).__name__] += 1
            return result

        before = self.observations
        result = method(op, *args, **kwargs)
        output = result[0] if isinstance(result, tuple) else result
        if self.observations == before and isinstance(output, torch.Tensor) and self.on_device(output):
            # A direct extension call may bypass ATen. Only the owning core can
            # supply logical work here; input/output storage proves no precision.
            values = parameters.bind(op, *args, **kwargs).arguments
            facts = op.compute_stats(values, result)
            work = facts.get("work", {})
            ops = work.get("logical_flops", work.get("selected_logical_flops"))
            if ops is None:
                self.gaps[type(op).__name__] += 1
            else:
                self.add(op.compute_family, None, None, None, ops)
        return result

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        result = func(*args, **kwargs)
        if self.inside_owner or not args or not isinstance(args[0], torch.Tensor) or not self.on_device(args[0]):
            return result
        name = func._schema.name
        if name in _GEMM:
            offset = _GEMM[name]
            a, b = args[offset : offset + 2]
            self.add_linear(a, result, a.dtype, b.dtype, _ACCUM.get(name))
        elif name == "_C::cutlass_scaled_mm":
            output, a, b = args[:3]
            self.add_linear(a, output, a.dtype, b.dtype)
        elif name in _CONV:
            x, weight = args[:2]
            transposed = name in ("aten::convolution", "aten::_convolution", "aten::convolution_overrideable") and args[6]
            elements = x.numel() if transposed else result.numel()
            self.add("conv", x.dtype, weight.dtype, None, convolution_flops(elements, weight.shape))
        elif name in _SDPA or name in _FLASH or (self.device.type == "mlu" and name == _MLU_XFORMERS) or (self.device.type == "npu" and name == _NPU_FUSION_ATTENTION):
            q, k, v = args[:3]
            options = {field.name: value for field, value in zip(func._schema.arguments, args)}
            options.update(kwargs)
            if name in _MLU_FLASH:
                # MLU uses BSHD or packed SHD, with different names for cumulative lengths.
                if any(options.get(key) is not None for key in ("block_tables", "q2k_block_idx", "q2k_block_num", "variable_block_sizes")):
                    self.gaps[name + " (paged or sparse attention)"] += 1
                    return result
                # Dense additive bias does not change the BSHD matmul sizes.
                bias = options.get("attn_bias")
                if q.ndim == k.ndim == 4 and isinstance(bias, torch.Tensor) and bias.layout == torch.strided and bias.is_floating_point():
                    del options["attn_bias"]
                options["cu_seqlens_q"] = options.get("cu_seq_lens_q")
                options["cu_seqlens_k"] = options.get("cu_seq_lens_kv")
            if name == _MLU_XFORMERS:
                pairs = _mlu_xformers_pairs(q, k, options)
            elif name == _NPU_FUSION_ATTENTION:
                pairs = _npu_fusion_attention_pairs(q, k, options)
            else:
                pairs = _attention_pairs(q, k, options, name in _FLASH)
            if pairs is None:
                self.gaps[name + " (token pairs unavailable)"] += 1
            else:
                # The MLU Sage wrapper quantizes Q/K to int8 and leaves V unquantized.
                lhs, rhs = (torch.int8, torch.int8) if name == _MLU_SAGE else (q.dtype, k.dtype)
                self.add("attention.qk", lhs, rhs, None, attention_flops(pairs, q.shape[-1], 0))
                self.add("attention.pv", v.dtype, v.dtype, None, attention_flops(pairs, 0, v.shape[-1]))
        elif name == "lightx2v::sage_attn2_pretransposed_v":
            q, k, _ = args
            batch, sq, heads, dim = q.shape
            pairs = batch * heads * sq * k.shape[1]
            self.add("attention.qk", torch.int8, torch.int8, torch.int32, attention_flops(pairs, dim, 0))
            self.add("attention.pv", torch.float8_e4m3fn, torch.float8_e4m3fn, torch.float16, attention_flops(pairs, 0, dim))
        elif func.namespace not in ("aten", "prim", "prims"):
            self.gaps[name] += 1
        return result


def _profile_triton_kernel(mode, **kwargs):
    # PyTorch temporarily pops the mode before calling HOP implementations.
    result = triton_kernel_wrapper_mutation(**kwargs)
    if not mode.inside_owner and any(isinstance(arg, torch.Tensor) and mode.on_device(arg) for arg in kwargs["kwargs"].values()):
        mode.gaps["triton_kernel_wrapper_mutation"] += 1
    return result


if triton_kernel_wrapper_mutation is not None:
    triton_kernel_wrapper_mutation.py_impl(_OpsCounter)(_profile_triton_kernel)


def _report(tag, started, ended, elapsed, counts, gaps):
    rows = []
    totals = Counter()
    lines = [f"[Profile Ops] {tag}  {started} – {ended}  elapsed={elapsed:.6f} s", "operator | lhs × rhs | accumulator | operations | throughput"]
    for (kind, lhs, rhs, accum), operations in sorted(counts.items(), key=lambda item: (item[0][0], *map(_dtype_name, item[0][1:]))):
        domain = "unknown" if lhs is None else ("floating" if lhs.is_floating_point else "integer")
        unit = "TFLOP/s" if domain == "floating" else "TOP/s"
        totals[domain, unit] += operations
        rate = operations / elapsed / 1e12
        row = dict(operator=kind, lhs_dtype=_dtype_name(lhs), rhs_dtype=_dtype_name(rhs), accum_dtype=_dtype_name(accum), ops=operations, throughput=rate, unit=unit)
        rows.append(row)
        lines.append(f"{kind} | {row['lhs_dtype']} × {row['rhs_dtype']} | {row['accum_dtype']} | {operations:,} | {rate:.4f} {unit}")
    summary = []
    for (domain, unit), operations in sorted(totals.items()):
        rate = operations / elapsed / 1e12
        summary.append(dict(arithmetic=domain, ops=operations, throughput=rate, unit=unit))
        lines.append(f"{domain} total | | | {operations:,} | {rate:.4f} {unit}")
    if gaps:
        lines.append("Uncounted: " + ", ".join(sorted(gaps)))
    logger.info("\n".join(lines))
    return dict(tag=tag, started_at=started, ended_at=ended, elapsed_s=elapsed, rows=rows, totals=summary, gaps=dict(gaps))


@contextmanager
def _active_counter(device_type):
    counter = getattr(ops_local, "counter", None)
    with ExitStack() as stack:
        if counter is None:
            module = getattr(torch, device_type)
            index = module.current_device() if device_type != "cpu" and hasattr(module, "current_device") else None
            counter = stack.enter_context(_OpsCounter(torch.device(device_type, index)))
            ops_local.counter = counter
            stack.callback(delattr, ops_local, "counter")
        yield counter


@contextmanager
def pipeline_ops_scope(device_type):
    with _active_counter(device_type) as counter:
        start_ops = counter.counts.total()
        start_gaps = counter.gaps.copy() if os.getenv("LIGHTX2V_PROFILE_OPS_GAPS") == "1" else None
        yield
        ops = counter.counts.total() - start_ops
        if start_gaps is not None and (gaps := counter.gaps - start_gaps):
            logger.info(f"[Profile Ops] Uncounted: {dict(gaps)}")
    logger.info(f"[Pipeline] ops={ops}")


@contextmanager
def ops_scope(tag, measurement, *, device_type):
    module = getattr(torch, device_type)
    with _active_counter(device_type) as counter:
        counts = counter.counts.copy()
        gaps = counter.gaps.copy()
        synchronize = module.synchronize if counter.device.index is None else partial(module.synchronize, counter.device.index)
        synchronize()
        started_at = datetime.now(timezone.utc).isoformat()
        begin = perf_counter()
        yield measurement
        synchronize()
        elapsed = perf_counter() - begin
        ended_at = datetime.now(timezone.utc).isoformat()
        measurement.result = _report(tag, started_at, ended_at, elapsed, counter.counts - counts, counter.gaps - gaps)
