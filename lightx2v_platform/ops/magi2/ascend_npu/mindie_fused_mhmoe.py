# SPDX-License-Identifier: Apache-2.0
"""MindIE-SD ``fused_mhmoe`` adapter for official MAGI-2 multi-head MoE layers (Ascend NPU).

MindIE-SD performs no weight quantization: the caller owns the MAGI-2 mixed
quantization business logic (routed W4A4 MXFP4 clip 7.25 + shared/modality W8A8
MXFP8, both OCP group 32 with E8M0 scales) and hands already packed ``uint8``
tensors plus scales to MindIE-SD's two-phase public API:

* :func:`mindiesd.prepare_mhmoe_weights` is called once per layer (cached in
  :data:`_WEIGHTS_CACHE` keyed by the weight tensor addresses) and returns an
  opaque :class:`mindiesd.MHMoEWeights` bundle.  The adapter splits the packed
  ``[1 + num_modality, ...]`` shared/modality stack into ``shared_expert``
  (slot 0) and ``modality_expert`` (slots 1..N); MindIE-SD re-merges the two
  adjacent slices into the kernel stack, so the split is zero-copy.
* :func:`mindiesd.fused_mhmoe` runs every forward with the cached bundle and
  the per-request ``modality_group_sizes``.

Four quantization paths are supported by this adapter:

* ``moe_precision="mixed"``  : routed W4A4 MXFP4 + shared/modality W8A8 MXFP8;
* ``moe_precision="w8a8"``   : routed + shared/modality all W8A8 MXFP8
  (``packing="mxfp8_e4m3fn"`` -> ``local_moe_ffn_w8a8``);
* ``moe_precision="w4a4"``   : routed + shared/modality all W4A4 MXFP4
  (``packing="mxfp4_e2m1"`` on both -> ``local_moe_ffn_w4a4``);
* ``moe_precision="bf16"``   : no quantization, BF16 routed + shared/modality.

The ``w8a8`` path uses the same two-phase interface: MindIE-SD infers the
routed packing from the uint8 weight / E8M0 scale inner dimension ratio and
dispatches ``local_moe_ffn_w8a8`` for ``mxfp8_e4m3fn``.

The quantizers below are self-contained (ported from the removed MindIE-SD
reference quantizers / vllm-omni ``mhmoe_quant.py``) and match the Ascend 950
device kernels bit-for-bit:

* FP4 E2M1 signed LUT, exact RNE ties-to-even, packed lo=even / hi=odd;
* E4M3FN exact RNE encoder, saturating to +/-448;
* E8M0 scale exponent ``clamp((bits(amax * inv_max) + 0x7FFFFF) >> 23, 1, 253)``.

Official MAGI-2 geometry is rectangular (hidden 6144, 16 heads x head_dim 512
= split/merge dim 8192); MindIE-SD derives ``num_heads`` from
the split-linear output width and keeps ``hidden_size`` from the split-linear
input width (``MHMoEConfig.hidden_size`` / ``MHMoEConfig.split_merge_dim``).
"""

from __future__ import annotations

import inspect
import logging
import os
import struct

import torch

NATIVE_MOE_BACKEND = "native"
MINDIE_FUSED_MOE_BACKEND = "mindie_fused"
MINDIE_FUSED_BF16_MOE_BACKEND = "mindie_fused_bf16"
MINDIE_FUSED_W8A8_MOE_BACKEND = "mindie_fused_w8a8"
MINDIE_FUSED_W4A4_MOE_BACKEND = "mindie_fused_w4a4"
MINDIE_MOE_BACKENDS = (
    MINDIE_FUSED_MOE_BACKEND,
    MINDIE_FUSED_BF16_MOE_BACKEND,
    MINDIE_FUSED_W8A8_MOE_BACKEND,
    MINDIE_FUSED_W4A4_MOE_BACKEND,
)
VALID_MOE_BACKENDS = (NATIVE_MOE_BACKEND,) + MINDIE_MOE_BACKENDS

MX_GROUP_SIZE = 32
QUANT_PRECISION_MIXED = "mixed"
QUANT_PRECISION_W8A8 = "w8a8"
QUANT_PRECISION_W4A4 = "w4a4"
QUANT_PRECISION_BF16 = "bf16"
VALID_MOE_PRECISIONS = (QUANT_PRECISION_MIXED, QUANT_PRECISION_W8A8, QUANT_PRECISION_W4A4, QUANT_PRECISION_BF16)

# Raw official-BF16 target names (relative to ``blocks.N.mlp``) that are replaced
# by packed uint8 (mixed) or transposed/stacked BF16 (bf16) weights under
# ``blocks.N.mlp.mindie``.
MINDIE_RAW_MOE_KEYS = (
    "moe_mlp.experts.w13_weight",
    "moe_mlp.experts.w2",
    "shared_expert_fc1.weight",
    "shared_expert_fc2.weight",
    "modality_specific_shared_expert_fc1.weight",
    "modality_specific_shared_expert_fc2.weight",
)

# Packed quantized weight leaf names under ``blocks.N.mlp.mindie``.
MINDIE_PACKED_LEAF_NAMES = (
    "w_gate_weight",
    "w_gate_weight_scale",
    "w_up_weight",
    "w_up_weight_scale",
    "w_down_weight",
    "w_down_weight_scale",
    "w_shared_fc1",
    "w_shared_fc1_scale",
    "w_shared_fc2",
    "w_shared_fc2_scale",
)

# Unquantized BF16 leaf names under ``blocks.N.mlp.mindie`` (MindIE d512 BF16).
MINDIE_BF16_LEAF_NAMES = (
    "w_gate_weight",
    "w_up_weight",
    "w_down_weight",
    "w_shared_fc1",
    "w_shared_fc2",
)

# MindIE-SD mixed d512 kernel contract for official MAGI-2 (W4A4 routed + W8A8 shared).
_MINDIE_D512_CONTRACT = {
    "moe_head_dim": 512,
    "hidden_size": 6144,
    "moe_num_heads": 16,
    "moe_num_experts": 256,
    "moe_top_k": 8,
    "moe_expert_intermediate_size": 2048,
    "num_modality": 3,
}

# IEEE-754 FP32 constants matching the Ascend 950 kernel bit-for-bit.
_INV_FP4_7_25_F32: float = struct.unpack("<f", struct.pack("<I", 0x3E0D3DCB))[0]
_INV_E4M3_MAX_F32: float = struct.unpack("<f", struct.pack("<I", 0x3B124925))[0]

_MINDIESD = None
# Per-layer cache: tensor-address key -> ``mindiesd.MHMoEWeights`` bundle
# returned by ``prepare_mhmoe_weights`` (built once, reused on every step).
_WEIGHTS_CACHE: dict[tuple, object] = {}
_MAX_WEIGHTS_CACHE_ENTRIES = 128
# Per-step HEAD-parallel exchange token counts (``token_state={"split_sizes": ...}``).
# One all-gather per DiT step replaces MindIE-SD's per-layer all-gather +
# ``.item()`` host synchronization in ``_resolve_split_sizes``.
_TOKEN_STATE: dict = {"split_sizes": None, "local_tokens": -1}
_FUSED_MHMoe_TOKEN_STATE_PARAM: bool | None = None
_ACTIVE_LOGGED = False
_PARAMS_LOG_STATE = {"prepare": False, "forward": False, "layers": set()}


def begin_mhmoe_step() -> None:
    """Drop cached exchange token counts at the start of one DiT step."""
    _TOKEN_STATE["split_sizes"] = None
    _TOKEN_STATE["local_tokens"] = -1


def _resolve_token_state(hidden_states: torch.Tensor, weights: object, tokens: int, mindiesd) -> dict | None:
    """Return MindIE-SD's HEAD-parallel ``token_state`` hint for this step (or None)."""
    parallel_config = getattr(weights, "parallel_config", None)
    if parallel_config is None or int(getattr(parallel_config, "head_parallel_size", 1)) <= 1:
        return None
    cached = _TOKEN_STATE["split_sizes"]
    if cached is not None and _TOKEN_STATE["local_tokens"] == tokens:
        return {"split_sizes": cached}
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_initialized():
        return None
    from mindiesd.layers.mhmoe.parallel import resolve_topology

    topology = resolve_topology(weights.config, parallel_config)
    group = topology.exchange_group
    if group is None:
        return None
    local_count = torch.tensor([int(tokens)], dtype=torch.int64, device=hidden_states.device)
    counts = [torch.empty_like(local_count) for _ in range(int(topology.head_parallel_size))]
    dist.all_gather(counts, local_count, group=group)
    split_sizes = tuple(int(count.item()) for count in counts)
    _TOKEN_STATE["split_sizes"] = split_sizes
    _TOKEN_STATE["local_tokens"] = int(tokens)
    return {"split_sizes": split_sizes}


def _tensor_desc(name: str, tensor: object, *, indent: str = "  ") -> str:
    """Metadata-only tensor description (never reads values / syncs NPU)."""
    if tensor is None:
        return f"{indent}{name}: None"
    if isinstance(tensor, tuple):
        parts = [f"{indent}{name}: tuple(len={len(tensor)})"]
        for i, item in enumerate(tensor):
            parts.append(_tensor_desc(f"{name}[{i}]", item, indent=indent + "  "))
        return "\n".join(parts)
    if not isinstance(tensor, torch.Tensor):
        return f"{indent}{name}: {type(tensor).__name__}={tensor!r}"
    return (
        f"{indent}{name}: Tensor(shape={tuple(tensor.shape)}, dtype={tensor.dtype}, device={tensor.device}, "
        f"stride={tuple(tensor.stride())}, contiguous={tensor.is_contiguous()}, numel={tensor.numel()}, "
        f"nbytes={tensor.numel() * tensor.element_size()}, data_ptr=0x{tensor.data_ptr():x}, "
        f"storage_offset={tensor.storage_offset()})"
    )


def _emit_params_block(lines: list[str]) -> None:
    """Log a detailed parameter block and optionally append it to MAGI2_MHMOE_PARAMS_DUMP."""
    text = "\n".join(lines)
    logging.getLogger(__name__).info("%s", text)
    dump_path = os.environ.get("MAGI2_MHMOE_PARAMS_DUMP", "").strip()
    if dump_path:
        try:
            parent = os.path.dirname(dump_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(dump_path, "a", encoding="utf-8") as handle:
                handle.write(text + "\n")
        except OSError as exc:  # pragma: no cover - depends on runtime filesystem
            logging.getLogger(__name__).warning("failed to append fused_mhmoe param dump %s: %s", dump_path, exc)


# --------------------------------------------------------------------------
# Local MXFP4 / MXFP8 quantizers (moved up from MindIE-SD into LightX2V)
# --------------------------------------------------------------------------
def _is_valid_int(val: object) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _e8m0_to_f32(e_i32: torch.Tensor) -> torch.Tensor:
    """Decode OCP MX E8M0 biased exponents (0..255) to exact IEEE-754 FP32."""
    e = e_i32.to(torch.int32)
    bits = torch.bitwise_left_shift(e, 23)
    zero_bits = torch.tensor(0x00400000, dtype=torch.int32, device=e.device)
    nan_bits = torch.tensor(0x7FC00000, dtype=torch.int32, device=e.device)
    bits = torch.where(e == 0, zero_bits, bits)
    bits = torch.where(e == 0xFF, nan_bits, bits)
    return bits.view(torch.float32)


def _compute_e8m0_ceil(amax_f32: torch.Tensor, inv_max_f32: float) -> torch.Tensor:
    """Compute exact IEEE-754 clamp((bits(amax * inv_max) + 0x7FFFFF) >> 23, 1, 253)."""
    inv_t = torch.tensor(inv_max_f32, dtype=torch.float32, device=amax_f32.device)
    scaled = (amax_f32.to(torch.float32) * inv_t).contiguous()
    bits = scaled.view(torch.int32) & 0x7FFFFFFF
    return torch.clamp(torch.bitwise_right_shift(bits + 0x007FFFFF, 23), 1, 253)


def _quantize_fp4_e2m1_codes_rne_i32(x_f32: torch.Tensor) -> torch.Tensor:
    """Round FP32 values to 4-bit OCP FP4 E2M1 codes (0..15) using exact RNE ties-to-even."""
    x_c = x_f32.contiguous()
    sign = (x_c.view(torch.int32) < 0).to(torch.int32) << 3
    ax = x_c.abs()
    mag = (
        (ax > 0.25).to(torch.int32)
        + (ax >= 0.75).to(torch.int32)
        + (ax > 1.25).to(torch.int32)
        + (ax >= 1.75).to(torch.int32)
        + (ax > 2.50).to(torch.int32)
        + (ax >= 3.50).to(torch.int32)
        + (ax > 5.00).to(torch.int32)
    )
    return mag | sign


def _pack_fp4_e2m1(x_f32: torch.Tensor) -> torch.Tensor:
    """Quantize FP32 [..., K] (even K) -> packed uint8 [..., K // 2] (lo=even, hi=odd)."""
    if x_f32.shape[-1] % 2 != 0:
        raise ValueError(f"Last dimension must be even for FP4 packing, got {tuple(x_f32.shape)}")
    codes = _quantize_fp4_e2m1_codes_rne_i32(x_f32)
    packed = codes[..., 0::2] | (codes[..., 1::2] << 4)
    return packed.to(torch.uint8).contiguous()


def _encode_f32_to_e4m3fn_u8(val_f32: torch.Tensor) -> torch.Tensor:
    """Encode FP32 to OCP FP8 E4M3FN uint8 using exact RNE (saturates to +/-448)."""
    x = val_f32.to(torch.float32).contiguous()
    sign = (x.view(torch.int32) < 0).to(torch.int32) << 7
    ax = x.abs().clamp(max=448.0).contiguous()
    ax_i32 = ax.view(torch.int32)

    e32 = torch.bitwise_right_shift(ax_i32, 23) & 0xFF
    m32 = ax_i32 & 0x7FFFFF
    m3 = torch.bitwise_right_shift(m32, 20)
    rem = m32 & 0xFFFFF
    inc = ((rem > 0x80000) | ((rem == 0x80000) & ((m3 & 1) == 1))).to(torch.int32)
    code_norm = (torch.bitwise_left_shift(e32 - 120, 3) | m3) + inc
    code_sub = torch.round(ax * 512.0).to(torch.int32)

    mag = torch.where(ax_i32 < 0x3C800000, code_sub, code_norm)
    return (sign | mag).to(torch.uint8).contiguous()


def quantize_mxfp4_tensor(
    w: torch.Tensor,
    *,
    chunk_rows: int = 65536,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize BF16/FP32 [..., K] (K % 32 == 0) -> MXFP4 clip725 (q_u8, s_u8)."""
    if not _is_valid_int(chunk_rows) or chunk_rows <= 0:
        raise ValueError(f"chunk_rows must be a positive int, got {chunk_rows!r}")
    if w.shape[-1] % MX_GROUP_SIZE != 0:
        raise ValueError(f"Last dim K must be a multiple of {MX_GROUP_SIZE}, got {tuple(w.shape)}")

    lead = w.shape[:-1]
    k = int(w.shape[-1])
    n_groups = k // MX_GROUP_SIZE
    flat_w = w.detach().reshape(-1, k)
    total_rows = int(flat_w.shape[0])
    dev = w.device

    q_out = torch.empty((total_rows, k // 2), dtype=torch.uint8, device=dev)
    s_out = torch.empty((total_rows, n_groups), dtype=torch.uint8, device=dev)
    for r0 in range(0, total_rows, chunk_rows):
        r1 = min(r0 + chunk_rows, total_rows)
        g = flat_w[r0:r1].to(torch.float32).contiguous().reshape(r1 - r0, n_groups, MX_GROUP_SIZE)
        amax = g.abs().amax(dim=-1)
        e_best = _compute_e8m0_ceil(amax, _INV_FP4_7_25_F32)
        inv_scale = _e8m0_to_f32(254 - e_best).unsqueeze(-1)
        q_out[r0:r1] = _pack_fp4_e2m1((g * inv_scale).reshape(r1 - r0, k))
        s_out[r0:r1] = e_best.to(torch.uint8)

    return q_out.reshape(*lead, k // 2).contiguous(), s_out.reshape(*lead, n_groups).contiguous()


def quantize_mxfp8_tensor(
    w: torch.Tensor,
    *,
    chunk_rows: int = 65536,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize BF16/FP32 [..., K] (K % 32 == 0) -> OCP MXFP8 E4M3FN (q_u8, s_u8)."""
    if not _is_valid_int(chunk_rows) or chunk_rows <= 0:
        raise ValueError(f"chunk_rows must be a positive int, got {chunk_rows!r}")
    if w.shape[-1] % MX_GROUP_SIZE != 0:
        raise ValueError(f"Last dim K must be a multiple of {MX_GROUP_SIZE}, got {tuple(w.shape)}")

    lead = w.shape[:-1]
    k = int(w.shape[-1])
    n_groups = k // MX_GROUP_SIZE
    flat_w = w.detach().reshape(-1, k)
    total_rows = int(flat_w.shape[0])
    dev = w.device

    q_out = torch.empty((total_rows, k), dtype=torch.uint8, device=dev)
    s_out = torch.empty((total_rows, n_groups), dtype=torch.uint8, device=dev)
    for r0 in range(0, total_rows, chunk_rows):
        r1 = min(r0 + chunk_rows, total_rows)
        g = flat_w[r0:r1].to(torch.float32).contiguous().reshape(r1 - r0, n_groups, MX_GROUP_SIZE)
        amax = g.abs().amax(dim=-1)
        e_code = _compute_e8m0_ceil(amax, _INV_E4M3_MAX_F32)
        inv_scale = _e8m0_to_f32(254 - e_code).unsqueeze(-1)
        q_out[r0:r1] = _encode_f32_to_e4m3fn_u8((g * inv_scale).reshape(r1 - r0, k))
        s_out[r0:r1] = e_code.to(torch.uint8)

    return q_out.reshape(*lead, k).contiguous(), s_out.reshape(*lead, n_groups).contiguous()


# --------------------------------------------------------------------------
# MindIE-SD entry / config helpers
# --------------------------------------------------------------------------
def _load_mindiesd():
    """Import MindIE-SD lazily; the native path never pays for it."""
    global _MINDIESD
    if _MINDIESD is not None:
        return _MINDIESD
    try:
        import mindiesd
    except ImportError as exc:  # pragma: no cover - depends on runtime image
        raise ImportError("magi2_moe_backend='mindie_fused*' requires MindIE-SD (with the fused_mhmoe entry) on PYTHONPATH; install MindIE-SD or use magi2_moe_backend='native'") from exc
    if not callable(getattr(mindiesd, "fused_mhmoe", None)):
        raise ImportError("Installed MindIE-SD does not export fused_mhmoe; build the branch that provides mindiesd.layers.fused_mhmoe and rebuild its PTA plugin")
    for attr in (
        "prepare_mhmoe_weights",
        "MHMoEWeights",
    ):
        if not hasattr(mindiesd, attr):
            raise ImportError(f"Installed MindIE-SD does not export {attr}; this adapter requires the two-phase prepare_mhmoe_weights / fused_mhmoe interface (MindIE-SD PR #1235 head)")
    _MINDIESD = mindiesd
    return mindiesd


def validate_mindie_official_arch(arch) -> None:
    """Validate that ``arch`` matches the MindIE-SD d512 kernel contract."""
    actual = {
        "moe_head_dim": arch.split_merge_dim // arch.moe_num_heads if arch.moe_num_heads else -1,
        "hidden_size": arch.hidden_size,
        "moe_num_heads": arch.moe_num_heads,
        "moe_num_experts": arch.moe_num_experts,
        "moe_top_k": arch.moe_top_k,
        "moe_expert_intermediate_size": arch.moe_expert_intermediate_size,
        "num_modality": arch.num_modality,
    }
    mismatched = [f"{key}: expected {expected}, got {actual[key]}" for key, expected in _MINDIE_D512_CONTRACT.items() if actual[key] != expected]
    if mismatched:
        raise ValueError("magi2_moe_backend='mindie_fused*' requires the MindIE-SD d512 kernel geometry:\n  " + "\n  ".join(mismatched))
    if arch.moe_route_norm is not True or arch.moe_score_func != "sigmoid":
        raise ValueError(f"magi2_moe_backend='mindie_fused*' requires moe_route_norm=True and moe_score_func='sigmoid', got route_norm={arch.moe_route_norm!r}, score_func={arch.moe_score_func!r}")


def _pop_and_validate_raw_moe(
    raw: dict[str, torch.Tensor],
    *,
    prefix: str,
    hidden_size: int,
    moe_head_dim: int,
    intermediate_size: int,
    num_modality: int,
    routed_rows: int | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    def _pop(rel: str) -> torch.Tensor:
        key = f"{prefix}.{rel}"
        if key not in raw:
            raise KeyError(f"missing raw MoE tensor {key}")
        return raw.pop(key)

    w13 = _pop("moe_mlp.experts.w13_weight")
    w2 = _pop("moe_mlp.experts.w2")
    shared1 = _pop("shared_expert_fc1.weight")
    shared2 = _pop("shared_expert_fc2.weight")
    mod1 = _pop("modality_specific_shared_expert_fc1.weight")
    mod2 = _pop("modality_specific_shared_expert_fc2.weight")

    for name, tensor in (
        ("w13", w13),
        ("w2", w2),
        ("shared1", shared1),
        ("shared2", shared2),
        ("mod1", mod1),
        ("mod2", mod2),
    ):
        if tensor.dtype != torch.bfloat16:
            raise ValueError(f"raw MoE tensor {name} must be torch.bfloat16, got {tensor.dtype}")

    rows = routed_rows if routed_rows is not None else int(w13.shape[0])
    if tuple(w13.shape) != (rows, 2 * intermediate_size, moe_head_dim):
        raise ValueError(f"W_gate_up shape must be {(rows, 2 * intermediate_size, moe_head_dim)} ([rows, 2*I, D] stacked gate/up), got {tuple(w13.shape)}")
    if tuple(w2.shape) != (rows, moe_head_dim, intermediate_size):
        raise ValueError(f"W_down shape must be {(rows, moe_head_dim, intermediate_size)} ([rows, D, I]), got {tuple(w2.shape)}")
    if tuple(shared1.shape) != (2 * intermediate_size, hidden_size):
        raise ValueError(f"shared_gate_up shape must be {(2 * intermediate_size, hidden_size)}, got {tuple(shared1.shape)}")
    if tuple(shared2.shape) != (hidden_size, intermediate_size):
        raise ValueError(f"shared_down shape must be {(hidden_size, intermediate_size)}, got {tuple(shared2.shape)}")
    if tuple(mod1.shape) != (num_modality * 2 * intermediate_size, hidden_size):
        raise ValueError(f"modality_gate_up shape must be {(num_modality * 2 * intermediate_size, hidden_size)}, got {tuple(mod1.shape)}")
    if tuple(mod2.shape) != (num_modality * hidden_size, intermediate_size):
        raise ValueError(f"modality_down shape must be {(num_modality * hidden_size, intermediate_size)}, got {tuple(mod2.shape)}")
    return w13, w2, shared1, shared2, mod1, mod2


def quantize_mindie_moe_unit(
    raw: dict[str, torch.Tensor],
    *,
    prefix: str,
    hidden_size: int,
    moe_head_dim: int,
    intermediate_size: int,
    num_modality: int,
    routed_rows: int | None = None,
) -> dict[str, torch.Tensor]:
    """Pop the raw official BF16 MoE tensors of one block from ``raw`` and return packed uint8 tensors.

    Layout contract of the raw official checkpoint:

    * ``W_gate_up [rows, 2*I, D]``: stacked ``[gate; up]`` per routed expert row;
    * ``W_down [rows, D, I]``: ``[out, in]``;
    * ``shared_gate_up_proj [2*I, hidden]``: stacked ``[gate; up]``;
    * ``modality_gate_up_proj [num_modality*2*I, hidden]``: modality-major stacked
      ``[gate; up]`` blocks in modality order (video, audio, text).
    """
    w13, w2, shared1, shared2, mod1, mod2 = _pop_and_validate_raw_moe(
        raw,
        prefix=prefix,
        hidden_size=hidden_size,
        moe_head_dim=moe_head_dim,
        intermediate_size=intermediate_size,
        num_modality=num_modality,
        routed_rows=routed_rows,
    )
    out: dict[str, torch.Tensor] = {}
    packed_prefix = f"{prefix}.mindie"

    # Routed experts: MXFP4 along the head_dim (gate/up) / intermediate (down) inner axis.
    gate = w13[:, :intermediate_size, :].contiguous()
    up = w13[:, intermediate_size:, :].contiguous()
    for name, tensor in (("w_gate", gate), ("w_up", up)):
        q, s = quantize_mxfp4_tensor(tensor)
        out[f"{packed_prefix}.{name}_weight"] = q
        out[f"{packed_prefix}.{name}_weight_scale"] = s
    q, s = quantize_mxfp4_tensor(w2.contiguous())
    out[f"{packed_prefix}.w_down_weight"] = q
    out[f"{packed_prefix}.w_down_weight_scale"] = s

    # Shared + modality experts: MXFP8 stacked [gate; up], expert 0 = shared, 1.. = modalities.
    fc1 = torch.cat([shared1.unsqueeze(0), mod1.view(num_modality, 2 * intermediate_size, hidden_size)], dim=0).contiguous()
    fc2 = torch.cat([shared2.unsqueeze(0), mod2.view(num_modality, hidden_size, intermediate_size)], dim=0).contiguous()
    q1, s1 = quantize_mxfp8_tensor(fc1)
    q2, s2 = quantize_mxfp8_tensor(fc2)
    out[f"{packed_prefix}.w_shared_fc1"] = q1
    out[f"{packed_prefix}.w_shared_fc1_scale"] = s1
    out[f"{packed_prefix}.w_shared_fc2"] = q2
    out[f"{packed_prefix}.w_shared_fc2_scale"] = s2
    return out


def quantize_mindie_w4a4_moe_unit(
    raw: dict[str, torch.Tensor],
    *,
    prefix: str,
    hidden_size: int,
    moe_head_dim: int,
    intermediate_size: int,
    num_modality: int,
    routed_rows: int | None = None,
) -> dict[str, torch.Tensor]:
    """Pop the raw official BF16 MoE tensors and return all-W4A4 (MXFP4) packed tensors.

    Every routed gate/up/down and shared/modality expert is quantized with OCP
    MXFP4 E2M1 (clip 7.25, group 32, E8M0 scales) and handed to MindIE-SD
    ``fused_mhmoe`` as ``MHMoEQuantWeight(packing="mxfp4_e2m1")`` plus
    ``SharedExpertWeights(packing="mxfp4_e2m1")``; MindIE-SD infers the shared
    packing from the packed ``w_fc1`` width (``hidden // 2``) and dispatches the
    pure W4A4 d512 kernel ``local_moe_ffn_w4a4``.  Leaf names match
    :func:`quantize_mindie_moe_unit`.  Packed shapes (two FP4 values per byte
    along the reduction axis, scales one byte per 32 unpacked elements):

    * routed gate/up ``[rows, I, D // 2]`` + scale ``[rows, I, D // 32]``;
    * routed down ``[rows, D, I // 2]`` + scale ``[rows, D, I // 32]``;
    * shared/modality fc1 ``[1+N, 2I, hidden // 2]`` + scale ``[1+N, 2I, hidden // 32]``;
    * shared/modality fc2 ``[1+N, hidden, I // 2]`` + scale ``[1+N, hidden, I // 32]``.
    """
    w13, w2, shared1, shared2, mod1, mod2 = _pop_and_validate_raw_moe(
        raw,
        prefix=prefix,
        hidden_size=hidden_size,
        moe_head_dim=moe_head_dim,
        intermediate_size=intermediate_size,
        num_modality=num_modality,
        routed_rows=routed_rows,
    )
    out: dict[str, torch.Tensor] = {}
    packed_prefix = f"{prefix}.mindie"

    # Routed experts: MXFP4 along the head_dim (gate/up) / intermediate (down) inner axis.
    gate = w13[:, :intermediate_size, :].contiguous()
    up = w13[:, intermediate_size:, :].contiguous()
    for name, tensor in (("w_gate", gate), ("w_up", up), ("w_down", w2.contiguous())):
        q, s = quantize_mxfp4_tensor(tensor)
        out[f"{packed_prefix}.{name}_weight"] = q
        out[f"{packed_prefix}.{name}_weight_scale"] = s

    # Shared + modality experts: MXFP4 stacked [gate; up], expert 0 = shared, 1.. = modalities.
    fc1 = torch.cat([shared1.unsqueeze(0), mod1.view(num_modality, 2 * intermediate_size, hidden_size)], dim=0).contiguous()
    fc2 = torch.cat([shared2.unsqueeze(0), mod2.view(num_modality, hidden_size, intermediate_size)], dim=0).contiguous()
    q1, s1 = quantize_mxfp4_tensor(fc1)
    q2, s2 = quantize_mxfp4_tensor(fc2)
    out[f"{packed_prefix}.w_shared_fc1"] = q1
    out[f"{packed_prefix}.w_shared_fc1_scale"] = s1
    out[f"{packed_prefix}.w_shared_fc2"] = q2
    out[f"{packed_prefix}.w_shared_fc2_scale"] = s2
    return out


def quantize_mindie_w8a8_moe_unit(
    raw: dict[str, torch.Tensor],
    *,
    prefix: str,
    hidden_size: int,
    moe_head_dim: int,
    intermediate_size: int,
    num_modality: int,
    routed_rows: int | None = None,
) -> dict[str, torch.Tensor]:
    """Pop the raw official BF16 MoE tensors and return all-W8A8 (MXFP8) packed tensors.

    Every routed gate/up/down and shared/modality expert is quantized with OCP
    MXFP8 E4M3FN (group 32, E8M0 scales) and handed to MindIE-SD
    ``fused_mhmoe`` as ``MHMoEQuantWeight(packing="mxfp8_e4m3fn")``; MindIE
    dispatches the ``local_moe_ffn_w8a8`` (d512) kernel.  Leaf names match
    :func:`quantize_mindie_moe_unit` so the same packed weight container is
    reused.  Shapes follow the W8A8 kernel contract (full-width K, not packed):

    * routed gate/up ``[rows, I, D]`` + scale ``[rows, I, D // 32]``;
    * routed down ``[rows, D, I]`` + scale ``[rows, D, I // 32]``;
    * shared/modality fc1 ``[1+N, 2I, hidden]`` + scale ``[1+N, 2I, hidden // 32]``;
    * shared/modality fc2 ``[1+N, hidden, I]`` + scale ``[1+N, hidden, I // 32]``.
    """
    w13, w2, shared1, shared2, mod1, mod2 = _pop_and_validate_raw_moe(
        raw,
        prefix=prefix,
        hidden_size=hidden_size,
        moe_head_dim=moe_head_dim,
        intermediate_size=intermediate_size,
        num_modality=num_modality,
        routed_rows=routed_rows,
    )
    out: dict[str, torch.Tensor] = {}
    packed_prefix = f"{prefix}.mindie"

    # Routed experts: MXFP8 along the head_dim (gate/up) / intermediate (down) inner axis.
    gate = w13[:, :intermediate_size, :].contiguous()
    up = w13[:, intermediate_size:, :].contiguous()
    for name, tensor in (("w_gate", gate), ("w_up", up), ("w_down", w2.contiguous())):
        q, s = quantize_mxfp8_tensor(tensor)
        out[f"{packed_prefix}.{name}_weight"] = q
        out[f"{packed_prefix}.{name}_weight_scale"] = s

    # Shared + modality experts: MXFP8 stacked [gate; up], expert 0 = shared, 1.. = modalities.
    fc1 = torch.cat([shared1.unsqueeze(0), mod1.view(num_modality, 2 * intermediate_size, hidden_size)], dim=0).contiguous()
    fc2 = torch.cat([shared2.unsqueeze(0), mod2.view(num_modality, hidden_size, intermediate_size)], dim=0).contiguous()
    q1, s1 = quantize_mxfp8_tensor(fc1)
    q2, s2 = quantize_mxfp8_tensor(fc2)
    out[f"{packed_prefix}.w_shared_fc1"] = q1
    out[f"{packed_prefix}.w_shared_fc1_scale"] = s1
    out[f"{packed_prefix}.w_shared_fc2"] = q2
    out[f"{packed_prefix}.w_shared_fc2_scale"] = s2
    return out


def prepare_mindie_bf16_moe_unit(
    raw: dict[str, torch.Tensor],
    *,
    prefix: str,
    hidden_size: int,
    moe_head_dim: int,
    intermediate_size: int,
    num_modality: int,
    routed_rows: int | None = None,
) -> dict[str, torch.Tensor]:
    """Pop raw MoE BF16 tensors and return them in MindIE BF16 d512 kernel layout.

    Routed gate/up are transposed from raw ``[rows, I, D]`` to the kernel's
    right-operand ``[rows, D, I]``; down from ``[rows, D, I]`` to
    ``[rows, I, D]``.  Shared/modality FC1 keeps the stacked ``[gate; up]``
    rows required by the d512 kernel and is stacked to ``N = 1 + num_modality``.
    """
    w13, w2, shared1, shared2, mod1, mod2 = _pop_and_validate_raw_moe(
        raw,
        prefix=prefix,
        hidden_size=hidden_size,
        moe_head_dim=moe_head_dim,
        intermediate_size=intermediate_size,
        num_modality=num_modality,
        routed_rows=routed_rows,
    )
    packed_prefix = f"{prefix}.mindie"
    gate = w13[:, :intermediate_size, :].transpose(1, 2).contiguous()
    up = w13[:, intermediate_size:, :].transpose(1, 2).contiguous()
    down = w2.transpose(1, 2).contiguous()
    fc1 = torch.cat([shared1.unsqueeze(0), mod1.view(num_modality, 2 * intermediate_size, hidden_size)], dim=0).contiguous()
    fc2 = torch.cat([shared2.unsqueeze(0), mod2.view(num_modality, hidden_size, intermediate_size)], dim=0).contiguous()
    return {
        f"{packed_prefix}.w_gate_weight": gate,
        f"{packed_prefix}.w_up_weight": up,
        f"{packed_prefix}.w_down_weight": down,
        f"{packed_prefix}.w_shared_fc1": fc1,
        f"{packed_prefix}.w_shared_fc2": fc2,
    }


def _validate_ep_global_alignment(*, ep_group_key: int, ep_world_size: int, ep_rank: int) -> None:
    """Validate the LightX2V EP group against ``dist``.

    MindIE-SD's two-phase interface builds the HEAD-parallel exchange groups
    from the *global* ``torch.distributed`` world/rank (no topology override),
    so the EP group must cover the whole world with matching rank ids.
    """
    if ep_world_size <= 1:
        return
    from lightx2v.models.networks.magi2.kernels import _get_process_group

    group = _get_process_group(int(ep_group_key))
    if group is None:
        raise ValueError(f"fused_mhmoe head-parallel mode requires a registered ep_group; got ep_group_key={ep_group_key}")
    import torch.distributed as dist

    if not dist.is_initialized():
        raise RuntimeError("fused_mhmoe head-parallel mode requires an initialized torch.distributed group")
    if dist.get_world_size(group) != ep_world_size or dist.get_rank(group) != ep_rank:
        raise ValueError(f"ep_group geometry mismatch: group has world_size={dist.get_world_size(group)}, rank={dist.get_rank(group)}; expected world_size={ep_world_size}, rank={ep_rank}")
    if dist.get_world_size() != ep_world_size or dist.get_rank() != ep_rank:
        raise ValueError(
            "MindIE-SD two-phase fused_mhmoe requires the EP group to cover the whole distributed world "
            f"(global world_size={dist.get_world_size()}, rank={dist.get_rank()}); "
            f"got ep_world_size={ep_world_size}, ep_rank={ep_rank}"
        )


def _check_shape(name: str, tensor: torch.Tensor, expected: tuple[int, ...]) -> None:
    if tuple(tensor.shape) != expected:
        raise ValueError(f"{name} shape must be {expected}, got {tuple(tensor.shape)}")


def _tensor_key(tensor: torch.Tensor | None) -> tuple | None:
    if tensor is None:
        return None
    return (int(tensor.data_ptr()), tuple(tensor.shape), str(tensor.dtype), str(tensor.device))


def _prepare_weights(
    *,
    mindiesd,
    split_weight: torch.Tensor,
    merge_weight: torch.Tensor,
    router_weight: torch.Tensor,
    expert_bias: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    w_gate_scale: torch.Tensor | None,
    w_up_scale: torch.Tensor | None,
    w_down_scale: torch.Tensor | None,
    w_shared_fc1: torch.Tensor,
    w_shared_fc2: torch.Tensor,
    w_shared_fc1_scale: torch.Tensor | None,
    w_shared_fc2_scale: torch.Tensor | None,
    num_experts: int,
    top_k: int,
    route_scale: float,
    route_norm: bool,
    score_func: str,
    ep_world_size: int,
    ep_rank: int,
    moe_precision: str,
    layer_idx: int,
):
    """Build the per-layer ``MHMoEWeights`` bundle with ``prepare_mhmoe_weights`` once.

    The packed shared/modality stack ``[1 + num_modality, ...]`` is split into
    ``shared_expert`` (slot 0) and ``modality_expert`` (slots 1..3).  Both are
    adjacent slices of the same storage, so MindIE-SD's merge is zero-copy.
    """
    quantized = moe_precision in (QUANT_PRECISION_MIXED, QUANT_PRECISION_W8A8, QUANT_PRECISION_W4A4)
    shared_count = int(w_shared_fc1.shape[0])
    expected_shared_count = 1 + 3
    if shared_count != expected_shared_count:
        raise ValueError(f"w_shared_fc1 must stack 1 shared + 3 modality experts [{expected_shared_count}, 2*I, hidden], got shape {tuple(w_shared_fc1.shape)}")
    if int(w_shared_fc2.shape[0]) != shared_count:
        raise ValueError(f"w_shared_fc2 must stack {shared_count} experts, got shape {tuple(w_shared_fc2.shape)}")
    if quantized:
        for name, tensor in (
            ("w_gate_scale", w_gate_scale),
            ("w_up_scale", w_up_scale),
            ("w_down_scale", w_down_scale),
            ("w_shared_fc1_scale", w_shared_fc1_scale),
            ("w_shared_fc2_scale", w_shared_fc2_scale),
        ):
            if tensor is None:
                raise ValueError(f"{name} is required for moe_precision={moe_precision!r}")
        gate_arg = (w_gate, w_gate_scale)
        up_arg = (w_up, w_up_scale)
        down_arg = (w_down, w_down_scale)
        shared_expert = (
            w_shared_fc1[0:1],
            w_shared_fc2[0:1],
            w_shared_fc1_scale[0:1],
            w_shared_fc2_scale[0:1],
        )
        modality_expert = (
            w_shared_fc1[1:expected_shared_count],
            w_shared_fc2[1:expected_shared_count],
            w_shared_fc1_scale[1:expected_shared_count],
            w_shared_fc2_scale[1:expected_shared_count],
        )
    else:
        gate_arg = w_gate
        up_arg = w_up
        down_arg = w_down
        shared_expert = (w_shared_fc1[0:1], w_shared_fc2[0:1])
        modality_expert = (w_shared_fc1[1:expected_shared_count], w_shared_fc2[1:expected_shared_count])
    prepare_kwargs = dict(
        split_weight=split_weight,
        merge_weight=merge_weight,
        router_weight=router_weight,
        expert_bias=expert_bias,
        gate_weight=gate_arg,
        up_weight=up_arg,
        down_weight=down_arg,
        top_k=int(top_k),
        shared_expert=shared_expert,
        modality_expert=modality_expert,
        head_parallel_size=int(ep_world_size),
        num_experts=int(num_experts),
        score_func=str(score_func),
        route_norm=bool(route_norm),
        route_scale=float(route_scale),
    )
    weights = mindiesd.prepare_mhmoe_weights(**prepare_kwargs)
    if ep_rank == 0 and not _PARAMS_LOG_STATE["prepare"]:
        _PARAMS_LOG_STATE["prepare"] = True
        lines = [
            "[magi2][fused_mhmoe.params] ==== MindIE-SD fused_mhmoe interface parameters ====",
            f"[magi2][fused_mhmoe.params] mindiesd file={getattr(mindiesd, '__file__', None)} version={getattr(mindiesd, '__version__', None)}",
            f"[magi2][fused_mhmoe.params] prepare_mhmoe_weights signature: {inspect.signature(mindiesd.prepare_mhmoe_weights)}",
            f"[magi2][fused_mhmoe.params] fused_mhmoe signature: {inspect.signature(mindiesd.fused_mhmoe)}",
            (
                f"[magi2][fused_mhmoe.params] prepare_mhmoe_weights kwargs "
                f"(layer_idx={layer_idx}, ep_rank={ep_rank}/{ep_world_size}, moe_precision={moe_precision!r}, "
                f"quantized={quantized}, rank_global={torch.distributed.get_rank() if torch.distributed.is_initialized() else 0}):"
            ),
        ]
        for name, value in prepare_kwargs.items():
            if isinstance(value, (torch.Tensor, tuple)) or value is None:
                lines.append(_tensor_desc(name, value))
            else:
                lines.append(f"  {name}: {type(value).__name__}={value!r}")
        lines.append(
            f"[magi2][fused_mhmoe.params] returned MHMoEWeights: class={type(weights).__name__} "
            f"quantized={weights.quantized} routed_packing={getattr(weights, 'routed_packing', None)} id={id(weights)}"
        )
        lines.append(f"  weights.config: {weights.config}")
        lines.append(f"  weights.parallel_config: {weights.parallel_config}")
        for ref_name in ("gate_weight", "up_weight", "down_weight"):
            ref = getattr(weights, ref_name)
            if hasattr(ref, "weight"):
                lines.append(_tensor_desc(f"weights.{ref_name}.weight", ref.weight))
                lines.append(_tensor_desc(f"weights.{ref_name}.scale", ref.scale))
                lines.append(
                    f"  weights.{ref_name}: packing={getattr(ref, 'packing', None)} layout={getattr(ref, 'layout', None)} "
                    f"expert_range={getattr(ref, 'expert_range', None)} head_range={getattr(ref, 'head_range', None)}"
                )
            else:
                lines.append(_tensor_desc(f"weights.{ref_name}.tensor", ref.tensor))
        for stack_name in ("shared_expert", "modality_expert", "stacked_experts"):
            stack = getattr(weights, stack_name)
            if stack is None:
                lines.append(f"  weights.{stack_name}: None")
                continue
            lines.append(_tensor_desc(f"weights.{stack_name}.w_fc1", stack.w_fc1))
            lines.append(_tensor_desc(f"weights.{stack_name}.w_fc2", stack.w_fc2))
            lines.append(_tensor_desc(f"weights.{stack_name}.w_fc1_scale", stack.w_fc1_scale))
            lines.append(_tensor_desc(f"weights.{stack_name}.w_fc2_scale", stack.w_fc2_scale))
        _emit_params_block(lines)
    return weights


def fused_mhmoe_forward(
    hidden_states: torch.Tensor,
    *,
    split_weight: torch.Tensor,
    merge_weight: torch.Tensor,
    router_weight: torch.Tensor,
    expert_bias: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    w_gate_scale: torch.Tensor | None = None,
    w_up_scale: torch.Tensor | None = None,
    w_down_scale: torch.Tensor | None = None,
    w_shared_fc1: torch.Tensor,
    w_shared_fc2: torch.Tensor,
    w_shared_fc1_scale: torch.Tensor | None = None,
    w_shared_fc2_scale: torch.Tensor | None = None,
    num_heads: int,
    head_dim: int,
    num_experts: int,
    top_k: int,
    intermediate_size: int,
    hidden_size: int,
    route_scale: float,
    route_norm: bool,
    score_func: str,
    modality_group_sizes: tuple[int, int, int],
    ep_group_key: int,
    ep_world_size: int,
    ep_rank: int,
    layer_idx: int = -1,
    moe_precision: str = QUANT_PRECISION_MIXED,
) -> torch.Tensor:
    """Run one MoE block through MindIE-SD's two-phase ``fused_mhmoe`` API.

    The per-layer ``MHMoEWeights`` bundle is built once by
    ``prepare_mhmoe_weights`` and cached in :data:`_WEIGHTS_CACHE`; every
    forward then only calls ``fused_mhmoe(hidden_states, weights,
    modality_group_sizes=...)``.
    """
    if moe_precision not in VALID_MOE_PRECISIONS:
        raise ValueError(f"moe_precision must be one of {VALID_MOE_PRECISIONS}, got {moe_precision!r}")
    mindiesd = _load_mindiesd()
    if not isinstance(hidden_states, torch.Tensor) or hidden_states.ndim != 2:
        raise ValueError("fused_mhmoe hidden_states must be a 2-D [T, hidden] tensor")
    if hidden_states.dtype != torch.bfloat16:
        raise ValueError(f"fused_mhmoe hidden_states must be torch.bfloat16, got {hidden_states.dtype}")
    device = hidden_states.device
    tokens = int(hidden_states.shape[0])
    _check_shape("hidden_states", hidden_states, (tokens, int(hidden_size)))
    hidden_states = hidden_states.contiguous()

    if len(modality_group_sizes) != 3:
        raise ValueError(f"modality_group_sizes must have 3 entries (video, audio, text), got {modality_group_sizes!r}")
    groups = tuple(int(modality_group_sizes[i]) for i in range(3))
    if min(groups) < 0 or sum(groups) != tokens:
        raise ValueError(f"modality_group_sizes={groups} must be non-negative and sum to token count {tokens}")

    ep_world_size = int(ep_world_size)
    if ep_world_size < 1:
        raise ValueError(f"ep_world_size must be >= 1, got {ep_world_size}")
    if int(num_heads) % ep_world_size:
        raise ValueError(f"num_heads ({num_heads}) must be divisible by ep_size ({ep_world_size})")
    if int(head_dim) % MX_GROUP_SIZE or int(intermediate_size) % MX_GROUP_SIZE:
        raise ValueError(f"MX group-32 dimensions required, got head_dim={head_dim}, intermediate_size={intermediate_size}")
    if int(hidden_size) % MX_GROUP_SIZE:
        raise ValueError(f"hidden_size must be a multiple of {MX_GROUP_SIZE}, got {hidden_size}")
    _validate_ep_global_alignment(ep_group_key=int(ep_group_key), ep_world_size=ep_world_size, ep_rank=int(ep_rank))

    cache_key = (
        int(layer_idx),
        moe_precision,
        ep_world_size,
        int(ep_rank),
        str(device),
        _tensor_key(split_weight),
        _tensor_key(merge_weight),
        _tensor_key(router_weight),
        _tensor_key(expert_bias),
        _tensor_key(w_gate),
        _tensor_key(w_up),
        _tensor_key(w_down),
        _tensor_key(w_gate_scale),
        _tensor_key(w_up_scale),
        _tensor_key(w_down_scale),
        _tensor_key(w_shared_fc1),
        _tensor_key(w_shared_fc2),
        _tensor_key(w_shared_fc1_scale),
        _tensor_key(w_shared_fc2_scale),
    )
    weights = _WEIGHTS_CACHE.get(cache_key)
    if weights is None:
        weights = _prepare_weights(
            mindiesd=mindiesd,
            split_weight=split_weight,
            merge_weight=merge_weight,
            router_weight=router_weight,
            expert_bias=expert_bias,
            w_gate=w_gate,
            w_up=w_up,
            w_down=w_down,
            w_gate_scale=w_gate_scale,
            w_up_scale=w_up_scale,
            w_down_scale=w_down_scale,
            w_shared_fc1=w_shared_fc1,
            w_shared_fc2=w_shared_fc2,
            w_shared_fc1_scale=w_shared_fc1_scale,
            w_shared_fc2_scale=w_shared_fc2_scale,
            num_experts=num_experts,
            top_k=top_k,
            route_scale=route_scale,
            route_norm=route_norm,
            score_func=score_func,
            ep_world_size=ep_world_size,
            ep_rank=int(ep_rank),
            moe_precision=moe_precision,
            layer_idx=layer_idx,
        )
        if len(_WEIGHTS_CACHE) >= _MAX_WEIGHTS_CACHE_ENTRIES:
            _WEIGHTS_CACHE.clear()
        _WEIGHTS_CACHE[cache_key] = weights

    if tokens <= 0:
        return torch.zeros((tokens, int(hidden_size)), dtype=hidden_states.dtype, device=device)

    global _FUSED_MHMoe_TOKEN_STATE_PARAM
    if _FUSED_MHMoe_TOKEN_STATE_PARAM is None:
        try:
            _FUSED_MHMoe_TOKEN_STATE_PARAM = "token_state" in inspect.signature(mindiesd.fused_mhmoe).parameters
        except (TypeError, ValueError):
            _FUSED_MHMoe_TOKEN_STATE_PARAM = False
    token_state = _resolve_token_state(hidden_states, weights, tokens, mindiesd) if _FUSED_MHMoe_TOKEN_STATE_PARAM else None

    if ep_rank == 0:
        if not _PARAMS_LOG_STATE["forward"]:
            _PARAMS_LOG_STATE["forward"] = True
            _emit_params_block(
                [
                    "[magi2][fused_mhmoe.params] ==== MindIE-SD fused_mhmoe forward call ====",
                    (
                        f"[magi2][fused_mhmoe.params] call: mindiesd.fused_mhmoe(hidden_states, weights, "
                        f"modality_group_sizes={groups!r}, token_state={token_state!r}) layer_idx={layer_idx} "
                        f"moe_precision={moe_precision!r} ep_rank={ep_rank}/{ep_world_size}"
                    ),
                    _tensor_desc("hidden_states", hidden_states),
                    (f"  weights: {type(weights).__name__} id={id(weights)} quantized={weights.quantized} routed_packing={getattr(weights, 'routed_packing', None)}"),
                    f"  modality_group_sizes={groups!r} token_state={token_state!r}",
                ]
            )
        if int(layer_idx) not in _PARAMS_LOG_STATE["layers"]:
            _PARAMS_LOG_STATE["layers"].add(int(layer_idx))
            _emit_params_block(
                [
                    (
                        f"[magi2][fused_mhmoe.params] layer={layer_idx} precision={moe_precision} tokens={tokens} "
                        f"modality_group_sizes={groups} hidden={tuple(hidden_states.shape)}/{hidden_states.dtype} "
                        f"routed_packing={getattr(weights, 'routed_packing', None)} weights_id={id(weights)}"
                    )
                ]
            )

    if token_state is not None:
        out = mindiesd.fused_mhmoe(hidden_states, weights, modality_group_sizes=groups, token_state=token_state)
    else:
        out = mindiesd.fused_mhmoe(hidden_states, weights, modality_group_sizes=groups)

    global _ACTIVE_LOGGED
    if not _ACTIVE_LOGGED:
        import logging

        local_heads = int(num_heads) // ep_world_size if ep_world_size > 1 else int(num_heads)
        logging.getLogger(__name__).info(
            "[magi2] mindie fused_mhmoe active (two-phase, prepare cached): precision=%s layer=%s tokens=%d local_heads=%d experts=%d top_k=%d head_parallel=%s modality_groups=%s",
            moe_precision,
            layer_idx,
            tokens,
            local_heads,
            num_experts,
            top_k,
            ep_world_size > 1,
            groups,
        )
        _ACTIVE_LOGGED = True
    if not isinstance(out, torch.Tensor):
        raise RuntimeError(f"fused_mhmoe returned {type(out).__name__}, expected torch.Tensor")
    return out.contiguous()


def clear_mindie_caches() -> None:
    """Drop cached per-layer weight bundles (used by tests / after weight reloads)."""
    _WEIGHTS_CACHE.clear()


__all__ = [
    "NATIVE_MOE_BACKEND",
    "MINDIE_FUSED_MOE_BACKEND",
    "MINDIE_FUSED_BF16_MOE_BACKEND",
    "MINDIE_FUSED_W8A8_MOE_BACKEND",
    "MINDIE_FUSED_W4A4_MOE_BACKEND",
    "MINDIE_MOE_BACKENDS",
    "VALID_MOE_BACKENDS",
    "MINDIE_RAW_MOE_KEYS",
    "MINDIE_PACKED_LEAF_NAMES",
    "MINDIE_BF16_LEAF_NAMES",
    "MX_GROUP_SIZE",
    "validate_mindie_official_arch",
    "quantize_mxfp4_tensor",
    "quantize_mxfp8_tensor",
    "quantize_mindie_moe_unit",
    "quantize_mindie_w8a8_moe_unit",
    "quantize_mindie_w4a4_moe_unit",
    "prepare_mindie_bf16_moe_unit",
    "fused_mhmoe_forward",
    "clear_mindie_caches",
]
