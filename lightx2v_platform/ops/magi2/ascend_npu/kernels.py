# SPDX-License-Identifier: Apache-2.0
"""Ascend MAGI-2 attention and kernel capabilities."""

from __future__ import annotations

import os

import torch

from ._stage_timer import stage_timer

mhc_triton_device = "npu" if os.environ.get("MAGI2_MHC_TRITON", "1") != "0" else None
clone_mhc_views = True

_MINDIE_OPS_LOADED = False


def _ensure_mindie_ops_loaded():
    """Load MindIE-SD's libPTAExtensionOPS.so before calling ``torch.ops.mindiesd``.

    The plugin is loaded at ``mindiesd.layers.register_ops`` import time, but that
    module is not always imported before the EQBSA kernels run (importing a
    MindIE-SD layer module alone does not pull it in).  Without the library the
    namespace exists only partially and ``eagle_quant_block_sparse_attention``
    fails tiling with "The inferShape function does not exist".
    """
    global _MINDIE_OPS_LOADED
    if _MINDIE_OPS_LOADED:
        return
    try:
        from mindiesd.layers.register_ops import _load_mindie_ops_library
    except Exception:  # pragma: no cover - older MindIE-SD layouts
        _MINDIE_OPS_LOADED = True
        return
    _load_mindie_ops_library()
    _MINDIE_OPS_LOADED = True


def is_current_stream_capturing():
    return False


def _attn_with_sinks_torch_chunked(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sink_logit: torch.Tensor | None,
    softmax_scale: float,
    *,
    chunk: int = 512,
) -> torch.Tensor:
    """Memory-bounded attention with optional per-head sink logit (NPU/CPU fallback)."""
    total, num_heads, head_dim = q.shape
    num_kv = k.shape[1]
    repeat = num_heads // num_kv
    kf = k.float().transpose(0, 1)
    vf = v.float().transpose(0, 1)
    if repeat > 1:
        kf = kf.repeat_interleave(repeat, dim=0)
        vf = vf.repeat_interleave(repeat, dim=0)
    kt = kf.transpose(1, 2)
    out = torch.empty((total, num_heads, head_dim), dtype=torch.float32, device=q.device)
    for start in range(0, total, chunk):
        end = min(start + chunk, total)
        qh = q[start:end].float().transpose(0, 1)
        logits = torch.bmm(qh, kt) * softmax_scale
        if sink_logit is not None:
            sink_col = sink_logit.float().view(num_heads, 1, 1).expand(num_heads, qh.shape[1], 1)
            probs = torch.softmax(torch.cat([logits, sink_col], dim=-1), dim=-1)[..., :-1]
        else:
            probs = torch.softmax(logits, dim=-1)
        out[start:end] = torch.bmm(probs, vf).transpose(0, 1)
    return out.to(q.dtype)


@stage_timer("attn_kernel")
def flash_with_sinks(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks_local: torch.Tensor | None,
    used_tokens: int,
    softmax_scale: float,
) -> torch.Tensor:
    """Ascend NPU attention with per-head sinks via ``npu_fused_infer_attention_score_v2``."""
    total_tokens, num_heads, head_dim = q.shape
    used = used_tokens if 0 < used_tokens <= total_tokens else total_tokens
    out = q.new_zeros(total_tokens, num_heads, head_dim)
    if used <= 0:
        return out
    sink_logit = None
    if sinks_local is not None and sinks_local.numel() > 0:
        sinks_f = sinks_local.float()
        if sinks_f.ndim > 1:
            sinks_f = torch.logsumexp(sinks_f, dim=0)
        sink_logit = sinks_f.reshape(-1)
        if sink_logit.numel() != num_heads:
            raise ValueError(f"attention sinks must provide one logit per query head ({num_heads}), got shape {tuple(sinks_local.shape)}")
        sink_logit = sink_logit.to(device=q.device, dtype=q.dtype).contiguous()
    try:
        import torch_npu

        q_seg = q[:used].contiguous()
        k_seg = k[:used].contiguous()
        v_seg = v[:used].contiguous()
        result = torch_npu.npu_fused_infer_attention_score_v2(
            q_seg,
            k_seg,
            v_seg,
            actual_seq_qlen=[used],
            actual_seq_kvlen=[used],
            learnable_sink=sink_logit,
            num_query_heads=num_heads,
            num_key_value_heads=k.shape[1],
            softmax_scale=softmax_scale,
            input_layout="TND",
            sparse_mode=0,
            return_softmax_lse=False,
        )
        out_seg = result[0] if isinstance(result, tuple) else result
        out[:used] = out_seg.to(out.dtype)
        return out
    except Exception as exc:  # pragma: no cover - runtime guard
        import warnings

        warnings.warn(
            f"npu_fused_infer_attention_score_v2 unavailable ({type(exc).__name__}: {exc}); falling back to chunked torch attention",
            RuntimeWarning,
        )
    out[:used] = _attn_with_sinks_torch_chunked(q[:used], k[:used], v[:used], sink_logit, softmax_scale)
    return out


_RAINFUSION_FALLBACK_WARNED = False


def _warn_rainfusion_fallback(message: str) -> None:
    global _RAINFUSION_FALLBACK_WARNED
    if not _RAINFUSION_FALLBACK_WARNED:
        _RAINFUSION_FALLBACK_WARNED = True
        import warnings

        warnings.warn(f"MAGI-2 RainFusion disabled: {message}; falling back to dense attention", RuntimeWarning)


def _rainfusion_video_block_mask(
    q_rf: torch.Tensor,
    k_rf: torch.Tensor,
    v_rf: torch.Tensor,
    *,
    sparsity: float,
    scale: float,
    block_size: int,
    dense_blocks,
    first_frame_blocks,
    num_heads: int,
    num_kv: int,
) -> torch.Tensor:
    """Build MindIE-SD rf_v3 multi-span block mask; pool GQA K/V separately before ranking."""
    from mindiesd.layers.flash_attn.sparse_flash_attn_rf_v2 import avgpool, get_multi_span_blockwise_mask

    q_pool = avgpool(q_rf, block_size, "BSND")
    k_pool = avgpool(k_rf, block_size, "BSND")
    v_pool = avgpool(v_rf, block_size, "BSND")
    if num_kv != num_heads:
        repeat = num_heads // num_kv
        k_pool = k_pool.repeat_interleave(repeat, dim=2)
        v_pool = v_pool.repeat_interleave(repeat, dim=2)
    pool = torch.cat((q_pool, k_pool, v_pool), dim=0)
    return get_multi_span_blockwise_mask(
        pool,
        sparsity,
        scale,
        dense_blocks,
        first_frame_blocks,
        "BSND",
        return_binary=True,
        reference_plan=((), ()),
        pool_parts=3,
    )


@stage_timer("rainfusion")
def _run_rainfusion_with_sinks(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks_local: torch.Tensor | None,
    used_tokens: int,
    softmax_scale: float,
    *,
    sparsity: float = 0.8,
    precision: str = "bf16",
    inner_precise: int = 4,
    block_size: int = 128,
    video_grid: tuple[int, int, int] | None = None,
    protect_first_frame: bool = True,
    drop_sink: bool = False,
) -> torch.Tensor:
    """Ascend NPU MindIE-SD RainFusion (rf_v3 block-sparse) attention with per-head sinks.

    The packed MAGI-2 sequence is ``[video][audio][text][refs][pad]``.  Valid rows
    ``[:used]`` are rearranged into rf_v3 multi-span order (single video span of
    ``latent_shape=[T, H, W]`` followed by dense audio/text/ref rows), the block
    mask keeps ``1 - sparsity`` of KV blocks (dense + protected first-frame blocks
    are always retained), and ``torch.ops.mindiesd.block_sparse_attention`` runs
    with ``softmax_lse_flag=1`` so the per-head learnable sink is applied as
    ``out * sigmoid(lse - sink_logit)``.  ``precision`` selects BF16/FP16 BSA,
    the FP8 path (Hadamard-rotated Q/K + block-quantized E4M3 Q/K/V with FP32
    dequant scales), ``"mix"`` for EQBSA QMode1 (per-block INT8 Q/K +
    per-channel FP8 E4M3 V) with the per-head sink fused inside the kernel
    (``learnable_sink``, ``softmax_lse_flag=0``, no LSE writeback or external
    sigmoid rescale), or ``"mxfp4"`` for EQBSA QMode2 (FP4 E2M1 Q/K/V with
    E8M0 group-32 scales and the per-channel V level-0 scale).  QMode2 keeps
    the 80% block sparsity but CANNOT keep the sink (no ``learnableSink``
    input, no LSE writeback), so it is rejected when the checkpoint provides
    attention sinks.  Runtime/layout failures fall back to dense attention
    with the same sinks.
    """
    total_tokens, num_heads, head_dim = q.shape
    num_kv = k.shape[1]
    used = used_tokens if 0 < used_tokens <= total_tokens else total_tokens
    out = q.new_zeros(total_tokens, num_heads, head_dim)
    if used <= 0:
        return out

    precision = str(precision).lower()
    if precision not in ("bf16", "fp16", "fp8", "mix", "mxfp4"):
        raise ValueError(f"Unsupported MAGI-2 RainFusion precision: {precision!r}")
    if q.device.type != "npu" or head_dim != 128 or block_size != 128:
        _warn_rainfusion_fallback(f"requires NPU with head_dim=128 and pool_size=128 (got device={q.device.type}, head_dim={head_dim}, pool_size={block_size})")
        return flash_with_sinks(q, k, v, sinks_local, used_tokens, softmax_scale)
    if video_grid is None or len(video_grid) != 3:
        _warn_rainfusion_fallback(f"missing MAGI-2 video grid ({video_grid!r})")
        return flash_with_sinks(q, k, v, sinks_local, used_tokens, softmax_scale)
    grid_t, grid_h, grid_w = (int(dim) for dim in video_grid)
    video_tokens = grid_t * grid_h * grid_w
    if grid_t <= 0 or grid_h <= 0 or grid_w <= 0 or video_tokens > used:
        _warn_rainfusion_fallback(f"video grid {(grid_t, grid_h, grid_w)} inconsistent with used_tokens={used}")
        return flash_with_sinks(q, k, v, sinks_local, used_tokens, softmax_scale)
    if num_kv <= 0 or num_heads % num_kv != 0:
        _warn_rainfusion_fallback(f"invalid GQA head counts (num_heads={num_heads}, num_kv={num_kv})")
        return flash_with_sinks(q, k, v, sinks_local, used_tokens, softmax_scale)

    sink_logit = None
    if sinks_local is not None and sinks_local.numel() > 0:
        sinks_f = sinks_local.float()
        if sinks_f.ndim > 1:
            sinks_f = torch.logsumexp(sinks_f, dim=0)
        sink_logit = sinks_f.reshape(-1)
        if sink_logit.numel() != num_heads:
            raise ValueError(f"attention sinks must provide one logit per query head ({num_heads}), got shape {tuple(sinks_local.shape)}")

    if drop_sink:
        # Explicit opt-in (``rainfusion_attn_setting.drop_sink=true``): trade the
        # per-head attention sink for MXFP4 attention.  The sink is dropped for
        # every precision path (fallbacks included) so the run stays consistent.
        sink_logit = None
        sinks_local = None

    if precision == "mxfp4" and sink_logit is not None:
        # EagleQBSA qmode2 (MXFP4) exposes no ``learnableSink`` input and writes
        # no softmax LSE, so the per-head attention sink can neither be fused
        # into the kernel nor applied outside it.  Refuse loudly instead of
        # silently dropping a core MAGI-2 structure.
        raise ValueError(
            "precision='mxfp4' (EagleQBSA qmode2) cannot preserve the per-head attention sink: "
            "the kernel has no learnableSink input and writes no softmax LSE. "
            "Use precision='mix' (EQBSA QMode1, sink fused into the kernel) to keep the sink, "
            "or set rainfusion_attn_setting.drop_sink=true to drop the sink explicitly "
            "and trade it for MXFP4 attention."
        )

    try:
        import torch_npu  # noqa: F401  # Registers Ascend NPU custom ops.
        _ensure_mindie_ops_loaded()
        from mindiesd.layers.flash_attn.sparse_flash_attn_rf_v2 import (
            _multi_span_permutation,
            _normalize_video_spans,
        )

        spans = _normalize_video_spans([{"start": 0, "latent_shape": [grid_t, grid_h, grid_w]}], used)
        permutation, inverse, dense_blocks, first_frame_blocks = _multi_span_permutation(
            spans,
            used,
            block_size,
            "BSND",
            q.device,
        )
        protected_first_frame = first_frame_blocks if protect_first_frame else set()
        q_rf = q[:used].unsqueeze(0)[:, permutation].contiguous()
        k_rf = k[:used].unsqueeze(0)[:, permutation].contiguous()
        v_rf = v[:used].unsqueeze(0)[:, permutation].contiguous()
        mask = _rainfusion_video_block_mask(
            q_rf,
            k_rf,
            v_rf,
            sparsity=float(sparsity),
            scale=softmax_scale,
            block_size=block_size,
            dense_blocks=dense_blocks,
            first_frame_blocks=protected_first_frame,
            num_heads=num_heads,
            num_kv=num_kv,
        )
        bsa_kwargs = dict(
            block_sparse_mask=mask,
            block_shape=[block_size, block_size],
            q_input_layout="BNSD",
            kv_input_layout="BNSD",
            num_key_value_heads=num_kv,
            scale_value=softmax_scale,
            inner_precise=inner_precise,
            actual_seq_lengths=[used],
            actual_seq_lengths_kv=[used],
            softmax_lse_flag=1,
        )
        if precision == "mix":
            # EQBSA QMode1: per-block INT8 Q/K (block 64) + per-channel FP8 E4M3 V.
            # With learnable_sink the kernel folds exp(sink - max) into the softmax
            # denominator on the final KV tile (softmax_lse_flag=0), so there is no
            # LSE writeback and no separate sigmoid rescale.
            from mindiesd.layers.flash_attn.sparse_flash_attn_rf_v3 import eagle_qbsa_quant_qkv

            q_q, k_q, v_q, q_scales, k_scales, v_scales = eagle_qbsa_quant_qkv(
                q_rf,
                k_rf,
                v_rf,
                block_size_q=64,
                layout="BSND",
            )
            del q_rf, k_rf, v_rf
            eqbsa_kwargs = dict(
                query=q_q,
                key=k_q,
                value=v_q.view(torch.int8),
                block_sparse_mask=mask.view(torch.int8),
                block_shape=[block_size, block_size],
                q_input_layout="BNSD",
                kv_input_layout="BNSD",
                num_key_value_heads=num_kv,
                scale_value=softmax_scale,
                inner_precise=inner_precise,
                softmax_lse_flag=0,
                actual_seq_lengths=[used],
                actual_seq_lengths_kv=[used],
                query_scale=q_scales,
                key_scale=k_scales,
                value_scale=v_scales,
                query_dtype=torch.int8,
                key_dtype=torch.int8,
                value_dtype=torch_npu.float8_e4m3fn,
                output_dtype=torch.bfloat16,
            )
            if sink_logit is not None:
                eqbsa_kwargs["learnable_sink"] = sink_logit.contiguous()
            out_bn, _ = torch.ops.mindiesd.eagle_quant_block_sparse_attention(**eqbsa_kwargs)
            out[:used] = out_bn.transpose(1, 2)[0].index_select(0, inverse).to(q.dtype)
            return out
        if precision == "mxfp4":
            # EagleQBSA QMode2: FP4 E2M1 Q/K (along the head dim) and FP4 E2M1
            # V (along the sequence dim) with E8M0 group-32 scales, plus the
            # per-channel V level-0 scale.  The 80% block sparsity is kept, but
            # the per-head sink is NOT (qmode2 has no learnableSink input and
            # writes no LSE) -- callers are rejected earlier when a sink exists.
            from mindiesd.layers.flash_attn.sparse_flash_attn_rf_v3 import (
                _eagle_qbsa_mxfp4_quant_qkv,
                _get_rot_matrices,
            )

            q_rot, k_rot = _get_rot_matrices(q.device, q.dtype, head_dim)
            q_q, k_q, v_q, q_scales, k_scales, v_scales, v_level0 = _eagle_qbsa_mxfp4_quant_qkv(
                q_rf,
                k_rf,
                v_rf,
                q_rot,
                k_rot,
                layout="BSND",
            )
            del q_rf, k_rf, v_rf
            out_bn, _ = torch.ops.mindiesd.eagle_quant_block_sparse_attention(
                query=q_q,
                key=k_q,
                value=v_q,
                block_sparse_mask=mask.view(torch.int8),
                block_shape=[block_size, block_size],
                q_input_layout="BNSD",
                kv_input_layout="BNSD",
                num_key_value_heads=num_kv,
                scale_value=softmax_scale,
                inner_precise=inner_precise,
                softmax_lse_flag=0,
                actual_seq_lengths=[used],
                actual_seq_lengths_kv=[used],
                query_dtype_scale=q_scales,
                key_dtype_scale=k_scales,
                value_dtype_scale=v_scales,
                value_scale=v_level0,
                query_dtype=torch_npu.float4_e2m1fn_x2,
                key_dtype=torch_npu.float4_e2m1fn_x2,
                value_dtype=torch_npu.float4_e2m1fn_x2,
                output_dtype=torch.bfloat16,
            )
            out[:used] = out_bn.transpose(1, 2)[0].index_select(0, inverse).to(q.dtype)
            return out
        if precision == "fp8":
            from mindiesd.layers.flash_attn.sparse_flash_attn_rf_v3 import _fp8_quant_qkv, _get_rot_matrices

            q_rot, k_rot = _get_rot_matrices(q.device, q.dtype, head_dim)
            q8, k8, v8, q_scale, k_scale, v_scale = _fp8_quant_qkv(
                q_rf,
                k_rf,
                v_rf,
                q_rot,
                k_rot,
                block_size_q=block_size,
                block_size_kv=block_size,
                layout="BSND",
            )
            del q_rf, k_rf, v_rf
            out_bn, lse = torch.ops.mindiesd.block_sparse_attention(
                query=q8,
                key=k8,
                value=v8,
                q_dequant_scale=q_scale,
                k_dequant_scale=k_scale,
                v_dequant_scale=v_scale,
                **bsa_kwargs,
            )
        else:
            out_bn, lse = torch.ops.mindiesd.block_sparse_attention(
                query=q_rf.transpose(1, 2).contiguous(),
                key=k_rf.transpose(1, 2).contiguous(),
                value=v_rf.transpose(1, 2).contiguous(),
                **bsa_kwargs,
            )
            del q_rf, k_rf, v_rf
        attn = out_bn.float()
        if sink_logit is not None:
            attn = attn * torch.sigmoid(lse.float() - sink_logit.view(1, -1, 1, 1))
        out[:used] = attn.transpose(1, 2)[0].index_select(0, inverse).to(q.dtype)
        return out
    except Exception as exc:  # pragma: no cover - runtime guard for missing ops/layouts
        _warn_rainfusion_fallback(f"{type(exc).__name__}: {exc}")
        return flash_with_sinks(q, k, v, sinks_local, used_tokens, softmax_scale)


def rainfusion_attention(
    qkv, gate, q_norm_w, k_norm_w, rope, modality_ids, sinks_local, used_tokens, num_modality, num_q, num_kv, head_dim, eps, softmax_scale, sp_group_key, seq_p_quant_scheme, video_grid, setting
):
    from lightx2v.models.networks.magi2.kernels import _fused_qknorm_rope_sp_prep, _fused_sp_out_gate, _get_process_group

    sp_group = _get_process_group(sp_group_key)
    q, k, v = _fused_qknorm_rope_sp_prep(qkv, q_norm_w, k_norm_w, rope, modality_ids, num_modality, num_q, num_kv, head_dim, eps, sp_group, seq_p_quant_scheme)
    out = _run_rainfusion_with_sinks(
        q,
        k,
        v,
        sinks_local,
        used_tokens,
        softmax_scale,
        sparsity=setting["sparsity"],
        precision=setting["precision"],
        inner_precise=setting["inner_precise"],
        block_size=setting["pool_size"],
        video_grid=video_grid,
        protect_first_frame=setting["protect_first_frame"],
        drop_sink=bool(setting.get("drop_sink", False)),
    )
    del q, k, v
    return _fused_sp_out_gate(out, gate, sp_group, seq_p_quant_scheme)
