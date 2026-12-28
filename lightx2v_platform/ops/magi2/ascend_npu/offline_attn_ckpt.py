# SPDX-License-Identifier: Apache-2.0
"""Offline (msModelSlim) quantized MAGI-2 attention projection loader (MXFP8 QKV/O).

msModelSlim checkpoints (``quant_model_description.json`` +
``quant_model_weights-XXXXX-of-YYYYY.safetensors``) store the attention projections as
separate ``float8_e4m3fn`` tensors with group-32 E8M0 ``weight_scale`` (uint8, shape
``[rows, K // 32]``)::

    block.layers.<L>.attention.q_proj.weight[_scale]
    block.layers.<L>.attention.k_proj.weight[_scale]
    block.layers.<L>.attention.v_proj.weight[_scale]
    block.layers.<L>.attention.linear_proj.weight[_scale]

LightX2V's official MAGI-2 attention consumes a fused ``linear_qkv`` whose row layout
is, for every modality chunk, ``[q (num_heads * head_dim); k (num_query_groups * head_dim);
v (num_query_groups * head_dim)]`` stacked over ``num_modality`` modalities (3 for MM
layers ``mm_layers``, 1 otherwise).  This loader fuses/reorders the offline Q/K/V tensors
into exactly that BF16-checkpoint row layout (plus ``linear_proj``) so the existing
``Magi2ModalityLinearWeights`` modality split and ``mxfp8-npu`` offline MMWeight path can
consume them unchanged.
"""

from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import torch
from loguru import logger
from safetensors import safe_open

from .offline_quant_ckpt import build_key_index, resolve_quant_dir

_ATTN_PROJS = ("q_proj", "k_proj", "v_proj", "linear_proj")


class OfflineAttnQuantLoader:
    """Per-layer offline MXFP8 attention weight reader (msModelSlim -> LightX2V layout)."""

    def __init__(self, ckpt_dir: str, *, arch_config: Any, max_workers: int = 8) -> None:
        self.ckpt_dir = resolve_quant_dir(ckpt_dir)
        desc_path = os.path.join(self.ckpt_dir, "quant_model_description.json")
        if os.path.exists(desc_path):
            with open(desc_path, "r", encoding="utf-8") as fh:
                desc = json.load(fh)
            qtype = desc.get("model_quant_type")
            # Mixed checkpoints (e.g. W4A4_MXFP4 routed experts + W8A8_MXFP8 others) keep
            # attention projections in W8A8_MXFP8; verify per-key when the description has strings.
            if qtype is not None and qtype not in ("W8A8_MXFP8", "W4A4_MXFP4"):
                raise ValueError(f"offline attention checkpoint {self.ckpt_dir} model_quant_type={qtype!r}, expected 'W8A8_MXFP8' or mixed 'W4A4_MXFP4'")
            for proj in _ATTN_PROJS:
                key = f"block.layers.0.attention.{proj}.weight"
                qval = desc.get(key)
                if isinstance(qval, str) and qval != "W8A8_MXFP8":
                    raise ValueError(f"offline attention checkpoint {self.ckpt_dir} {key} quant={qval!r}, expected 'W8A8_MXFP8'")
        self.max_workers = max(1, int(max_workers))
        self.hidden_size = int(arch_config.hidden_size)
        self.head_dim = int(arch_config.head_dim)
        self.num_heads = int(arch_config.num_attention_heads)
        self.num_query_groups = int(arch_config.num_query_groups)
        self.num_modality = int(arch_config.num_modality)
        self.mm_layers = frozenset(int(i) for i in arch_config.mm_layers)
        self.num_layers = int(arch_config.num_layers)
        self.keys = build_key_index(ckpt_dir)
        self._validate_schema()

    # ------------------------------------------------------------------ schema
    def _validate_schema(self) -> None:
        needed: list[str] = []
        for proj in _ATTN_PROJS:
            needed.append(f"block.layers.0.attention.{proj}.weight")
            needed.append(f"block.layers.0.attention.{proj}.weight_scale")
        missing = [k for k in needed if k not in self.keys]
        if missing:
            raise ValueError(f"offline attention checkpoint {self.ckpt_dir} missing {len(missing)} key(s), e.g. {missing[:3]}")

    def _num_modalities(self, layer_idx: int) -> int:
        return self.num_modality if int(layer_idx) in self.mm_layers else 1

    # ------------------------------------------------------------------ reading
    def _read_keys(self, keys: list[str]) -> dict[str, torch.Tensor]:
        by_shard: dict[str, list[str]] = defaultdict(list)
        missing: list[str] = []
        for k in keys:
            fname = self.keys.get(k)
            if fname is None:
                missing.append(k)
            else:
                by_shard[fname].append(k)
        if missing:
            raise KeyError(f"offline attention checkpoint {self.ckpt_dir} missing {len(missing)} key(s), e.g. {missing[:3]}")

        def _read(fname: str, ks: list[str]) -> dict[str, torch.Tensor]:
            with safe_open(os.path.join(self.ckpt_dir, fname), framework="pt") as fh:
                return {k: fh.get_tensor(k) for k in ks}

        out: dict[str, torch.Tensor] = {}
        if len(by_shard) == 1:
            fname, ks = next(iter(by_shard.items()))
            out.update(_read(fname, ks))
        else:
            workers = min(max(self.max_workers, 8), len(by_shard))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for part in pool.map(lambda item: _read(*item), by_shard.items()):
                    out.update(part)
        return out

    # ------------------------------------------------------------------ layout
    @staticmethod
    def _as_u8(t: torch.Tensor) -> torch.Tensor:
        if t.dtype == torch.uint8:
            return t
        if t.dtype == torch.float8_e4m3fn or t.dtype == getattr(torch, "float8_e8m0fnu", None):
            return t.view(torch.uint8)
        raise TypeError(f"unexpected offline attention tensor dtype {t.dtype}")

    def load_layer(self, layer_idx: int, *, with_log: bool = False) -> dict[str, torch.Tensor]:
        """Return fused/relayouted quantized attention tensors for ``blocks.<layer_idx>``.

        Keys are relative to ``blocks.<layer_idx>.``:
        ``attention.linear_qkv.weight[_scale]`` and ``attention.linear_proj.weight[_scale]``.
        ``weight`` tensors are ``float8_e4m3fn`` ``[rows, K]``; ``weight_scale`` tensors are
        ``uint8`` ``[rows, K // 32]`` (E8M0 group-32), both in the BF16 checkpoint row order.
        """
        t0 = time.perf_counter()
        prefix = f"block.layers.{int(layer_idx)}.attention"
        keys: list[str] = []
        for proj in _ATTN_PROJS:
            keys.append(f"{prefix}.{proj}.weight")
            keys.append(f"{prefix}.{proj}.weight_scale")
        raw = self._read_keys(keys)

        NM = self._num_modalities(layer_idx)
        K = self.hidden_size
        q_rows = self.num_heads * self.head_dim
        kv_rows = self.num_query_groups * self.head_dim
        proj_in = self.num_heads * self.head_dim

        def take(proj: str, rows: int, cols: int):
            w = raw[f"{prefix}.{proj}.weight"]
            s = raw[f"{prefix}.{proj}.weight_scale"]
            if w.dtype != torch.float8_e4m3fn:
                raise TypeError(f"offline layer {layer_idx} {proj}.weight dtype {w.dtype} != float8_e4m3fn")
            s_u8 = self._as_u8(s)
            if tuple(w.shape) != (NM * rows, cols):
                raise ValueError(f"offline layer {layer_idx} {proj}.weight shape {tuple(w.shape)} != expected {(NM * rows, cols)}")
            if tuple(s_u8.shape) != (NM * rows, cols // 32):
                raise ValueError(f"offline layer {layer_idx} {proj}.weight_scale shape {tuple(s_u8.shape)} != expected {(NM * rows, cols // 32)}")
            return w.view(torch.uint8).contiguous(), s_u8.contiguous()

        qw, qs = take("q_proj", q_rows, K)
        kw, ks = take("k_proj", kv_rows, K)
        vw, vs = take("v_proj", kv_rows, K)

        qw3 = qw.view(NM, q_rows, K)
        kw3 = kw.view(NM, kv_rows, K)
        vw3 = vw.view(NM, kv_rows, K)
        qs3 = qs.view(NM, q_rows, K // 32)
        ks3 = ks.view(NM, kv_rows, K // 32)
        vs3 = vs.view(NM, kv_rows, K // 32)

        fused_w = torch.cat([torch.cat([qw3[m], kw3[m], vw3[m]], dim=0) for m in range(NM)], dim=0).contiguous().view(torch.float8_e4m3fn)
        fused_s = torch.cat([torch.cat([qs3[m], ks3[m], vs3[m]], dim=0) for m in range(NM)], dim=0).contiguous()

        lp_w, lp_s = take("linear_proj", K, proj_in)
        lp_w = lp_w.contiguous().view(torch.float8_e4m3fn)

        expected_fused_rows = NM * (q_rows + 2 * kv_rows)
        if tuple(fused_w.shape) != (expected_fused_rows, K):
            raise ValueError(f"offline layer {layer_idx} fused linear_qkv shape {tuple(fused_w.shape)} != {(expected_fused_rows, K)}")

        if with_log:
            logger.info(f"[magi2-offline-attn] layer {layer_idx} NM={NM} qkv={tuple(fused_w.shape)} proj={tuple(lp_w.shape)} read in {time.perf_counter() - t0:.1f}s")
        return {
            "attention.linear_qkv.weight": fused_w,
            "attention.linear_qkv.weight_scale": fused_s,
            "attention.linear_proj.weight": lp_w,
            "attention.linear_proj.weight_scale": lp_s,
        }


__all__ = ["OfflineAttnQuantLoader"]
