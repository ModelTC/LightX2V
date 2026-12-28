# SPDX-License-Identifier: Apache-2.0
"""Offline (msModelSlim) quantized MAGI-2 checkpoint loader for MindIE ``fused_mhmoe``.

The offline checkpoints produced by msModelSlim (``quant_model_description.json`` +
``quant_model_weights-XXXXX-of-YYYYY.safetensors``) store every routed expert as a
separate tensor keyed by expert row id::

    block.layers.<L>.mlp.moe_mlp.<row>.gate_proj.weight[_scale]
    block.layers.<L>.mlp.moe_mlp.<row>.up_proj.weight[_scale]
    block.layers.<L>.mlp.moe_mlp.<row>.down_proj.weight[_scale]

and the shared / modality experts as ``shared_{gate,up,down}_proj`` and
``modality_{gate,up,down}_proj``.  ``row`` is the global head-major expert row index
(``head * num_experts + expert``), matching the official BF16 checkpoint row layout.

This loader gathers the local EP row slice and returns the same 10 packed leaves that
``mindie_fused_mhmoe.quantize_mindie_moe_unit`` (mixed: routed MXFP4 + shared/modality
MXFP8) or ``quantize_mindie_w8a8_moe_unit`` (all MXFP8) produce online, so downstream
weight containers and inference code are unchanged.

Supported ``kind`` values:

* ``"w8a8"``  -- all-routed + shared/modality W8A8 MXFP8 (V2 checkpoint,
  ``MAGI2_AscendV1_V2_all_W8A8_MXFP8``); every routed weight is ``float8_e4m3fn``.
* ``"mixed"`` -- routed W4A4 MXFP4 (packed uint8) + shared/modality W8A8 MXFP8
  (V1 checkpoint, ``MAGI2_AscendV1_V1_routed_W4A4_MXFP4_others_W8A8_MXFP8``).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import torch
from loguru import logger
from safetensors import safe_open

_MOE_KEY_RE = re.compile(r"^block\.layers\.(\d+)\.mlp\.moe_mlp\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight(_scale)?$")
_SUPPORTED_KINDS = ("w8a8", "mixed")


def _index_cache_path(ckpt_dir: str) -> str:
    cache_root = os.environ.get("MAGI2_OFFLINE_INDEX_CACHE", "/tmp")
    digest = hashlib.md5(os.path.abspath(ckpt_dir).encode("utf-8")).hexdigest()[:12]
    return os.path.join(cache_root, f"magi2_offline_key_index_{digest}.json")


def resolve_quant_dir(ckpt_dir: str) -> str:
    """Resolve the directory that directly holds quant_model_weights-*.safetensors.

    Accepts either the shard directory itself or the model root that has a ``base/``
    sub-directory (``MAGI2_AscendV1_*`` layout: ``<root>/base/quant_model_*.safetensors``).
    """
    candidates = [ckpt_dir, os.path.join(ckpt_dir, "base")]
    for cand in candidates:
        if os.path.isdir(cand) and any(f.startswith("quant_model_weights-") and f.endswith(".safetensors") for f in os.listdir(cand)):
            return cand
    raise FileNotFoundError(f"no quant_model_weights-*.safetensors found under {ckpt_dir} or {os.path.join(ckpt_dir, 'base')}")


def build_key_index(ckpt_dir: str, *, use_cache: bool = True) -> dict[str, str]:
    """Map every ``block.layers.*`` key in the offline checkpoint to its shard file name."""
    ckpt_dir = resolve_quant_dir(ckpt_dir)
    cache_path = _index_cache_path(ckpt_dir)
    if use_cache and os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            if data.get("ckpt_dir") == os.path.abspath(ckpt_dir) and data.get("files"):
                return data["keys"]
        except Exception:  # noqa: BLE001 - corrupt cache falls back to rescan
            pass

    shards = sorted(f for f in os.listdir(ckpt_dir) if f.startswith("quant_model_weights-") and f.endswith(".safetensors"))
    if not shards:
        raise FileNotFoundError(f"no quant_model_weights-*.safetensors shards under {ckpt_dir}")
    keys: dict[str, str] = {}
    t0 = time.perf_counter()
    for fname in shards:
        with safe_open(os.path.join(ckpt_dir, fname), framework="pt") as fh:
            for k in fh.keys():
                if k.startswith("block.layers."):
                    keys[k] = fname
    logger.info(f"[magi2-offline] indexed {len(keys)} keys in {len(shards)} shards from {ckpt_dir} in {time.perf_counter() - t0:.1f}s")
    if use_cache:
        try:
            tmp = cache_path + f".tmp{os.getpid()}"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump({"ckpt_dir": os.path.abspath(ckpt_dir), "files": len(shards), "keys": keys}, fh)
            os.replace(tmp, cache_path)
        except Exception as exc:  # noqa: BLE001 - cache write is best effort
            logger.warning(f"[magi2-offline] failed to write key index cache {cache_path}: {exc}")
    return keys


def _to_u8(t: torch.Tensor) -> torch.Tensor:
    """Reinterpret float8_e4m3fn / uint8 tensor storage as uint8 without a copy when possible."""
    if t.dtype == torch.uint8:
        return t
    return t.view(torch.uint8)


class OfflineMindieMoeLoader:
    """Per-layer offline MoE weight reader producing MindIE packed uint8 leaves."""

    def __init__(
        self,
        ckpt_dir: str,
        *,
        arch_config: Any,
        ep_row_range: tuple[int, int] | None,
        kind: str,
        max_workers: int = 8,
    ) -> None:
        if kind not in _SUPPORTED_KINDS:
            raise ValueError(f"offline MoE kind must be one of {_SUPPORTED_KINDS}, got {kind!r}")
        self.ckpt_dir = resolve_quant_dir(ckpt_dir)
        self.kind = kind
        desc_path = os.path.join(self.ckpt_dir, "quant_model_description.json")
        if os.path.exists(desc_path):
            with open(desc_path, "r", encoding="utf-8") as fh:
                desc = json.load(fh)
            qtype = desc.get("model_quant_type")
            expect_qtype = "W8A8_MXFP8" if kind == "w8a8" else None
            if expect_qtype is not None and qtype is not None and qtype != expect_qtype:
                raise ValueError(f"offline checkpoint {self.ckpt_dir} model_quant_type={qtype!r}, expected {expect_qtype!r}")
        self.max_workers = max(1, int(max_workers))
        self.hidden_size = int(arch_config.hidden_size)
        self.intermediate_size = int(arch_config.moe_expert_intermediate_size)
        self.moe_head_dim = int(arch_config.split_merge_dim) // int(arch_config.moe_num_heads)
        self.num_modality = int(arch_config.num_modality)
        total_rows = int(arch_config.moe_num_heads) * int(arch_config.moe_num_experts)
        if ep_row_range is None:
            self.row_start, self.row_end = 0, total_rows
        else:
            self.row_start, self.row_end = int(ep_row_range[0]), int(ep_row_range[1])
            if not (0 <= self.row_start < self.row_end <= total_rows):
                raise ValueError(f"EP row range {ep_row_range} out of checkpoint rows [0, {total_rows})")
        self.keys = build_key_index(ckpt_dir)
        self._validate_schema()

    # ------------------------------------------------------------------ schema
    def _validate_schema(self) -> None:
        moe_layers = sorted({int(m.group(1)) for k in self.keys if (m := _MOE_KEY_RE.match(k))})
        probed = moe_layers[0] if moe_layers else None
        if probed is None:
            raise ValueError(f"no per-expert moe_mlp keys found in {self.ckpt_dir}")
        probe_row = self.row_start
        gate_key = f"block.layers.{probed}.mlp.moe_mlp.{probe_row}.gate_proj.weight"
        shared_key = f"block.layers.{probed}.mlp.shared_gate_proj.weight"
        if gate_key not in self.keys or shared_key not in self.keys:
            raise ValueError(f"offline checkpoint schema mismatch: expected per-expert keys like {gate_key!r} and {shared_key!r}")
        self._pinned_shard_cache: dict[str, dict[str, torch.Tensor]] = {}

    # ------------------------------------------------------------------ reading
    def _read_keys(self, by_shard: dict[str, list[str]]) -> dict[str, torch.Tensor]:
        # Chunk keys per shard so many small tensor reads run concurrently across threads.
        tasks: list[tuple[str, list[str]]] = []
        chunk = 32
        for fname, keys in by_shard.items():
            for i in range(0, len(keys), chunk):
                tasks.append((fname, keys[i : i + chunk]))

        def _read_task(task: tuple[str, list[str]]) -> dict[str, torch.Tensor]:
            fname, keys = task
            part: dict[str, torch.Tensor] = {}
            with safe_open(os.path.join(self.ckpt_dir, fname), framework="pt") as fh:
                for k in keys:
                    part[k] = fh.get_tensor(k)
            return part

        out: dict[str, torch.Tensor] = {}
        if len(tasks) == 1:
            out.update(_read_task(tasks[0]))
        else:
            workers = min(max(self.max_workers, 8), len(tasks))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for part in pool.map(_read_task, tasks):
                    out.update(part)
        return out

    def load_layer(self, layer_idx: int, *, row_range: tuple[int, int] | None = None, with_log: bool = False) -> dict[str, torch.Tensor]:
        """Return the 10 packed leaves for ``blocks.<layer_idx>.mlp.mindie.*``."""
        t0 = time.perf_counter()
        prefix = f"block.layers.{int(layer_idx)}.mlp"
        start, end = (self.row_start, self.row_end) if row_range is None else (int(row_range[0]), int(row_range[1]))
        rows = end - start
        inter, hdim, hidden, n_mod = self.intermediate_size, self.moe_head_dim, self.hidden_size, self.num_modality

        needed: list[str] = []
        for r in range(start, end):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                needed.append(f"{prefix}.moe_mlp.{r}.{proj}.weight")
                needed.append(f"{prefix}.moe_mlp.{r}.{proj}.weight_scale")
        for base in ("shared", "modality"):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                needed.append(f"{prefix}.{base}_{proj}.weight")
                needed.append(f"{prefix}.{base}_{proj}.weight_scale")

        by_shard: dict[str, list[str]] = defaultdict(list)
        missing: list[str] = []
        for k in needed:
            f = self.keys.get(k)
            if f is None:
                missing.append(k)
            else:
                by_shard[f].append(k)
        if missing:
            raise KeyError(f"offline checkpoint {self.ckpt_dir} missing {len(missing)} keys, e.g. {missing[:3]}")
        raw = self._read_keys(dict(by_shard))

        def u8(k: str) -> torch.Tensor:
            return _to_u8(raw[k]).contiguous()

        # ---- routed experts [rows, ...] ----
        gate_w, gate_s, up_w, up_s, down_w, down_s = [], [], [], [], [], []
        for r in range(start, end):
            gate_w.append(u8(f"{prefix}.moe_mlp.{r}.gate_proj.weight"))
            gate_s.append(u8(f"{prefix}.moe_mlp.{r}.gate_proj.weight_scale"))
            up_w.append(u8(f"{prefix}.moe_mlp.{r}.up_proj.weight"))
            up_s.append(u8(f"{prefix}.moe_mlp.{r}.up_proj.weight_scale"))
            down_w.append(u8(f"{prefix}.moe_mlp.{r}.down_proj.weight"))
            down_s.append(u8(f"{prefix}.moe_mlp.{r}.down_proj.weight_scale"))
        w_gate = torch.stack(gate_w, dim=0)
        s_gate = torch.stack(gate_s, dim=0)
        w_up = torch.stack(up_w, dim=0)
        s_up = torch.stack(up_s, dim=0)
        w_down = torch.stack(down_w, dim=0)
        s_down = torch.stack(down_s, dim=0)

        inner_div = 1 if self.kind == "w8a8" else 2
        expect = (
            ("w_gate_weight", w_gate, (rows, inter, hdim // inner_div)),
            ("w_gate_weight_scale", s_gate, (rows, inter, hdim // 32)),
            ("w_up_weight", w_up, (rows, inter, hdim // inner_div)),
            ("w_up_weight_scale", s_up, (rows, inter, hdim // 32)),
            ("w_down_weight", w_down, (rows, hdim, inter // inner_div)),
            ("w_down_weight_scale", s_down, (rows, hdim, inter // 32)),
        )
        for name, t, shp in expect:
            if tuple(t.shape) != shp:
                raise ValueError(f"offline layer {layer_idx} {name} shape {tuple(t.shape)} != expected {shp}")

        # ---- shared + modality -> stacked [1 + num_modality, ...] ----
        sg_w, sg_s = u8(f"{prefix}.shared_gate_proj.weight"), u8(f"{prefix}.shared_gate_proj.weight_scale")
        su_w, su_s = u8(f"{prefix}.shared_up_proj.weight"), u8(f"{prefix}.shared_up_proj.weight_scale")
        sd_w, sd_s = u8(f"{prefix}.shared_down_proj.weight"), u8(f"{prefix}.shared_down_proj.weight_scale")
        mg_w, mg_s = u8(f"{prefix}.modality_gate_proj.weight"), u8(f"{prefix}.modality_gate_proj.weight_scale")
        mu_w, mu_s = u8(f"{prefix}.modality_up_proj.weight"), u8(f"{prefix}.modality_up_proj.weight_scale")
        md_w, md_s = u8(f"{prefix}.modality_down_proj.weight"), u8(f"{prefix}.modality_down_proj.weight_scale")

        if tuple(sg_w.shape) != (inter, hidden) or tuple(su_w.shape) != (inter, hidden) or tuple(sd_w.shape) != (hidden, inter):
            raise ValueError(f"offline layer {layer_idx} shared shapes unexpected: gate={tuple(sg_w.shape)} up={tuple(su_w.shape)} down={tuple(sd_w.shape)}")
        if tuple(mg_w.shape) != (n_mod * inter, hidden) or tuple(mu_w.shape) != (n_mod * inter, hidden) or tuple(md_w.shape) != (n_mod * hidden, inter):
            raise ValueError(f"offline layer {layer_idx} modality shapes unexpected: gate={tuple(mg_w.shape)} up={tuple(mu_w.shape)} down={tuple(md_w.shape)}")

        shared_fc1 = torch.cat([sg_w, su_w], dim=0)  # [2I, hidden]
        shared_fc1_s = torch.cat([sg_s, su_s], dim=0)  # [2I, hidden/32]
        mod_g = mg_w.view(n_mod, inter, hidden)
        mod_u = mu_w.view(n_mod, inter, hidden)
        modality_fc1 = torch.stack([torch.cat([mod_g[m], mod_u[m]], dim=0) for m in range(n_mod)], dim=0)  # [n_mod, 2I, hidden]
        mod_gs = mg_s.view(n_mod, inter, hidden // 32)
        mod_us = mu_s.view(n_mod, inter, hidden // 32)
        modality_fc1_s = torch.stack([torch.cat([mod_gs[m], mod_us[m]], dim=0) for m in range(n_mod)], dim=0)

        w_shared_fc1 = torch.cat([shared_fc1.unsqueeze(0), modality_fc1], dim=0).contiguous()  # [1+n_mod, 2I, hidden]
        w_shared_fc1_scale = torch.cat([shared_fc1_s.unsqueeze(0), modality_fc1_s], dim=0).contiguous()
        w_shared_fc2 = torch.cat([sd_w.unsqueeze(0), md_w.view(n_mod, hidden, inter)], dim=0).contiguous()  # [1+n_mod, hidden, inter]
        w_shared_fc2_scale = torch.cat([sd_s.unsqueeze(0), md_s.view(n_mod, hidden, inter // 32)], dim=0).contiguous()

        out = {
            "w_gate_weight": w_gate.contiguous(),
            "w_gate_weight_scale": s_gate.contiguous(),
            "w_up_weight": w_up.contiguous(),
            "w_up_weight_scale": s_up.contiguous(),
            "w_down_weight": w_down.contiguous(),
            "w_down_weight_scale": s_down.contiguous(),
            "w_shared_fc1": w_shared_fc1,
            "w_shared_fc1_scale": w_shared_fc1_scale,
            "w_shared_fc2": w_shared_fc2,
            "w_shared_fc2_scale": w_shared_fc2_scale,
        }
        if with_log:
            logger.info(f"[magi2-offline] layer {layer_idx} kind={self.kind} rows=[{start},{end}) loaded in {time.perf_counter() - t0:.1f}s")
        return out


__all__ = ["OfflineMindieMoeLoader", "build_key_index", "resolve_quant_dir"]
