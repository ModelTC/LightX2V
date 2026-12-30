"""Explicit, out-of-graph W8A8 tuning. No search or disk access on a cache miss."""

import argparse
import hashlib
import json
import math
import os
import tempfile
import warnings
from collections import defaultdict
from pathlib import Path

import torch
import triton

from .. import hardware
from . import dispatch


def _identity(device):
    device = torch.device(device)
    base = Path(__file__).parent
    fingerprint = hashlib.sha256()
    # Include new GEMM implementations without importing their optional dependencies.
    for src in (base.parent / "hardware.py", *sorted(base.rglob("*.py"))):
        fingerprint.update(src.relative_to(base.parent).as_posix().encode())
        fingerprint.update(src.read_bytes())
    return [
        1,
        torch.cuda.get_device_name(device),
        *hardware.get_device_info(device),
        str(torch.__version__),
        torch.version.cuda,
        triton.__version__,
        fingerprint.hexdigest(),
    ]


def _outside_graph():
    if torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing():
        raise RuntimeError("W8A8 tuning/cache loading must precede graph capture and compilation")


def _sanitize(entries):
    if not isinstance(entries, dict):
        return {}
    return {k: tuple(v) for k, v in entries.items() if isinstance(v, list) and len(v) in (2, 7) and all(type(i) is int for i in v)}


def _read(path, identity):
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("identity") != identity:
        return {}
    return _sanitize(data.get("entries"))


def load_cache(path, device=None):
    """Opt in to reading settings for this device before serving requests."""
    device = torch.device(device if device is not None else torch.cuda.current_device())
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    with torch.cuda.device(device):
        _outside_graph()
        try:
            entries = _read(Path(path), _identity(device))
        except (ValueError, OSError) as exc:
            warnings.warn(f"Ignoring invalid W8A8 cache: {exc}", stacklevel=2)
            entries = {}
        dispatch.install(device, entries)
        return len(entries)


def _save(path, identity, updates, *, invalidate=()):
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(str(path) + ".lock", "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            existing = _read(path, identity)
        except ValueError:
            existing = {}
        for key in invalidate:
            existing.pop(key, None)
        existing.update(updates)
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as temp:
            json.dump({"identity": identity, "entries": existing}, temp, indent=2, sort_keys=True)
        try:
            os.replace(temp.name, path)
        finally:
            Path(temp.name).unlink(missing_ok=True)


def _time(f, rep_ms):
    # Relative medians only. Publication numbers require separate repeated runs.
    return float(triton.testing.do_bench(f, warmup=5, rep=rep_ms, return_mode="median"))


def _check(out, ref, tol):
    if not torch.isfinite(out).all():
        return False
    return (out.float() - ref.float()).norm() <= tol * ref.float().norm().clamp_min(1e-10)


@torch.no_grad()
def tune_linear(x, b, scale_b, bias=None, *, out_dtype=None, path=None, rep_ms=25):
    """Tune a representative [M,K] input and its logical [K,N] weight.

    Call during explicit warmup only, before starting inference workers. Changes
    apply to exact shapes in the current process and optionally to a JSON cache.
    """
    from .api import fp8_quantize, fp8_scaled_mm, int8_quantize, int8_scaled_mm

    if x.ndim != 2 or b.ndim != 2 or not x.is_cuda or x.device != b.device or not x.numel() or not b.numel():
        raise ValueError("Expected nonempty 2-D CUDA X and B tensors on the same device")
    if b.dtype not in (torch.float8_e4m3fn, torch.int8):
        raise ValueError("Expected a quantized E4M3 or INT8 weight")
    with torch.cuda.device(x.device):
        _outside_graph()
        integer = b.dtype == torch.int8
        quant, mm = (int8_quantize, int8_scaled_mm) if integer else (fp8_quantize, fp8_scaled_mm)
        x = x if x.stride(1) == 1 else x.contiguous()
        dt = out_dtype or x.dtype
        ref_q, ref_s = quant(x)
        sb = scale_b.float().contiguous()
        bias = bias.contiguous() if bias is not None else None
        ref = mm(ref_q, b, ref_s, sb, dt, bias)
        out, q, sa = torch.empty_like(ref), torch.empty_like(ref_q), torch.empty_like(ref_s)
        qmax, eps = (127.0, 1e-10) if integer else (448.0, 1e-12)
        qopts = dispatch.quant_options(x.shape[1])
        opts = dispatch.mm_options(dispatch.default_mm(q, b, bias))
        qtimes, mtimes = {}, {}
        for qc in qopts:

            def quantize():
                dispatch.launch_q(x, q, sa, qmax, eps, qc)

            try:
                quantize()
                if torch.equal(q.view(torch.uint8), ref_q.view(torch.uint8)) and torch.equal(sa, ref_s):
                    qtimes[qc] = _time(quantize, rep_ms)
            except triton.runtime.errors.OutOfResources:
                continue
        if not qtimes:
            raise RuntimeError("No numerically valid quantizer")
        best_q = min(qtimes, key=qtimes.get)

        def full(cfg):
            dispatch.launch_q(x, q, sa, qmax, eps, best_q)
            dispatch.launch_mm(q, b, sa, sb, bias, out, cfg)

        for cfg in opts:
            try:
                full(cfg)
                if _check(out, ref, 0.003 if integer else 0.01):
                    mtimes[cfg] = _time(lambda: full(cfg), rep_ms)
            except triton.runtime.errors.OutOfResources:
                continue
        if not mtimes:
            raise RuntimeError("No numerically valid W8A8 configuration")
        best_mm = min(mtimes, key=mtimes.get)
        q_key = dispatch.quant_key(x, integer, qmax, eps)
        keys = dispatch.mm_keys(q, b, bias, dt)
        updates = {q_key: best_q, keys[0]: best_mm}
        dispatch.install(x.device, updates, merge=True)
        if path is not None:
            try:
                _save(Path(path), _identity(x.device), updates)
            except OSError as exc:
                warnings.warn(f"Using in-memory settings only: {exc}", stacklevel=2)
        return {
            "key": keys[0],
            "quant_key": q_key,
            "bucket": keys[1],
            "quant": best_q,
            "mm": best_mm,
            "linear_ms": mtimes[best_mm],
            "candidates": [(cfg, ms) for cfg, ms in mtimes.items()],
        }


def _bucket_presets(rows):
    """Share only candidates verified on multiple shapes and a held-out sample."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["bucket"]].append(row)
    result = {}
    for bucket, group in groups.items():
        train = [r for r in group if not r["holdout"]]
        holdout = [r for r in group if r["holdout"]]
        if len(set(r["key"] for r in train)) < 2 or not holdout:
            continue
        if {r["key"] for r in train} & {r["key"] for r in holdout}:
            continue
        scores = [dict(r["candidates"]) for r in train]
        valid = set.intersection(*(set(d) for d in scores))
        if not valid:
            continue
        best = min(valid, key=lambda cfg: sum(r["count"] * d[cfg] for r, d in zip(train, scores)))
        if all(dict(r["candidates"]).get(best, math.inf) <= r["linear_ms"] * 1.05 for r in group):
            result[bucket] = best
    return result


def _save_offline(path, identity, rows, presets):
    # Reusing a cache must not leak previously fitted exact shapes or rejected
    # buckets into a holdout evaluation. Preserve unrelated workloads.
    invalidate = {r["bucket"] for r in rows}
    held_out = {r[k] for r in rows if r["holdout"] for k in ("key", "quant_key")}
    updates = {}
    for row in rows:
        if not row["holdout"]:
            updates[row["key"]] = row["mm"]
            updates[row["quant_key"]] = row["quant"]
    for key in held_out:
        updates.pop(key, None)
    updates.update(presets)
    _save(path, identity, updates, invalidate=invalidate | held_out)


def main():
    parser = argparse.ArgumentParser(description="Offline W8A8 tuning on the current CUDA device")
    parser.add_argument("workloads", type=Path, help="JSON array of {m,n,k,kind,count?,holdout?}")
    parser.add_argument("cache", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--rep-ms", type=int, default=25)
    args = parser.parse_args()
    rows = []
    torch.manual_seed(2026)
    for v in json.loads(args.workloads.read_text()):
        m, n, k = (int(v[f]) for f in ("m", "n", "k"))
        if v["kind"] not in ("int8", "fp8") or min(m, n, k) < 1:
            raise ValueError(v)
        if v["kind"] == "fp8":
            hardware.validate_fp8()
        from .api import fp8_quantize, int8_quantize

        q = fp8_quantize if v["kind"] == "fp8" else int8_quantize
        x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
        w, s = q(torch.randn((n, k), device="cuda", dtype=x.dtype))
        holdout = bool(v.get("holdout"))
        row = tune_linear(x, w.t(), s, rep_ms=args.rep_ms)
        row.update(count=int(v.get("count", 1)), holdout=holdout)
        rows.append(row)
        dispatch.install(x.device, {})
        print(row["key"], row["mm"], row["linear_ms"], flush=True)
        del x, w, s
    presets = _bucket_presets(rows)
    if rows:
        _save_offline(args.cache, _identity(torch.cuda.current_device()), rows, presets)
    if args.report:
        args.report.write_text(json.dumps({"measurements": rows, "buckets": presets}, indent=2))


if __name__ == "__main__":
    main()
