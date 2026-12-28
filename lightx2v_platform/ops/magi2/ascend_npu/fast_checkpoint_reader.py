# SPDX-License-Identifier: Apache-2.0
"""Explicit ``preadv`` safetensors reader for MAGI-2 checkpoint streaming.

The mmap-backed ``safe_open`` path used by :mod:`checkpoint_io` only creates lazy
views: every byte of a tensor is faulted in from the page cache on first access,
so the whole I/O cost surfaces inside the layout-prep step, page faults are
serialised per tensor, and the ~899 GiB base checkpoint competes with the
~140 GiB/rank resident CPU weights for page cache.

This reader instead parses the safetensors header once per shard and issues
aligned ``preadv`` calls straight into the destination CPU tensor (allocated
with up to one page of headroom so the returned tensor is a contiguous view
with no extra copy).  ``O_DIRECT`` bypasses the page cache entirely, which both
avoids evicting the checkpoint and lifts read throughput from ~3 GB/s
(buffered/page-cache bound) to the raw device rate.  Filesystems that reject
``O_DIRECT`` transparently fall back to buffered ``preadv``.
"""

from __future__ import annotations

import json
import os
import struct
from threading import Lock

import torch

_ALIGN = 4096
_CHUNK = 32 << 20

_DTYPE_MAP = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F8_E4M3": torch.float8_e4m3fn,
    "F32": torch.float32,
    "F64": torch.float64,
    "I8": torch.int8,
    "U8": torch.uint8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "BOOL": torch.bool,
}


class FastSafetensorsReader:
    """Thread-safe safetensors reader backed by ``os.preadv`` / ``O_DIRECT``."""

    def __init__(self) -> None:
        self._headers: dict[str, tuple[dict, int]] = {}
        self._fds: dict[tuple[str, bool], int] = {}
        self._direct_ok: dict[str, bool] = {}
        self._fd_lock = Lock()

    # ------------------------------------------------------------------ metadata
    def _header(self, path: str) -> tuple[dict, int]:
        cached = self._headers.get(path)
        if cached is None:
            with open(path, "rb") as f:
                header_len = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(header_len))
            cached = (header, 8 + int(header_len))
            self._headers[path] = cached
        return cached

    def _fd(self, path: str, direct: bool) -> int:
        key = (path, direct)
        with self._fd_lock:
            if key not in self._fds:
                flags = os.O_RDONLY | (getattr(os, "O_DIRECT", 0) if direct else 0)
                self._fds[key] = os.open(path, flags)
            return self._fds[key]

    def tensor_nbytes(self, path: str, name: str, row_range: tuple[int, int] | None = None) -> int:
        header, _ = self._header(path)
        info = header[name]
        b0, b1 = info["data_offsets"]
        if row_range is not None:
            rows = int(info["shape"][0])
            row_bytes = (int(b1) - int(b0)) // rows
            return (int(row_range[1]) - int(row_range[0])) * row_bytes
        return int(b1) - int(b0)

    # ------------------------------------------------------------------ reading
    def read(self, path: str, name: str, row_range: tuple[int, int] | None = None, direct: bool | None = None) -> torch.Tensor:
        header, data_start = self._header(path)
        info = header[name]
        dtype = _DTYPE_MAP.get(info["dtype"])
        if dtype is None:
            raise ValueError(f"Unsupported safetensors dtype {info['dtype']!r} for {name}")
        shape = [int(d) for d in info["shape"]]
        b0, b1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        if row_range is not None:
            start, end = int(row_range[0]), int(row_range[1])
            total = shape[0] if shape else 1
            if start < 0 or end > total or start >= end:
                raise ValueError(f"{name}: row range [{start}, {end}) outside {total} rows")
            row_bytes = (b1 - b0) // total
            off = data_start + b0 + start * row_bytes
            nbytes = (end - start) * row_bytes
            out_shape = [end - start] + shape[1:]
        else:
            off = data_start + b0
            nbytes = b1 - b0
            out_shape = shape
        itemsize = dtype.itemsize
        # EP-sharded (per-rank disjoint) tensors bypass the page cache with O_DIRECT; replicated
        # tensors (attention/dense/shared) stay in the page cache so the 8 ranks read them once.
        if direct is None:
            direct = row_range is not None
        direct_ok = direct and bool(getattr(os, "O_DIRECT", 0)) and self._direct_ok.get(path, True)
        if direct_ok and nbytes >= _ALIGN * 4 and off % itemsize == 0:
            try:
                return self._read_direct(path, off, nbytes, dtype, out_shape, itemsize)
            except OSError:
                # Filesystem does not support O_DIRECT (e.g. NFS): fall back to buffered preadv.
                # Concurrent reads may still hold this descriptor. Close it after the pool drains.
                self._direct_ok[path] = False
        return self._read_buffered(path, off, nbytes, dtype, out_shape, itemsize)

    def _read_direct(self, path, off, nbytes, dtype, out_shape, itemsize):
        pad = off % _ALIGN
        aligned_len = (pad + nbytes + _ALIGN - 1) // _ALIGN * _ALIGN
        # Headroom guarantees a page-aligned read start and an aligned view offset.
        buf = torch.empty(nbytes + pad + _ALIGN * 2, dtype=torch.uint8)
        aoff = (-buf.data_ptr()) % _ALIGN
        mv = memoryview(buf.numpy())[aoff : aoff + aligned_len]
        try:
            fd = self._fd(path, True)
            foff = off - pad
            pos = 0
            while pos < aligned_len:
                n = min(_CHUNK, aligned_len - pos)
                got = os.preadv(fd, [mv[pos : pos + n]], foff + pos)
                if got <= 0:
                    raise OSError(f"short read from {path} at {foff + pos}")
                pos += got
        finally:
            mv.release()
        view = buf[aoff + pad : aoff + pad + nbytes]
        return view.view(dtype).view(out_shape)

    def _read_buffered(self, path, off, nbytes, dtype, out_shape, itemsize):
        buf = torch.empty(nbytes, dtype=torch.uint8)
        mv = memoryview(buf.numpy())
        try:
            fd = self._fd(path, False)
            pos = 0
            while pos < nbytes:
                n = min(_CHUNK, nbytes - pos)
                got = os.preadv(fd, [mv[pos : pos + n]], off + pos)
                if got <= 0:
                    raise OSError(f"short read from {path} at {off + pos}")
                pos += got
        finally:
            mv.release()
        return buf.view(dtype).view(out_shape)

    def close(self) -> None:
        for (path, _), fd in list(self._fds.items()):
            try:
                os.close(fd)
            except OSError:
                pass
        self._fds.clear()
