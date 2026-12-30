# SPDX-License-Identifier: Apache-2.0
"""Read a safetensors shard once per local process group and prefetch its successor."""

import errno
import mmap
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import torch.distributed as dist
from loguru import logger
from safetensors import safe_open

_DIRECT_IO_SUPPORTED = all(hasattr(os, key) for key in ("memfd_create", "O_DIRECT", "preadv"))


def _direct_stage(path, readers):
    """Return a caller-owned memfd with exactly the original file bytes."""
    page = mmap.PAGESIZE
    chunk = 32 << 20
    src = os.open(path, os.O_RDONLY | os.O_DIRECT)
    try:
        count = os.fstat(src).st_size
        size = (count + page - 1) // page * page
        if not count:
            raise ValueError(f"Empty checkpoint file: {path}")
        dst = os.memfd_create(os.path.basename(path))
        try:
            os.ftruncate(dst, size)
            with mmap.mmap(dst, size) as buf:

                def read(i):
                    for pos in range(i * chunk, size, readers * chunk):
                        with memoryview(buf)[pos : pos + chunk] as view:
                            got = os.preadv(src, [view], pos)
                        if got != min(chunk, count - pos):
                            raise EOFError(f"Short read from {path} at {pos}: {got} bytes")

                with ThreadPoolExecutor(readers) as pool:
                    list(pool.map(read, range(readers)))
            os.ftruncate(dst, count)
            return dst
        except BaseException:
            os.close(dst)
            raise
    finally:
        os.close(src)


def _staged_path(path, readers):
    try:
        fd = _direct_stage(path, readers)
    except OSError as err:
        if err.errno in {errno.EINVAL, errno.EOPNOTSUPP, errno.ENOSYS, errno.EPERM}:
            logger.warning("Direct read unsupported for {}, using safetensors mmap", path)
            return None
        raise
    return fd


def _group_values(group, value):
    values = [None] * dist.get_world_size(group)
    dist.all_gather_object(values, value, group=group)
    return values


@contextmanager
def staged_files(paths, *, readers, group=None):
    """Read one shard ahead. Finish copying all tensor views inside each file context."""
    if not readers:
        yield safe_open
        return
    paths = tuple(map(os.fspath, paths))
    supported = _DIRECT_IO_SUPPORTED
    if group is not None:
        plans = _group_values(group, (paths, supported, os.uname().nodename if supported else None))
        if any(plan[0] != paths for plan in plans):
            raise ValueError("Shared checkpoint readers must open the same files in the same order")
        supported = all(plan[1] and plan[2] == plans[0][2] for plan in plans)
    if not supported:
        logger.warning("Direct checkpoint reads are unavailable. Using safetensors mmap.")
        yield safe_open
        return

    leader = group is None or dist.get_rank(group) == 0
    pending = deque()
    index = 0

    @contextmanager
    def open_file(path, **kwargs):
        nonlocal index
        message = [(None, None)]
        fd = None
        try:
            try:
                if leader:
                    for future_path in paths[index + len(pending) : index + 2]:
                        pending.append(pool.submit(_staged_path, future_path, readers))
                    fd = pending[0].result()
                    pending.popleft()
                    if fd is not None:
                        st = os.fstat(fd)
                        message[0] = ((f"/proc/{os.getpid()}/fd/{fd}", st.st_dev, st.st_ino), None)
            except BaseException as exc:
                message[0] = (None, f"Cannot prefetch {path}: {exc!r}")
                raise
            finally:
                if group is not None:
                    dist.broadcast_object_list(message, src=dist.get_global_rank(group, 0), group=group)
            mapping, error = message[0]
            if error is not None:
                raise RuntimeError(error)

            failure = None
            try:
                if os.fspath(path) != paths[index]:
                    raise ValueError(f"Expected {paths[index]}, got {path}")
                index += 1
                src = path
                if mapping is not None:
                    proc, dev, ino = mapping
                    try:
                        st = os.stat(proc)
                        if (st.st_dev, st.st_ino) == (dev, ino) and os.access(proc, os.R_OK):
                            src = proc
                    except OSError:
                        logger.warning("Cannot access shared mapping for {}, reading the original shard", path)
                with safe_open(src, **kwargs) as handle:
                    yield handle
            except BaseException as exc:
                # A closed unit generator carries the consumer's original error.
                failure = repr(exc.__context__ if isinstance(exc, GeneratorExit) and exc.__context__ else exc)
                raise
            finally:
                if group is not None:
                    errors = _group_values(group, failure)
                    if failure is None and any(errors):
                        raise RuntimeError(f"Peer failed loading {path}: {errors}")
        finally:
            if fd is not None:
                os.close(fd)

    with ThreadPoolExecutor(2) as pool:
        try:
            yield open_file
        finally:
            for job in pending:
                if not job.cancel() and job.exception() is None:
                    fd = job.result()
                    if fd is not None:
                        os.close(fd)
