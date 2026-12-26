"""Optional single-node launcher to avoid random mmap reads from network storage.

Cache immutable model files in Linux anonymous memory, shared by all torchrun
workers. The last open descriptor releases the data when inference exits.
"""

import contextlib
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def _available():
    with open("/proc/meminfo") as f:
        available = next(int(line.split()[1]) * 1024 for line in f if line.startswith("MemAvailable:"))
    cg = Path("/sys/fs/cgroup")
    if (cg / "memory.max").exists():
        limit = (cg / "memory.max").read_text().strip()
        if limit != "max":
            available = min(available, int(limit) - int((cg / "memory.current").read_text()))
    return available


def _cache(entry):
    src, dest, fd = entry
    with src.open("rb", buffering=0) as stream, os.fdopen(fd, "wb", closefd=False) as out:
        while chunk := stream.read(8 << 20):
            out.write(chunk)
    if os.fstat(fd).st_size != src.stat().st_size:
        raise OSError(f"Short read while staging {src}")
    dest.symlink_to(f"/proc/{os.getpid()}/fd/{fd}")


def main(cmd):
    idx = cmd.index("--config_json") + 1
    config = json.loads(Path(cmd[idx]).read_text())
    base = Path(cmd[cmd.index("--model_path") + 1])
    with tempfile.TemporaryDirectory(prefix="magi2-") as directory, contextlib.ExitStack() as stack:
        paths = []
        for key, default in (("dit_original_ckpt", "base"), ("text_encoder_ckpt", "text_encoder")):
            source = Path(config.get(key, base / default))
            target = Path(directory) / default
            target.mkdir()
            for src in source.iterdir():
                if src.is_file():
                    if src.suffix == ".safetensors":
                        fd = os.memfd_create(src.name)
                        stack.callback(os.close, fd)
                        paths.append((src, target / src.name, fd))
                    else:
                        (target / src.name).symlink_to(src.resolve())
            config[key] = str(target)
        size = sum(src.stat().st_size for src, _, _ in paths)
        if size + (128 << 30) > _available():
            raise MemoryError("Not enough host RAM to stage the checkpoint with 128 GiB headroom. Unset MAGI2_HOST_CACHE.")
        print(f"Caching {len(paths)} files ({size / 2**30:.1f} GiB) in shared host RAM", flush=True)
        with ThreadPoolExecutor(max_workers=16) as pool:
            for n, _ in enumerate(pool.map(_cache, paths), 1):
                if n % 8 == 0 or n == len(paths):
                    print(f"Cached {n}/{len(paths)} files", flush=True)
        cfg = Path(directory) / "config.json"
        cfg.write_text(json.dumps(config))
        cmd[idx] = str(cfg)
        return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
