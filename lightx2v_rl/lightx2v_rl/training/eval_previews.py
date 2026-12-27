"""Select and save fixed T2I evaluation previews across distributed ranks."""

import json
from io import BytesIO
from pathlib import Path

import torch
import torch.distributed as dist
from PIL import Image


def save_eval_previews(previews, output, updates, rank, world_size, monitor, *, guidance_scale):
    if dist.is_initialized():
        shards = [None] * world_size if rank == 0 else None
        dist.gather_object(previews, shards, dst=0)
        if rank != 0:
            return {}
        previews = [preview for shard in shards for preview in shard]
    directory = output / "evaluation" / f"update-{updates:09d}"
    manifest, media = [], {}
    if monitor is not None:
        from swanlab import Image as SwanImage

    for source, index, seed, prompt, png in sorted(previews):
        relative = Path(source) / f"{index:06d}.png"
        path = directory / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(png)
        manifest.append({"source": source, "cfg": guidance_scale, "index": index, "seed": seed, "prompt": prompt, "path": relative.as_posix()})
        if monitor is not None:
            media.setdefault(f"eval/{source}/images", []).append(SwanImage(str(path), caption=prompt))
    (directory / "samples.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return media


def preview_indices(dataset, limit):
    if not limit:
        return set()
    candidates = {}
    for index, row in enumerate(dataset.rows):
        if row["task_type"] == "t2i":
            key = " ".join(row["prompt"].casefold().split())
            candidates.setdefault(key, index)
    unique = list(candidates.values())
    count = min(limit, len(unique))
    return {unique[i * len(unique) // count] for i in range(count)}


def encode_eval_preview(source, index, seed, prompt, image):
    if isinstance(image, torch.Tensor):
        pixels = image.clamp(0, 1).mul(255).round().to(torch.uint8).permute(1, 2, 0).numpy()
        image = Image.fromarray(pixels)
    with BytesIO() as buffer:
        image.save(buffer, format="PNG")
        return source, index, seed, prompt, buffer.getvalue()


def eval_previews(rows, groups, selected, source, seed):
    return [encode_eval_preview(source, index, seed + index, row["prompt"], images[0]) for (index, row), (_, images) in zip(rows, groups, strict=True) if index in selected]
