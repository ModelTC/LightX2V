"""Texture a mesh with Hunyuan3D-2.1 and a reference image."""

import argparse
import os
import sys
import time
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

PAINT_MODEL = "hunyuan3d-paintpbr-v2-1"


@contextmanager
def local_weights(model_path, custom_pipeline, backend):
    if backend not in ("npu", "mlu"):
        yield model_path
        return

    # Diffusers imports the UNet from the snapshot, whose attention code assumes CUDA.
    weights = model_path.absolute() / PAINT_MODEL
    unet = custom_pipeline.absolute() / "unet"
    with TemporaryDirectory(prefix="hy3dpaint-") as directory:
        view = Path(directory) / PAINT_MODEL
        (view / "unet").mkdir(parents=True)
        for entry in weights.iterdir():
            if entry.name != "unet":
                (view / entry.name).symlink_to(entry)
        for entry in (weights / "unet").iterdir():
            if entry.name in ("modules.py", "attn_processor.py"):
                entry = unet / entry.name
            (view / "unet" / entry.name).symlink_to(entry)
        yield directory


def load_pipeline(args):
    root = args.hy_repo / "hy3dpaint"
    realesrgan = args.realesrgan_ckpt_path or str(root / "ckpt" / "RealESRGAN_x4plus.pth")
    for path in (root / "textureGenPipeline.py", args.model_path / PAINT_MODEL / "model_index.json", realesrgan):
        if not os.path.isfile(path):
            raise FileNotFoundError(path)

    backend = args.device.split(":", 1)[0]
    if backend == "mlu":
        import torch_mlu  # noqa: F401

    # Upstream imports utils and DifferentiableRenderer as top-level packages.
    sys.path.insert(0, str(root))
    from utils.torchvision_fix import apply_fix

    apply_fix()
    from textureGenPipeline import Hunyuan3DPaintConfig, Hunyuan3DPaintPipeline
    from utils import multiview_utils

    config = Hunyuan3DPaintConfig(max_num_view=6, resolution=512)
    config.device = args.device
    config.multiview_cfg_path = root / "cfgs" / "hunyuan-paint-pbr.yaml"
    config.custom_pipeline = root / "hunyuanpaintpbr"
    config.realesrgan_ckpt_path = realesrgan
    if args.dino_ckpt_path is not None:
        config.dino_ckpt_path = args.dino_ckpt_path

    # Override only the two names used by hy3dpaint during multiview initialization.
    load = partial(multiview_utils.DiffusionPipeline.from_pretrained, trust_remote_code=True)
    with (
        local_weights(args.model_path, config.custom_pipeline, backend) as snapshot,
        patch.multiple(
            multiview_utils,
            huggingface_hub=SimpleNamespace(snapshot_download=lambda **kwargs: snapshot),
            DiffusionPipeline=SimpleNamespace(from_pretrained=load),
        ),
    ):
        return Hunyuan3DPaintPipeline(config)


@contextmanager
def profile_models(pipeline):
    if int(os.getenv("PROFILING_DEBUG_LEVEL", "0")) < 1:
        yield
        return

    import torch
    from loguru import logger

    device = torch.device(pipeline.config.device)
    synchronize = getattr(torch, device.type).synchronize
    labels = {"multiview_model": "multiview diffusion model", "super_model": "super-resolution model"}
    elapsed = dict.fromkeys(labels, 0.0)

    def timed(key):
        model = pipeline.models[key]

        def call(*args, **kwargs):
            synchronize(device)
            start = time.perf_counter()
            result = model(*args, **kwargs)
            synchronize(device)
            elapsed[key] += time.perf_counter() - start
            return result

        return call

    with patch.dict(pipeline.models, {key: timed(key) for key in labels}):
        yield

    for key, label in labels.items():
        logger.info(f"[Profile] Single GPU - Level1_Log Hunyuan3D Paint {label} cost {elapsed[key]:.6f} seconds")
    logger.info(f"[Profile] Single GPU - Level1_Log Hunyuan3D Paint model total cost {sum(elapsed.values()):.6f} seconds")


def paint_mesh(pipeline, mesh_path, image_path, output, use_remesh):
    with TemporaryDirectory(dir=output.parent) as directory:
        if use_remesh:
            # Upstream writes white_mesh_remesh.obj next to its input.
            source = os.path.join(directory, "input" + os.path.splitext(mesh_path)[1])
            os.symlink(os.path.abspath(mesh_path), source)
            mesh_path = source

        # Only publish files from this run. GLB conversion can fail silently.
        result = Path(directory) / "paint" / output.name
        result.parent.mkdir()
        with profile_models(pipeline):
            pipeline(
                mesh_path=mesh_path,
                image_path=image_path,
                output_mesh_path=str(result.with_suffix(".obj")),
                use_remesh=use_remesh,
                save_glb=output.suffix == ".glb",
            )

        if not result.is_file() or not result.stat().st_size:
            raise RuntimeError(f"Hunyuan3D failed to export {output.name}")
        files = {path: output.parent / path.name for path in result.parent.iterdir()}
        for target in files.values():
            if os.path.lexists(target):
                raise FileExistsError(target)
        for path, target in files.items():
            path.rename(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hy_repo", type=Path, required=True, help="Hunyuan3D-2.1 source tree containing hy3dpaint/")
    parser.add_argument("--model_path", type=Path, required=True, help=f"Local weights directory containing {PAINT_MODEL}/")
    parser.add_argument("--mesh_path", required=True, help="Input GLB or OBJ mesh")
    parser.add_argument("--image_path", required=True, help="Reference image")
    parser.add_argument("--output", type=Path, required=True, help="New textured mesh (.glb or .obj)")
    parser.add_argument("--device", default=os.getenv("AI_DEVICE", "cuda"), help="Defaults to AI_DEVICE or cuda")
    parser.add_argument("--dino_ckpt_path", help="DINOv2 model ID or local directory")
    parser.add_argument("--realesrgan_ckpt_path", help="Path to RealESRGAN_x4plus.pth")
    parser.add_argument("--no_remesh", action="store_true", help="Skip mesh simplification")
    args = parser.parse_args()

    output = args.output
    if output.suffix not in (".glb", ".obj"):
        parser.error("--output must end in .glb or .obj")
    for path in (args.mesh_path, args.image_path):
        if not os.path.isfile(path):
            parser.error(f"Missing input file: {path}")
    if os.path.lexists(output):
        parser.error(f"Output already exists: {output}")

    output.parent.mkdir(parents=True, exist_ok=True)
    pipeline = load_pipeline(args)
    paint_mesh(pipeline, args.mesh_path, args.image_path, output, not args.no_remesh)
    print(f"Saved textured mesh: {output}")


if __name__ == "__main__":
    main()
