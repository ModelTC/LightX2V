"""Measure one fresh Wan2.1 T2V worker, including imports, initialization and its first video."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

STARTED = time.perf_counter()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preload", "baseline", "infer"))
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[4] / "configs/offload/block/wan_t2v_1_3b_store.json",
        help="Wan2.1 BF16 block-offload JSON (defaults to the 1.3B restart preset)",
    )
    parser.add_argument("--name", help="Override the cpu_weight_store name from the config")
    args = parser.parse_args()

    import torch

    model = args.model_path.resolve()
    config = json.loads(args.config.read_text())
    config.update(model_path=str(model), model_cls="wan2.1", task="t2v")
    name = args.name or config.get("cpu_weight_store") or "wan21"
    if args.mode == "preload":
        from lightx2v.common.offload.cpu_weight_store import serve
        from lightx2v.models.runners.wan.config import find_torch_model_path
        from lightx2v.models.video_encoders.hf.wan.checkpoint import wan_vae_store_layout

        dit = Path(config.get("dit_original_ckpt") or config.get("transformer_model_path") or model)
        files = sorted(dit.glob("*.safetensors")) if dit.is_dir() else [dit]
        if not files:
            parser.error(f"No Wan DiT shards in {dit}")
        t5 = find_torch_model_path(config, "t5_original_ckpt", "models_t5_umt5-xxl-enc-bf16.pth")
        vae = find_torch_model_path(config, "vae_path", config.get("vae_name", "Wan2.1_VAE.pth"))
        try:
            serve(name, [*files, t5, vae], torch.bfloat16, layouts={Path(vae): wan_vae_store_layout()})
        except KeyboardInterrupt:
            pass
        return

    from lightx2v import LightX2VPipeline

    if args.mode == "baseline":
        config.pop("cpu_weight_store", None)
    else:
        config["cpu_weight_store"] = name
    init = time.perf_counter()
    with LightX2VPipeline(config) as pipeline:
        torch.cuda.synchronize()
        ready = time.perf_counter()
        video = pipeline.generate(seed=42, prompt="A cat walking in a garden", return_result_tensor=True)["video"]
        torch.cuda.synchronize()
        first_video = time.perf_counter()
    if not torch.isfinite(video).all():
        raise ValueError("Non-finite video output")
    print(
        json.dumps(
            {
                "mode": args.mode,
                "pid": os.getpid(),
                "init_s": round(ready - init, 3),
                "start_to_ready_s": round(ready - STARTED, 3),
                "start_to_first_video_s": round(first_video - STARTED, 3),
                "video_shape": list(video.shape),
                "video_dtype": str(video.dtype),
                "video_sha256": hashlib.sha256(video.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest(),
            }
        )
    )


if __name__ == "__main__":
    main()
