"""Single-GPU HTTP adapter for the local UnifiedReward-Edit checkpoint."""

import argparse
import asyncio
import json
import logging
from pathlib import Path

from aiohttp import web

from lightx2v_rl.rewards.common import MAX_REQUEST_BYTES
from lightx2v_rl.rewards.unifiedreward_model import InvalidRequest, UnifiedRewardModel


def create_app(judge, *, device="cuda:0", served_model="UnifiedReward", max_model_len=65536):
    # Serializing model work prevents concurrent requests exhausting the GPU.
    # The event loop remains responsive to the reward pool's readiness probes.
    lock = asyncio.Lock()

    async def health(request):
        return web.json_response({"status": "ok", "model": served_model})

    async def completions(request):
        if request.content_type != "application/json":
            raise web.HTTPUnsupportedMediaType(text="Expected application/json")
        async with lock:
            try:
                payload = await request.json()
            except (ValueError, LookupError, RecursionError):
                return web.json_response({"error": {"message": "Invalid JSON"}}, status=400)
            try:
                result = await asyncio.to_thread(judge.complete, payload, device, served_model=served_model, max_model_len=max_model_len)
            except InvalidRequest as exc:
                return web.json_response({"error": {"message": str(exc)}}, status=400)
            except Exception:
                logging.exception("UnifiedReward generation failed")
                return web.json_response({"error": {"message": "UnifiedReward generation failed"}}, status=500)
        return web.json_response(result)

    app = web.Application(client_max_size=MAX_REQUEST_BYTES)
    app.router.add_get("/health", health)
    app.router.add_post("/v1/chat/completions", completions)
    return app


def _check_snapshot(root):
    manifest = root / "download-manifest.json"
    if not manifest.is_file():
        raise ValueError(f"UnifiedReward snapshot missing at {root}. Run download_qwen21_assets.py and link_reward_weights.py or set LIGHTX2V_UNIFIEDREWARD_MODEL.")
    data = json.loads(manifest.read_text())
    if not data.get("complete") or not data.get("files"):
        raise ValueError("Incomplete UnifiedReward snapshot")
    for item in data["files"]:
        path = root / item["rfilename"]
        if not path.is_file() or path.stat().st_size != item["size"]:
            raise ValueError(f"Missing or truncated model asset: {path}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--served-model-name", default="UnifiedReward")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8792)
    parser.add_argument("--max-model-len", type=int, default=65536)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85, help="PyTorch per-process CUDA allocation limit")
    parser.add_argument("--tensor-parallel-size", type=int, choices=(1,), default=1, help="Use one GPU per server. Scale with independent replicas.")
    args = parser.parse_args(argv)
    if args.max_model_len <= 0 or not 0 < args.gpu_memory_utilization <= 1 or not 0 < args.port <= 65535:
        parser.error("Invalid context limit, GPU memory fraction or port")
    return args


def main():
    import torch

    args = parse_args()
    _check_snapshot(args.model)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("UnifiedReward requires a visible CUDA device with native BF16 support")
    device = "cuda:0"
    torch.cuda.set_per_process_memory_fraction(args.gpu_memory_utilization, device)
    judge = UnifiedRewardModel(str(args.model))
    judge.model.to(device)
    app = create_app(judge, device=device, served_model=args.served_model_name, max_model_len=args.max_model_len)
    web.run_app(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
