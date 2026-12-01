"""Serve the audiovisual Thinker stage before allocating the GPUs to H3 rewriting."""

from contextlib import contextmanager
import json
from pathlib import Path

from .local_vllm import serve_replicas


MODEL_NAME = "h3-omni-captioner"


def omni_checkpoint(model):
    checkpoint = Path(model).expanduser()
    if checkpoint.is_dir():
        return checkpoint
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=model))


@contextmanager
def serve_omni(args, stage="omni"):
    if args.omni_base_url:
        yield [args.omni_base_url.rstrip("/")]
        return

    checkpoint = omni_checkpoint(args.omni_model)
    options = [
        "--max-model-len", "16384", "--gpu-memory-utilization", "0.90",
        "--limit-mm-per-prompt", json.dumps({"image": 1, "video": 1, "audio": 1}),
        "--mm-encoder-attn-backend", "TORCH_SDPA", "--enforce-eager",
    ]
    if args.omni_moe_backend != "auto":
        options.extend(["--moe-backend", args.omni_moe_backend])
    with serve_replicas(args, stage, checkpoint, MODEL_NAME, args.omni_concurrency, options) as servers:
        yield [url + "/v1" for _, url, _, _ in servers]
