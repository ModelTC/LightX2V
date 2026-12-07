import torch


def _x2v_prefix(target):
    if target.startswith("blocks."):
        index, projection = target[len("blocks.") :].split(".", 1)
        return f"transformer_blocks.{index}", projection
    if target.startswith("token_refiner.blocks."):
        index, projection = target[len("token_refiner.blocks.") :].split(".", 1)
        return f"token_refiner.refiner_blocks.{index}", projection
    raise ValueError(f"Unknown MiniMax-H3 adapter target: {target}")


def map_fused_projections(target, down, up):
    """Map fused adapter rows into the native H3 attention and SwiGLU layout."""
    prefix, projection = _x2v_prefix(target)
    if projection == "attn.qkv_proj":
        # Comfy and TaoMate expose the adapter output as three consecutive Q, K, V slices.
        for part, output in zip(("q", "k", "v"), up.chunk(3, dim=0)):
            yield f"{prefix}.attn.to_{part}", down, output
    elif projection == "attn.out_proj":
        yield f"{prefix}.attn.to_out.0", down, up
    elif projection == "mlp.fc1":
        gate, value = up.chunk(2, dim=0)
        yield f"{prefix}.ff.net.0.proj", down, torch.cat((value, gate), dim=0)
    elif projection == "mlp.fc2":
        yield f"{prefix}.ff.net.2", down, up
    else:
        raise ValueError(f"Unknown MiniMax-H3 adapter projection: {target}")
