"""Require every released tensor; no permissive partial weight loading."""

import hashlib
import math

import torch


def load_checkpoint(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)["net"]
    states = {group: {k.removeprefix("module."): v for k, v in values.items()} for group, values in payload.items()}
    expected = {"cfm": {}, "length_regulator": {}}

    def affine(group, name, output, inputs, bias=True):
        expected[group][name + ".weight"] = (output, inputs)
        if bias:
            expected[group][name + ".bias"] = (output,)

    for i in range(17):
        p = f"estimator.transformer.layers.{i}."
        for name, shape in [("attention.wqkv", (2304, 768)), ("attention.wo", (768, 768)), ("feed_forward.w1", (2048, 768)), ("feed_forward.w3", (2048, 768)), ("feed_forward.w2", (768, 2048))]:
            affine("cfm", p + name, *shape, bias=False)
        for name in ("attention_norm", "ffn_norm"):
            affine("cfm", p + name + ".project_layer", 1536, 768)
            expected["cfm"][p + name + ".norm.weight"] = (768,)
        if i > 8:
            affine("cfm", p + "skip_in_linear", 768, 1536)
    for name, shape in [
        ("transformer.norm.project_layer", (1536, 768)),
        ("cond_projection", (768, 768)),
        ("cond_x_merge_linear", (768, 1216)),
        ("t_embedder.mlp.0", (768, 256)),
        ("t_embedder.mlp.2", (768, 768)),
        ("final_mlp.0", (768, 768)),
        ("final_mlp.2", (128, 768)),
    ]:
        affine("cfm", "estimator." + name, *shape)
    expected["cfm"] |= {"estimator.transformer.norm.norm.weight": (768,), "estimator.t_embedder.freqs": (128,), "estimator.input_pos": (16384,)}
    lr = expected["length_regulator"]
    lr.update(f0_mask=(1, 768), residual_alpha=())
    for i in range(4):
        lr.update({f"model.{i * 3}.weight": (768, 768, 3), f"model.{i * 3}.bias": (768,), f"model.{i * 3 + 1}.weight": (768,), f"model.{i * 3 + 1}.bias": (768,)})
    lr.update({"model.12.weight": (768, 768, 1), "model.12.bias": (768,), "f0_embedding.weight": (256, 768)})
    for name, shape in [("content_in_proj", (768, 768)), ("f0_to_style_proj", (192, 768)), ("f02style_mlp.0", (192, 384)), ("f02style_mlp.2", (192, 192))]:
        affine("length_regulator", name, *shape)
    for group, shapes in expected.items():
        actual = states[group]
        if set(actual) != set(shapes):
            raise ValueError(f"{group}: missing={set(shapes) - set(actual)}, unexpected={set(actual) - set(shapes)}")
        for key, shape in shapes.items():
            value = actual[key]
            if tuple(value.shape) != shape or not torch.isfinite(value).all():
                raise ValueError(f"Invalid checkpoint tensor {group}.{key}: expected {shape}")
    return states


def _checkpoint_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def merge_adapter(states, checkpoint, adapter_path, strength):
    """Merge a LightMusic adapter on CPU before QKV splitting and TP sharding."""
    payload = torch.load(adapter_path, map_location="cpu", weights_only=True)
    meta = payload.get("metadata")
    if not isinstance(meta, dict) or meta.get("format") != "yingmusic-lora-v1":
        raise ValueError("Expected a LightMusic yingmusic-lora-v1 adapter.pt")
    if _checkpoint_sha256(checkpoint) != meta["base_sha256"]:
        raise ValueError("YingMusic LoRA base checkpoint SHA-256 mismatch")

    cfm = states["cfm"].copy()
    targets = {"cfm." + key.removesuffix(".weight"): key for key in cfm if key.endswith((".attention.wqkv.weight", ".attention.wo.weight"))}
    weights = payload["adapter"]
    expected = {name + suffix for name in targets for suffix in (".lora_A", ".lora_B")}
    if sorted(meta["targets"]) != sorted(targets) or set(weights) != expected:
        raise ValueError("YingMusic LoRA targets do not match the base DiT")

    step, rank, alpha = payload.get("step"), meta.get("rank"), meta.get("alpha")
    max_rank = min(dim for key in targets.values() for dim in cfm[key].shape)
    valid_integers = all(type(value) is int for value in (step, rank))
    valid_alpha = type(alpha) in (int, float) and 0 < alpha < math.inf
    if not valid_integers or not 0 < rank <= max_rank or not valid_alpha:
        raise ValueError("Invalid YingMusic LoRA step, rank or alpha")
    scale = strength * alpha / rank
    for name, key in targets.items():
        weight = cfm[key]
        a, b = weights[name + ".lora_A"], weights[name + ".lora_B"]
        out_features, in_features = weight.shape
        for tensor, shape in ((a, (rank, in_features)), (b, (out_features, rank))):
            if not torch.is_tensor(tensor) or tensor.shape != shape or tensor.dtype != weight.dtype or not torch.isfinite(tensor).all():
                raise ValueError(f"Invalid LoRA projection for {name}")
        if scale != 0:
            cfm[key] = torch.addmm(weight, b, a, alpha=scale)
            if not torch.isfinite(cfm[key]).all():
                raise ValueError(f"Non-finite merged weight for {name}")

    states["cfm"] = cfm
    return {"step": step, "rank": rank, "alpha": alpha, "strength": strength, "base_sha256": meta["base_sha256"]}
