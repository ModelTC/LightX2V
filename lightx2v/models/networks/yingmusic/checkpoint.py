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


def merge_adapter(states, checkpoint, adapter_path, strength):
    """Merge one LightMusic export on CPU before QKV splitting and TP sharding."""
    payload = torch.load(adapter_path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or not {"metadata", "adapter", "step"} <= payload.keys():
        raise ValueError("Expected a LightMusic YingMusic adapter.pt export")
    meta, weights, step = payload["metadata"], payload["adapter"], payload["step"]
    if not isinstance(meta, dict) or meta.get("format") != "yingmusic-lora-v1" or not {"base_sha256", "rank", "alpha", "targets"} <= meta.keys():
        raise ValueError("Expected yingmusic-lora-v1 metadata")
    if type(step) is not int or step < 0 or not isinstance(weights, dict):
        raise ValueError("Invalid YingMusic LoRA step or weights")

    digest = hashlib.sha256()
    with open(checkpoint, "rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    base_sha = digest.hexdigest()
    if base_sha != meta["base_sha256"]:
        raise ValueError("YingMusic LoRA base checkpoint SHA-256 mismatch")

    rank, alpha = meta["rank"], meta["alpha"]
    if type(rank) is not int or rank <= 0 or type(alpha) not in (int, float) or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("Invalid YingMusic LoRA rank or alpha")
    cfm = states["cfm"]
    targets = {"cfm." + key.removesuffix(".weight"): key for key in cfm if key.endswith((".attention.wqkv.weight", ".attention.wo.weight"))}
    expected = {name + suffix for name in targets for suffix in (".lora_A", ".lora_B")}
    if len(meta["targets"]) != len(targets) or set(meta["targets"]) != targets.keys() or set(weights) != expected:
        raise ValueError("YingMusic LoRA targets do not match the base DiT")

    scale = strength * alpha / rank
    for name, key in targets.items():
        weight = cfm[key]
        a, b = weights[name + ".lora_A"], weights[name + ".lora_B"]
        if not torch.is_tensor(a) or not torch.is_tensor(b) or rank > min(weight.shape):
            raise ValueError(f"Invalid LoRA tensors or rank for {name}")
        if a.shape != (rank, weight.size(1)) or b.shape != (weight.size(0), rank) or a.dtype != weight.dtype or b.dtype != weight.dtype:
            raise ValueError(f"Incompatible LoRA tensors for {name}")
        if not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise ValueError(f"Non-finite LoRA tensors for {name}")
        if scale != 0:
            merged = torch.addmm(weight, b, a, alpha=scale)
            if not torch.isfinite(merged).all():
                raise ValueError(f"Non-finite merged weight for {name}")
            cfm[key] = merged
    return {"step": step, "rank": rank, "alpha": alpha, "strength": strength, "base_sha256": base_sha}
