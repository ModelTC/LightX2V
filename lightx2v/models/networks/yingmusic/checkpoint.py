"""Require every released tensor; no permissive partial weight loading."""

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
