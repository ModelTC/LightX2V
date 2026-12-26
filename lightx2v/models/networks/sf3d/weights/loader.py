from pathlib import Path

import torch
from omegaconf import OmegaConf

from lightx2v.common.checkpoint.weights import load_weights

from .operators import bind_modules
from .system import SF3D
from .vision import TensorWeights


def load_sf3d(config, device):
    root = Path(config["model_path"])
    cfg = OmegaConf.load(root / "config.yaml")
    cfg.pop("global_estimator_cls", None)
    cfg.pop("global_estimator", None)
    # Match the released components without importing code named by the checkpoint.
    components = {
        "camera_embedder": "camera.LinearCameraEmbedder",
        "image_tokenizer": "tokenizers.image.DINOV2SingleImageTokenizer",
        "tokenizer": "tokenizers.triplane.TriplaneLearnablePositionalEmbedding",
        "backbone": "transformers.backbone.TwoStreamInterleaveTransformer",
        "post_processor": "network.PixelShuffleUpsampleNetwork",
        "decoder": "network.MaterialMLP",
        "image_estimator": "image_estimator.clip_based_estimator.ClipBasedHeadEstimator",
    }
    for name, component in components.items():
        if cfg.pop(name + "_cls") != "sf3d.models." + component:
            raise ValueError(f"Expected SF3D {component} for {name}")
    cfg.tets_path = config.get("tets_path", str(root / "assets/160_tets.npz"))
    model = SF3D(cfg).eval()
    tensors = load_weights(root / "model.safetensors")
    dino = {k.removeprefix("image_tokenizer.model."): v.to(device=device, dtype=torch.bfloat16) for k, v in tensors.items() if k.startswith("image_tokenizer.model.")}
    # OpenCLIP stores MultiheadAttention's packed projection as in_proj_weight/bias.
    clip = {
        k.removeprefix("image_estimator.model.visual.").replace(".in_proj_", ".in_proj."): v.to(device=device, dtype=torch.bfloat16)
        for k, v in tensors.items()
        if k.startswith("image_estimator.model.visual.")
    }
    clip["projection.weight"] = clip.pop("proj").T
    # The text tower and illumination estimator are unused by textured mesh generation.
    excluded = ("image_tokenizer.model.", "image_estimator.model.", "global_estimator.")
    model.load_state_dict({k: v for k, v in tensors.items() if not k.startswith(excluded)}, strict=True)
    del tensors
    model = model.float().to(device)
    # Keep the field decoder and all geometry buffers in FP32. Cast neural
    # features too, so positional tokens cannot promote BF16 residual streams.
    for name in ("camera_embedder", "image_tokenizer", "tokenizer", "backbone", "post_processor", "image_estimator"):
        module = getattr(model, name).bfloat16()
        for child in module.modules():
            if isinstance(child, (torch.nn.LayerNorm, torch.nn.GroupNorm)):
                child.float()
    bind_modules(model)
    model.requires_grad_(False)
    model.image_tokenizer.weights = TensorWeights(dino)
    model.image_tokenizer.weights.rgb_stats = (
        torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(1, 1, 3, 1, 1),
        torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).view(1, 1, 3, 1, 1),
    )
    model.image_estimator.visual_weights = TensorWeights(clip)
    return model
