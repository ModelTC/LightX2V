"""Configuration compatibility and installation on actual Diffusers block types."""

from types import SimpleNamespace

import pytest
from diffusers.models.transformers.transformer_longcat_image import LongCatImageSingleTransformerBlock
from diffusers.models.transformers.transformer_qwenimage import QwenImageTransformerBlock
from diffusers.models.transformers.transformer_z_image import ZImageTransformerBlock

from lightx2v_train.plugins import load_plugins
from lightx2v_train.runtime.ops.fusion import dispatch
from lightx2v_train.runtime.ops.fusion.config import resolve_features


def cfg(model, **ops):
    return {"model": {"name": model}, "runtime": {"ops": ops}, "training": {"train_type": "lora"}}


@pytest.mark.parametrize(
    "model,backend,option,value,expected",
    [
        ("qwen_image", "mlu", "mlu_fusions", ["complex_rope"], {"complex_rope"}),
        ("longcat_image", "mlu", "mlu_fusions", ["adaptive_layer_norm"], {"adaptive_layer_norm"}),
        ("z_image", "mlu", "mlu_fusions", ["rms_norm"], {"rms_norm"}),
        ("qwen_image", "metax", "qwen_image_fusions", ["joint_rope"], {"joint_rope"}),
        ("longcat_image", "metax", "longcat_image_fusions", ["shared_qkv_input"], {"shared_qkv_input"}),
        ("z_image", "metax", "z_image_fused_qk_rope", True, {"qk_rope"}),
    ],
)
def test_active_section_overrides_legacy(model, backend, option, value, expected):
    other = "mlu" if backend == "metax" else "metax"
    config = cfg(model, **{option: value, "fusion": {other: ["ignored_on_this_device"]}})
    assert resolve_features(config, backend, model) == expected
    config["runtime"]["ops"]["fusion"][backend] = []
    assert not resolve_features(config, backend, model)
    config["runtime"]["ops"]["fusion"][backend] = list(expected)
    assert resolve_features(config, backend, model) == expected


def test_legacy_full_sft_defaults_and_foreign_features():
    for model, default in [("qwen_image", set()), ("longcat_image", {"joint_rope"})]:
        config = cfg(model, **{model + "_fusions": ["joint_rope"]})
        config["training"]["train_type"] = "full"
        assert resolve_features(config, "metax", model) == default
        config["runtime"]["ops"]["enable_full_sft_fusions"] = True
        assert resolve_features(config, "metax", model) == {"joint_rope"}
    with pytest.raises(ValueError, match=r"fusion.mlu.*qwen_image"):
        resolve_features(cfg("qwen_image", fusion={"mlu": ["shared_qkv_input"]}), "mlu", "qwen_image")
    with pytest.raises(ValueError, match="boolean"):
        resolve_features(cfg("z_image", z_image_fused_qk_rope="false"), "metax", "z_image")


@pytest.mark.parametrize(
    "model,feature",
    [
        ("qwen_image", "shared_qkv_input"),
        ("longcat_image", "joint_rope"),
        ("z_image", "qk_rope"),
    ],
)
def test_metax_installs_processor_on_real_block(monkeypatch, model, feature):
    monkeypatch.setattr(dispatch, "get_backend", lambda: SimpleNamespace(name="metax_cuda"))
    if model == "qwen_image":
        block = QwenImageTransformerBlock(128, 2, 64)
        transformer = SimpleNamespace(transformer_blocks=[block])
        attn = block.attn
    elif model == "longcat_image":
        block = LongCatImageSingleTransformerBlock(128, 2, 64)
        transformer = SimpleNamespace(transformer_blocks=[], single_transformer_blocks=[block])
        attn = block.attn
    else:
        pytest.importorskip("lightx2v_train_plugin")
        block = ZImageTransformerBlock(0, 128, 2, 2, 1e-5, True)
        transformer = SimpleNamespace(noise_refiner=[], context_refiner=[], layers=[block])
        attn = block.attention
    dispatch.apply_training_fusions(transformer, cfg(model, fusion={"metax": [feature]}))
    installed = attn.processor
    namespace = "lightx2v_train_plugin.z_image.ops.fusion.metax" if model == "z_image" else "lightx2v_train.runtime.ops.fusion.metax.models." + model
    assert installed.__class__.__module__ == namespace
    dispatch.apply_training_fusions(transformer, cfg(model, fusion={"metax": [feature]}))
    assert attn.processor is installed


def test_flux2_text_rms_norm_fix_preserves_attention_processors():
    import torch
    from diffusers.models.transformers.transformer_flux2 import Flux2SingleTransformerBlock, Flux2TransformerBlock

    from lightx2v_train.model_zoo.flux2.training_fusions import configure_training_fusions

    block = Flux2TransformerBlock(128, 2, 64)
    single = Flux2SingleTransformerBlock(128, 2, 64)
    transformer = SimpleNamespace(transformer_blocks=[block], single_transformer_blocks=[single])
    processors = block.attn.processor, single.attn.processor
    norms = block.attn.norm_added_q, block.attn.norm_added_k
    x = torch.linspace(0.1, 1.0, 64).reshape(1, 1, 1, 64)
    expected = [norm(x) for norm in norms]

    configure_training_fusions(transformer, ["text_rms_norm_fp32_grad"], deterministic=False)

    assert block.attn.processor is processors[0]
    assert single.attn.processor is processors[1]
    for norm, output in zip(norms, expected, strict=True):
        assert norm.forward.__module__.endswith("metax.rms_norm_weight_grad")
        torch.testing.assert_close(norm(x), output)


def test_qwen_determinism_independent_of_fusions(monkeypatch):
    monkeypatch.setattr(dispatch, "get_backend", lambda: SimpleNamespace(name="metax_cuda"))
    block = QwenImageTransformerBlock(128, 2, 64)
    transformer = SimpleNamespace(transformer_blocks=[block])
    dispatch.apply_training_fusions(transformer, cfg("qwen_image", fusion={"metax": []}, attention={"deterministic": True}))
    assert block.attn.processor.deterministic


@pytest.mark.parametrize("with_text", [False, True])
def test_longcat_trainable_norm_fallback(monkeypatch, with_text):
    import torch

    from lightx2v_train.runtime.ops.fusion.metax import trainable_norm_rope
    from lightx2v_train.runtime.ops.fusion.metax.models.longcat_image import _normalize_and_rotate

    monkeypatch.setattr(trainable_norm_rope, "trainable_norm_rope", lambda *args: None)
    attn = SimpleNamespace(
        norm_q=lambda x: 2 * x,
        norm_k=lambda x: 3 * x,
        norm_added_q=lambda x: 4 * x,
        norm_added_k=lambda x: 5 * x,
    )
    image = torch.ones(1, 2, 1, 4)
    text = torch.ones(1, 1, 1, 4) if with_text else None
    q, k = _normalize_and_rotate(attn, image, image, text, text, None, {"trainable_norm_rope"})
    expected_q = torch.cat([4 * text, 2 * image], dim=1) if with_text else 2 * image
    expected_k = torch.cat([5 * text, 3 * image], dim=1) if with_text else 3 * image
    torch.testing.assert_close(q, expected_q)
    torch.testing.assert_close(k, expected_k)


@pytest.mark.parametrize("backend,model", [("nvidia", "qwen_image"), ("cambricon_mlu", "qwen_image_edit"), ("metax_cuda", "qwen_image")])
def test_no_fusion_imports_for_inactive_dispatch(monkeypatch, backend, model):
    monkeypatch.setattr(dispatch, "get_backend", lambda: SimpleNamespace(name=backend))
    monkeypatch.setattr(dispatch, "import_module", lambda *args: pytest.fail(f"unexpected import {args}"))
    dispatch.apply_training_fusions(None, cfg(model, fusion={"metax": [], "mlu": ["complex_rope"]}))


def test_z_image_plugin_aliases_register_once():
    from lightx2v_train.utils.registry import MODEL_REGISTER, SAMPLE_PROCESSOR_REGISTER

    pytest.importorskip("lightx2v_train_plugin")
    load_plugins(["lightx2v_train_plugin.z_image", "lightx2v_train.model_zoo.z_image"])
    assert MODEL_REGISTER["z_image"].__module__ == "lightx2v_train_plugin.z_image.model"
    assert SAMPLE_PROCESSOR_REGISTER["z_image"].__module__ == "lightx2v_train_plugin.z_image.data_process"


@pytest.mark.parametrize(
    "model,features",
    [
        ("qwen_image", ["trainable_scale_shift"]),
        ("longcat_image", ["text_rms_norm_fp32_grad", "trainable_norm_rope", "single_shared_projection_input"]),
    ],
)
def test_metax_full_training_options(monkeypatch, model, features):
    from diffusers.models.transformers.transformer_longcat_image import LongCatImageTransformerBlock

    config = cfg(model, **{model + "_fusions": features, "enable_full_sft_fusions": True})
    with pytest.raises(ValueError, match=model):
        resolve_features(config, "metax", model)
    config["training"]["train_type"] = "full"
    assert resolve_features(config, "metax", model) == set(features)
    monkeypatch.setattr(dispatch, "get_backend", lambda: SimpleNamespace(name="metax_cuda"))
    if model == "qwen_image":
        block = QwenImageTransformerBlock(128, 2, 64)
        dispatch.apply_training_fusions(SimpleNamespace(transformer_blocks=[block]), config)
        assert block._modulate.__func__.__name__ == "modulate_with_trainable_affine"
    else:
        block = LongCatImageTransformerBlock(128, 2, 64)
        single = LongCatImageSingleTransformerBlock(128, 2, 64)
        dispatch.apply_training_fusions(SimpleNamespace(transformer_blocks=[block], single_transformer_blocks=[single]), config)
        assert block.attn.processor.fusions == set(features)
        assert block.attn.norm_added_q.forward.__module__.endswith("metax.rms_norm_weight_grad")
        assert "forward" in vars(single)
        assert single.proj_mlp.forward.__module__.endswith("metax.models.shared_projection_input")


def test_old_z_image_plugin_preserves_preprocessing():
    from PIL import Image

    pytest.importorskip("lightx2v_train_plugin")
    from lightx2v_train_plugin.z_image.data_process import ZImageDataProcessor

    config = cfg("z_image")
    config["plugins"] = ["lightx2v_train_plugin.z_image"]
    config["data"] = {"processor": {"target_area": None}, "train": {"target_area": 32 * 32}}
    processor = ZImageDataProcessor(config)
    sample = processor({"inputs": {"target_image": Image.new("L", (48, 48))}, "meta": {}})
    assert sample["inputs"]["target_pixel_values"].shape == (3, 32, 32)
    assert sample["meta"] == {"target_height": 32, "target_width": 32}

    config["plugins"] = ["lightx2v_train.model_zoo.z_image"]
    config["data"]["processor"] = {"size_multiple": 8}
    processor = ZImageDataProcessor(config)
    sample = processor({"inputs": {"target_image": Image.new("RGB", (48, 48))}, "meta": {}})
    assert processor.size_multiple == 8
    assert sample["inputs"]["target_pixel_values"].shape == (3, 32, 32)
    assert sample["meta"] == {}
