import types

import pytest
import torch
from safetensors.torch import save_file

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="LightX2V CUDA platform tests require a CUDA GPU")


def _tiny_qwen_config(**overrides):
    config = {
        "model_cls": "qwen_image",
        "task": "t2i",
        "in_channels": 16,
        "num_layers": 2,
        "num_attention_heads": 4,
        "attention_head_dim": 32,
        "attn_type": "torch_sdpa",
        "rope_type": "torch_complex_rope",
        "rms_norm_type": "fp32_variance",
        "layer_norm_type": "torch",
        "modulate_type": "torch",
        "cpu_offload": False,
        "offload_granularity": "block",
        "dit_quantized": True,
        "dit_quant_scheme": "fp8-triton",
    }
    config.update(overrides)
    return config


def _attach_dummy_scheduler(model, *, seq_img=8, seq_txt=6, hidden_dim=128, head_dim=32, device="cuda"):
    freqs_img = torch.polar(
        torch.ones((seq_img, head_dim // 2), device=device, dtype=torch.float32),
        torch.linspace(0.0, 0.5, seq_img * (head_dim // 2), device=device, dtype=torch.float32).reshape(seq_img, head_dim // 2),
    )
    freqs_txt = torch.polar(
        torch.ones((seq_txt, head_dim // 2), device=device, dtype=torch.float32),
        torch.linspace(0.0, 0.25, seq_txt * (head_dim // 2), device=device, dtype=torch.float32).reshape(seq_txt, head_dim // 2),
    )
    scheduler = types.SimpleNamespace(
        infer_condition=True,
        rope_request_id=0,
        timesteps_proj=torch.randn(1, 64, device=device, dtype=torch.bfloat16),
        image_rotary_emb=(freqs_img, freqs_txt),
        negative_image_rotary_emb=(freqs_img, freqs_txt),
        modulate_index=None,
        step_index=0,
        infer_steps=1,
        sample_guide_scale=1.0,
        latents=None,
        noise_pred=None,
    )
    model.set_scheduler(scheduler)
    return scheduler


def _quantize_fp8_per_channel(weight_bf16):
    w_f32 = weight_bf16.float()
    scale = (w_f32.abs().amax(dim=1, keepdim=True).clamp_min(1e-6) / 448.0).to(torch.float32)
    q = (w_f32 / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q, scale


def _quantize_fp8_per_tensor_scalar(weight_bf16):
    w_f32 = weight_bf16.float()
    scale = (w_f32.abs().amax().clamp_min(1e-6) / 448.0).to(torch.bfloat16)
    q = (w_f32 / scale.float()).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q, scale


def _build_reference_bf16_state_dict(num_layers=2, in_channels=16, txt_dim=96, hidden_dim=128, time_proj_dim=64, head_dim=32, mlp_dim=256, seed=1439):
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def rand_w(out_f, in_f):
        return (torch.randn(out_f, in_f, generator=gen, dtype=torch.float32) * 0.05).to(torch.bfloat16)

    def rand_b(out_f):
        return (torch.randn(out_f, generator=gen, dtype=torch.float32) * 0.02).to(torch.bfloat16)

    def rand_norm(dim):
        return (1.0 + torch.randn(dim, generator=gen, dtype=torch.float32) * 0.05).to(torch.bfloat16)

    sd = {
        "img_in.weight": rand_w(hidden_dim, in_channels),
        "img_in.bias": rand_b(hidden_dim),
        "txt_in.weight": rand_w(hidden_dim, txt_dim),
        "txt_in.bias": rand_b(hidden_dim),
        "txt_norm.weight": rand_norm(txt_dim),
        "time_text_embed.timestep_embedder.linear_1.weight": rand_w(hidden_dim, time_proj_dim),
        "time_text_embed.timestep_embedder.linear_1.bias": rand_b(hidden_dim),
        "time_text_embed.timestep_embedder.linear_2.weight": rand_w(hidden_dim, hidden_dim),
        "time_text_embed.timestep_embedder.linear_2.bias": rand_b(hidden_dim),
        "norm_out.linear.weight": rand_w(hidden_dim * 2, hidden_dim),
        "norm_out.linear.bias": rand_b(hidden_dim * 2),
        "proj_out.weight": rand_w(in_channels, hidden_dim),
        "proj_out.bias": rand_b(in_channels),
    }
    for i in range(num_layers):
        p = f"transformer_blocks.{i}"
        sd[f"{p}.img_mod.1.weight"] = rand_w(hidden_dim * 6, hidden_dim)
        sd[f"{p}.img_mod.1.bias"] = rand_b(hidden_dim * 6)
        sd[f"{p}.txt_mod.1.weight"] = rand_w(hidden_dim * 6, hidden_dim)
        sd[f"{p}.txt_mod.1.bias"] = rand_b(hidden_dim * 6)
        for proj in ("to_q", "to_k", "to_v", "add_q_proj", "add_k_proj", "add_v_proj", "to_out.0", "to_add_out"):
            sd[f"{p}.attn.{proj}.weight"] = rand_w(hidden_dim, hidden_dim)
            sd[f"{p}.attn.{proj}.bias"] = rand_b(hidden_dim)
        for norm in ("norm_q", "norm_k", "norm_added_q", "norm_added_k"):
            sd[f"{p}.attn.{norm}.weight"] = rand_norm(head_dim)
        sd[f"{p}.img_mlp.net.0.proj.weight"] = rand_w(mlp_dim, hidden_dim)
        sd[f"{p}.img_mlp.net.0.proj.bias"] = rand_b(mlp_dim)
        sd[f"{p}.img_mlp.net.2.weight"] = rand_w(hidden_dim, mlp_dim)
        sd[f"{p}.img_mlp.net.2.bias"] = rand_b(hidden_dim)
        sd[f"{p}.txt_mlp.net.0.proj.weight"] = rand_w(mlp_dim, hidden_dim)
        sd[f"{p}.txt_mlp.net.0.proj.bias"] = rand_b(mlp_dim)
        sd[f"{p}.txt_mlp.net.2.weight"] = rand_w(hidden_dim, mlp_dim)
        sd[f"{p}.txt_mlp.net.2.bias"] = rand_b(hidden_dim)
    return sd


def _run_forward(model, latents, prompt_embeds):
    with torch.no_grad():
        return model._infer_cond_uncond(latents, prompt_embeds, infer_condition=True)


@pytest.mark.parametrize("scale_layout", ["native_per_channel", "comfy_scalar_scale_weight"])
def test_qwen_image_scaled_fp8_pre_and_post_weights(tmp_path, scale_layout):
    from lightx2v.common.ops.mm.mm_weight import MMWeightWfp8channelAfp8channeldynamic
    from lightx2v.models.networks.qwen_image.model import QwenImageTransformerModel

    ref_sd = _build_reference_bf16_state_dict()
    ref_ckpt = tmp_path / "ref_bf16.safetensors"
    save_file(ref_sd, str(ref_ckpt))

    fp8_sd = {}
    if scale_layout == "comfy_scalar_scale_weight":
        fp8_sd["scaled_fp8"] = torch.zeros(2, dtype=torch.float8_e4m3fn)
    for k, v in ref_sd.items():
        if v.ndim == 2 and k.endswith(".weight"):
            if scale_layout == "native_per_channel":
                q, s = _quantize_fp8_per_channel(v)
                fp8_sd[k] = q
                fp8_sd[f"{k.removesuffix('.weight')}.weight_scale"] = s
            else:
                q, s = _quantize_fp8_per_tensor_scalar(v)
                fp8_sd[k] = q
                fp8_sd[f"{k.removesuffix('.weight')}.scale_weight"] = s
        else:
            fp8_sd[k] = v
    fp8_ckpt = tmp_path / f"scaled_{scale_layout}.safetensors"
    save_file(fp8_sd, str(fp8_ckpt))

    ref_cfg = _tiny_qwen_config(dit_quantized=False, dit_quant_scheme="Default", dit_original_ckpt=str(ref_ckpt))
    fp8_cfg = _tiny_qwen_config(dit_quantized=True, dit_quant_scheme="fp8-triton", dit_quantized_ckpt=str(fp8_ckpt))

    ref_model = QwenImageTransformerModel(str(ref_ckpt), ref_cfg, device=torch.device("cuda"))
    fp8_model = QwenImageTransformerModel(str(fp8_ckpt), fp8_cfg, device=torch.device("cuda"))

    for mod_name in ("img_in", "txt_in", "time_text_embed_timestep_embedder_linear_1", "time_text_embed_timestep_embedder_linear_2"):
        assert isinstance(getattr(fp8_model.pre_weight, mod_name), MMWeightWfp8channelAfp8channeldynamic)
    for mod_name in ("norm_out_linear", "proj_out_linear"):
        assert isinstance(getattr(fp8_model.post_weight, mod_name), MMWeightWfp8channelAfp8channeldynamic)

    sched_ref = _attach_dummy_scheduler(ref_model)
    sched_fp8 = _attach_dummy_scheduler(fp8_model)
    sched_fp8.timesteps_proj = sched_ref.timesteps_proj.clone()

    torch.manual_seed(7)
    latents = torch.randn(1, 8, 16, device="cuda", dtype=torch.bfloat16)
    prompt_embeds = torch.randn(1, 6, 96, device="cuda", dtype=torch.bfloat16)

    out_ref = _run_forward(ref_model, latents, prompt_embeds)
    out_fp8 = _run_forward(fp8_model, latents, prompt_embeds)
    assert torch.isfinite(out_fp8).all()
    cos = torch.nn.functional.cosine_similarity(out_ref.float().flatten(), out_fp8.float().flatten(), dim=0).item()
    assert cos > 0.99, f"Expected high cosine similarity vs BF16 reference, got {cos}"


def test_qwen_image_unscaled_fp8_prefixed_checkpoint(tmp_path):
    from lightx2v.common.ops.mm.mm_weight import MMWeight, MMWeightWfp8channelAfp8channeldynamic
    from lightx2v.models.networks.qwen_image.model import QwenImageTransformerModel

    ref_sd = _build_reference_bf16_state_dict()
    unscaled_sd = {f"model.diffusion_model.{k}": v.to(torch.float8_e4m3fn) for k, v in ref_sd.items()}
    unscaled_ckpt = tmp_path / "unscaled_fp8.safetensors"
    save_file(unscaled_sd, str(unscaled_ckpt))

    # Build exact dequantized BF16 reference matching unit-scale F8_E4M3 values
    dequant_sd = {k: v.to(torch.float8_e4m3fn).to(torch.bfloat16) for k, v in ref_sd.items()}
    dequant_ckpt = tmp_path / "dequant_bf16.safetensors"
    save_file(dequant_sd, str(dequant_ckpt))

    ref_cfg = _tiny_qwen_config(dit_quantized=False, dit_quant_scheme="Default", dit_original_ckpt=str(dequant_ckpt))
    fp8_cfg = _tiny_qwen_config(
        dit_quantized=True,
        dit_quant_scheme="fp8-triton",
        dit_quantized_ckpt=str(unscaled_ckpt),
        cpu_offload=True,
        offload_granularity="block",
    )
    unquant_fp8_cfg = _tiny_qwen_config(
        dit_quantized=False,
        dit_quant_scheme="Default",
        dit_original_ckpt=str(unscaled_ckpt),
    )

    ref_model = QwenImageTransformerModel(str(dequant_ckpt), ref_cfg, device=torch.device("cuda"))
    fp8_model = QwenImageTransformerModel(str(unscaled_ckpt), fp8_cfg, device=torch.device("cpu"))
    unquant_model = QwenImageTransformerModel(str(unscaled_ckpt), unquant_fp8_cfg, device=torch.device("cuda"))

    assert isinstance(fp8_model.pre_weight.img_in, MMWeightWfp8channelAfp8channeldynamic)
    assert isinstance(fp8_model.post_weight.proj_out_linear, MMWeightWfp8channelAfp8channeldynamic)
    assert isinstance(unquant_model.pre_weight.img_in, MMWeight)
    assert fp8_model.pre_weight.txt_norm.pin_weight.dtype == torch.bfloat16

    sched_ref = _attach_dummy_scheduler(ref_model)
    sched_fp8 = _attach_dummy_scheduler(fp8_model)
    sched_unq = _attach_dummy_scheduler(unquant_model)
    sched_fp8.timesteps_proj = sched_ref.timesteps_proj.clone()
    sched_unq.timesteps_proj = sched_ref.timesteps_proj.clone()

    torch.manual_seed(11)
    latents = torch.randn(1, 8, 16, device="cuda", dtype=torch.bfloat16)
    prompt_embeds = torch.randn(1, 6, 96, device="cuda", dtype=torch.bfloat16)

    out_ref = _run_forward(ref_model, latents, prompt_embeds)
    out_unq = _run_forward(unquant_model, latents, prompt_embeds)
    assert torch.equal(out_ref, out_unq)

    fp8_model.pre_weight.to_cuda()
    fp8_model.post_weight.to_cuda()
    out_fp8 = _run_forward(fp8_model, latents, prompt_embeds)
    fp8_model.pre_weight.to_cpu()
    fp8_model.post_weight.to_cpu()
    assert torch.isfinite(out_fp8).all()
    cos = torch.nn.functional.cosine_similarity(out_ref.float().flatten(), out_fp8.float().flatten(), dim=0).item()
    assert cos > 0.995, f"Expected high cosine similarity on unscaled FP8 checkpoint, got {cos}"


def test_qwen_image_fp8mixed_per_layer_dispatch_with_block_offload(tmp_path):
    from lightx2v.common.ops.mm.mm_weight import MMWeight, MMWeightWfp8channelAfp8channeldynamic
    from lightx2v.models.networks.qwen_image.model import QwenImageTransformerModel

    ref_sd = _build_reference_bf16_state_dict()
    ref_ckpt = tmp_path / "ref_bf16.safetensors"
    save_file(ref_sd, str(ref_ckpt))

    # fp8mixed layout: non-block pre/post linears AND block img_mod.1 stay BF16 without scale keys,
    # while remaining transformer_blocks.* linears are quantized FP8 with scalar [1] weight_scale.
    mixed_sd = {}
    for k, v in ref_sd.items():
        is_block_quant = k.startswith("transformer_blocks.") and v.ndim == 2 and k.endswith(".weight") and ".img_mod.1." not in k
        if is_block_quant:
            q, s = _quantize_fp8_per_tensor_scalar(v)
            mixed_sd[k] = q
            mixed_sd[f"{k.removesuffix('.weight')}.weight_scale"] = s.float().reshape(1)
        else:
            mixed_sd[k] = v
    mixed_ckpt = tmp_path / "fp8mixed.safetensors"
    save_file(mixed_sd, str(mixed_ckpt))

    ref_cfg = _tiny_qwen_config(dit_quantized=False, dit_quant_scheme="Default", dit_original_ckpt=str(ref_ckpt))
    mixed_cfg = _tiny_qwen_config(
        dit_quantized=True,
        dit_quant_scheme="fp8-triton",
        dit_quantized_ckpt=str(mixed_ckpt),
        cpu_offload=True,
        offload_granularity="block",
    )

    ref_model = QwenImageTransformerModel(str(ref_ckpt), ref_cfg, device=torch.device("cuda"))
    mixed_model = QwenImageTransformerModel(str(mixed_ckpt), mixed_cfg, device=torch.device("cpu"))

    for mod_name in ("img_in", "txt_in", "time_text_embed_timestep_embedder_linear_1", "time_text_embed_timestep_embedder_linear_2"):
        assert isinstance(getattr(mixed_model.pre_weight, mod_name), MMWeight)
    for mod_name in ("norm_out_linear", "proj_out_linear"):
        assert isinstance(getattr(mixed_model.post_weight, mod_name), MMWeight)
    block0 = mixed_model.transformer_weights.blocks[0]
    assert isinstance(block0.compute_phases[0].img_mod, MMWeight)
    assert isinstance(block0.compute_phases[0].to_q, MMWeightWfp8channelAfp8channeldynamic)
    assert isinstance(block0.compute_phases[1].txt_mod, MMWeightWfp8channelAfp8channeldynamic)

    sched_ref = _attach_dummy_scheduler(ref_model)
    sched_mix = _attach_dummy_scheduler(mixed_model)
    sched_mix.timesteps_proj = sched_ref.timesteps_proj.clone()

    torch.manual_seed(19)
    latents = torch.randn(1, 8, 16, device="cuda", dtype=torch.bfloat16)
    prompt_embeds = torch.randn(1, 6, 96, device="cuda", dtype=torch.bfloat16)

    out_ref = _run_forward(ref_model, latents, prompt_embeds)
    mixed_model.pre_weight.to_cuda()
    mixed_model.post_weight.to_cuda()
    out_mix = _run_forward(mixed_model, latents, prompt_embeds)
    mixed_model.pre_weight.to_cpu()
    mixed_model.post_weight.to_cpu()
    assert torch.isfinite(out_mix).all()
    cos = torch.nn.functional.cosine_similarity(out_ref.float().flatten(), out_mix.float().flatten(), dim=0).item()
    assert cos > 0.995, f"Expected high cosine similarity on fp8mixed checkpoint, got {cos}"


def test_qwen_image_duplicate_normalized_key_raises():
    from lightx2v.models.networks.qwen_image.weights.quant_utils import normalize_qwen_checkpoint_weights

    dup = {
        "img_in.weight": torch.ones((4, 4), dtype=torch.bfloat16),
        "model.diffusion_model.img_in.weight": torch.ones((4, 4), dtype=torch.bfloat16),
    }
    with pytest.raises(ValueError, match="Duplicate Qwen-Image checkpoint key"):
        normalize_qwen_checkpoint_weights(
            dup,
            {"dit_quant_scheme": "fp8-triton"},
            quantized=True,
            infer_dtype=torch.bfloat16,
            sensitive_dtype=torch.bfloat16,
        )


def test_qwen_image_fp8_pertensor_missing_input_scale_raises():
    from lightx2v.models.networks.qwen_image.weights.quant_utils import normalize_qwen_checkpoint_weights

    missing_act_scale = {
        "img_in.weight": torch.ones((4, 4), dtype=torch.float8_e4m3fn),
        "img_in.weight_scale": torch.tensor([0.02], dtype=torch.float32),
    }
    with pytest.raises(ValueError, match="fp8-pertensor requires calibrated 'img_in.input_scale'"):
        normalize_qwen_checkpoint_weights(
            missing_act_scale,
            {"dit_quant_scheme": "fp8-pertensor"},
            quantized=True,
            infer_dtype=torch.bfloat16,
            sensitive_dtype=torch.bfloat16,
        )
