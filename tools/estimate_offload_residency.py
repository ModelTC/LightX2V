"""Measure one DiT block and write a suggested resident count to a deployment config."""

import argparse
import json
import math
import os
import statistics
import tempfile
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace

from lightx2v.common.request import get_input_value
from lightx2v.models.runners.request_args import set_input_value

WARMUP = 3
REPEATS = 10


def estimate_resident_count(num_blocks, compute_ms, transfer_ms):
    if type(num_blocks) is not int or num_blocks <= 0:
        raise ValueError("num_blocks must be a positive integer")
    if not all(math.isfinite(value) and value > 0 for value in (compute_ms, transfer_ms)):
        raise ValueError("Block computation and transfer times must be finite and positive")
    if transfer_ms <= compute_ms:
        return 0
    return num_blocks - math.floor(num_blocks * compute_ms / transfer_ms)


def load_block(config, default_path, prefix, make_block, *, sensitive_layers=(), exclude_keys=()):
    """Load one CPU block and the same two device slots used by inference."""
    import torch

    from lightx2v.common.checkpoint.quantized import quantized_checkpoint_dtype
    from lightx2v.common.offload.block_loader import OffloadGroup, prepare_contiguous_group, validate_contiguous_config, validate_group_checkpoints
    from lightx2v.common.offload.event_manager import EventSlotWeightAsyncStreamManager
    from lightx2v.common.offload.safetensors_checkpoint import SafetensorsCheckpoint
    from lightx2v.utils.envs import GET_DTYPE, GET_SENSITIVE_DTYPE
    from lightx2v_platform.ops.offload import get_block_offload_backend
    from lightx2v_platform.ops.offload.weight_storage import TensorMetadata

    validate_contiguous_config(config)
    backend = get_block_offload_backend(required=False)
    if backend is not None:
        backend.prepare()
    checkpoint_key = "dit_quantized_ckpt" if config.get("dit_quantized", False) else "dit_original_ckpt"
    checkpoint = SafetensorsCheckpoint(config.get(checkpoint_key) or default_path)
    names = [name for name in checkpoint.weight_map if name.startswith(prefix) and not any(key in name for key in exclude_keys)]
    if not names:
        raise ValueError(f"Checkpoint contains no {prefix} weights")
    weights = checkpoint.load_tensors(names)
    contiguous = config.get("cpu_offload_block_contiguous", False)
    validate_weights = backend is not None and backend.validate_checkpoint
    if contiguous or validate_weights:
        metadata = {name: TensorMetadata(value.shape, value.dtype) for name, value in weights.items()}

    scheme = config.get("dit_quant_scheme", "Default")
    infer_dtype, sensitive_dtype = GET_DTYPE(), GET_SENSITIVE_DTYPE()
    for name, value in weights.items():
        dtype = quantized_checkpoint_dtype(name, value.dtype, infer_dtype, sensitive_dtype, sensitive_layers, scheme=scheme)
        weights[name] = value.to(dtype)

    block = make_block()
    blocks = [block]
    manager = EventSlotWeightAsyncStreamManager("block")
    slots = [make_block(create_cuda_buffer=True) for _ in range(manager.slot_count)]
    group = OffloadGroup(blocks, slots, (prefix,))
    if contiguous:
        prepare_contiguous_group(group, weights, metadata)
    elif validate_weights:
        validate_group_checkpoints(group, metadata)

    # Device slots bind their buffers before the CPU loader consumes the weights.
    for slot in slots:
        slot.load(weights)
    block.load(weights)
    if contiguous:
        manager.init_contiguous_group(group)
        block_bytes = block.block_buffer.layout.nbytes
    else:
        manager.init_cuda_buffer(slots)
        block_bytes = sum(value.nbytes for value in block.state_dict().values() if isinstance(value, torch.Tensor))
    return blocks, manager, block_bytes


def build_wan_case(config, image_path=None):
    """Load only blocks.0 and use the production operators with synthetic inputs."""
    import torch
    from PIL import Image

    from lightx2v.models.networks.wan.infer.module_io import GridOutput, WanPreInferModuleOutput
    from lightx2v.models.networks.wan.infer.offload.transformer_infer import validate_wan_residency_config
    from lightx2v.models.networks.wan.infer.pre_infer import WanPreInfer
    from lightx2v.models.networks.wan.infer.transformer_infer import WanTransformerInfer
    from lightx2v.models.networks.wan.infer.utils import image_latent_size
    from lightx2v.models.networks.wan.shared_block_weights import WAN_SENSITIVE_LAYERS
    from lightx2v.models.networks.wan.weights.transformer_weights import WanTransformerAttentionBlock
    from lightx2v.models.schedulers.wan.scheduler_factory import create_wan_scheduler
    from lightx2v.utils.envs import GET_DTYPE, GET_SENSITIVE_DTYPE
    from lightx2v_platform.base.global_var import AI_DEVICE

    validate_wan_residency_config(config)
    size = get_input_value(config, "size")
    num_frames = get_input_value(config, "num_frames")
    stride, patch = config["vae_stride"], config["patch_size"]
    if config["task"] == "i2v":
        with Image.open(image_path) as image:
            latent_h, latent_w = image_latent_size((image.height, image.width), size, stride, patch)
    else:
        latent_h, latent_w = size[0] // stride[1], size[1] // stride[2]
    latent_t = (num_frames - 1) // stride[0] + 1
    grid = (latent_t // patch[0], latent_h // patch[1], latent_w // patch[2])
    if min(grid) <= 0:
        raise ValueError(f"Input dimensions produce an empty block grid: {grid}")
    make_block = partial(WanTransformerAttentionBlock, 0, config["task"], config.get("dit_quant_scheme", "Default"), config)
    blocks, manager, block_bytes = load_block(config, config["model_path"], "blocks.0.", make_block, sensitive_layers=WAN_SENSITIVE_LAYERS)
    dim, dtype = config["dim"], GET_DTYPE()
    torch.manual_seed(42)
    x = torch.randn(math.prod(grid), dim, device=AI_DEVICE, dtype=dtype) * 0.05
    context_len = config["text_len"] + (257 if config["task"] == "i2v" and config.get("use_image_encoder", True) else 0)
    context = torch.randn(context_len, dim, device=AI_DEVICE, dtype=dtype) * 0.05
    pre = WanPreInferModuleOutput(
        embed=torch.zeros(1, dim, device=AI_DEVICE, dtype=GET_SENSITIVE_DTYPE()),
        grid_sizes=GridOutput(torch.tensor([grid], device=AI_DEVICE), grid),
        x=x,
        embed0=torch.randn(1, 6, dim, device=AI_DEVICE, dtype=GET_SENSITIVE_DTYPE()) * 0.05,
        context=context,
    )
    pre_infer = WanPreInfer(config)
    pre_infer.set_rope(blocks[0].compute_phases[0].rope)
    pre.cos_sin = pre_infer.prepare_rope_cache(pre_infer.prepare_cos_sin(grid, pre_infer.freqs))
    pre.rope_positions = pre_infer.rope_positions
    infer = WanTransformerInfer(config)
    infer.block_idx = 0
    infer.set_scheduler(create_wan_scheduler(config))
    infer.scheduler.step_index = 0
    infer.scheduler.infer_condition = True
    infer.cos_sin, infer.rope_positions = pre.cos_sin, pre.rope_positions
    infer.reset_infer_states(x, context)
    if infer._sol_global_morton_enabled:
        raise ValueError("The single-block estimator does not implement Sol-Attn Morton input reordering")
    hidden = torch.empty_like(x)
    return SimpleNamespace(
        blocks=blocks,
        manager=manager,
        infer=infer,
        pre=pre,
        block_bytes=block_bytes,
        report=dict(block_grid=grid, pixel_size=[latent_h * stride[1], latent_w * stride[2]], text_tokens=config["text_len"], num_frames=num_frames),
        compute=lambda: (infer.run_block(0, manager.cuda_buffers[0], hidden, pre),),
        reset=lambda: hidden.copy_(pre.x),
    )


def build_qwen_case(config, prompt, negative_prompt):
    """Use real block weights, tokenizer lengths and production RoPE with synthetic activations."""
    import torch
    from transformers import Qwen2Tokenizer

    from lightx2v.models.networks.qwen_image.infer.module_io import QwenPreInferModuleOutput
    from lightx2v.models.networks.qwen_image.infer.offload.transformer_infer import validate_qwen_residency_config
    from lightx2v.models.networks.qwen_image.infer.transformer_infer import QwenImageTransformerInfer
    from lightx2v.models.networks.qwen_image.infer.utils import get_qwen_image_size
    from lightx2v.models.networks.qwen_image.weights.transformer_weights import QwenImageTransformerAttentionBlock
    from lightx2v.models.schedulers.qwen_image.scheduler import QwenEmbedRope
    from lightx2v.utils.envs import GET_DTYPE
    from lightx2v_platform.base.global_var import AI_DEVICE

    if config["task"] != "t2i" or config.get("zero_cond_t", False) or config.get("lora_configs"):
        raise ValueError("Qwen block measurement supports t2i without zero_cond_t or LoRA; runtime residency has a wider scope")
    if config.get("cpu_offload_numa", False) is not False:
        raise ValueError("Qwen block measurement requires cpu_offload_numa=false because the estimator loads ordinary CPU weights")
    validate_qwen_residency_config(config)
    size = get_qwen_image_size(config, get_input_value(config, "size", []))
    if size is None:
        raise ValueError("Qwen measurement requires a valid aspect_ratio or size")
    width, height = size
    grid = (1, height // config["vae_scale_factor"] // 2, width // config["vae_scale_factor"] // 2)
    tokenizer = Qwen2Tokenizer.from_pretrained(config.get("qwen25vl_tokenizer_path", os.path.join(config["model_path"], "tokenizer")))
    prompts = [prompt, negative_prompt] if config["enable_cfg"] else [prompt]
    tokens = tokenizer([config["prompt_template_encode"].format(text) for text in prompts], add_special_tokens=True)["input_ids"]
    lengths = [len(ids) - config["prompt_template_encode_start_idx"] for ids in tokens]
    if min(lengths) <= 0 or max(lengths) > config.get("tokenizer_max_length", 4096):
        raise ValueError(f"Qwen text lengths outside the supported tokenizer range: {lengths}")
    # The shorter CFG branch generally has less computation available to hide transfers.
    text_tokens = min(lengths)
    transformer = config.get("transformer_model_path") or os.path.join(config["model_path"], "transformer")
    make_block = partial(QwenImageTransformerAttentionBlock, 0, config["task"], config.get("dit_quant_scheme", "Default"), config)
    blocks, manager, block_bytes = load_block(config, transformer, "transformer_blocks.0.", make_block)
    dim = config["num_attention_heads"] * config["attention_head_dim"]
    torch.manual_seed(42)
    image = torch.randn(math.prod(grid), dim, device=AI_DEVICE, dtype=GET_DTYPE()) * 0.05
    text = torch.randn(text_tokens, dim, device=AI_DEVICE, dtype=GET_DTYPE()) * 0.05
    temb = torch.randn(1, dim, device=AI_DEVICE, dtype=GET_DTYPE()) * 0.05
    rope = QwenEmbedRope(theta=10000, axes_dim=[16, 56, 56], scale_rope=True)
    sources = rope([[grid]], text_tokens, AI_DEVICE)
    operators = [blocks[0].compute_phases[i].rope for i in (0, 1)]
    freqs = tuple(op.prepare_freqs(source) for op, source in zip(operators, sources))
    positions = tuple(op.prepare_positions(freq) for op, freq in zip(operators, freqs))
    pre = QwenPreInferModuleOutput(image, text, temb, temb, freqs, positions)
    infer = QwenImageTransformerInfer(config)
    infer.reset_infer_states(blocks, pre, infer_condition=text_tokens == lengths[0])
    hidden, encoder_hidden = torch.empty_like(image), torch.empty_like(text)

    def reset():
        hidden.copy_(image)
        encoder_hidden.copy_(text)

    return SimpleNamespace(
        blocks=blocks,
        manager=manager,
        infer=infer,
        pre=pre,
        block_bytes=block_bytes,
        report=dict(block_grid=grid, pixel_size=[height, width], text_tokens=text_tokens, text_lengths=lengths),
        compute=lambda: infer.run_block(0, manager.cuda_buffers[0], hidden, encoder_hidden, temb, temb, freqs, positions, None),
        reset=reset,
    )


def build_qwen_image_21_case(config, prompt, image_path=None):
    """Measure denoising against a synthetic condition KV prefix, using one real block."""
    import torch
    from transformers import Qwen3VLProcessor

    from lightx2v.models.networks.qwen_image_21.infer.offload.transformer_infer import validate_qwen_image_21_residency_config
    from lightx2v.models.networks.qwen_image_21.infer.pre_infer import QwenImage21PreOutput, _slice_rotary, build_token_layout
    from lightx2v.models.networks.qwen_image_21.infer.transformer_infer import QwenImage21TransformerInfer
    from lightx2v.models.networks.qwen_image_21.input_utils import condition_token_metadata, prepare_condition_inputs, prepare_images
    from lightx2v.models.networks.qwen_image_21.weights.transformer_weights import QwenImage21BlockWeights
    from lightx2v.utils.envs import GET_DTYPE
    from lightx2v_platform.base.global_var import AI_DEVICE

    validate_qwen_image_21_residency_config(config)
    task = config["task"]
    if task not in ("t2i", "i2i"):
        raise ValueError("Qwen-Image-2.1 measurement supports t2i and i2i")
    images, pixel_size = prepare_images(task, get_input_value(config, "resolution"), get_input_value(config, "size", []), get_input_value(config, "aspect_ratio", ""), image_path)
    scale = config["vae_scale_factor"]
    shapes = [(1, image.height // scale, image.width // scale) for image in images] + [(1, pixel_size[0] // scale, pixel_size[1] // scale)]
    model_path = Path(config["model_path"])
    processor = Qwen3VLProcessor.from_pretrained(model_path / "processor", local_files_only=True)
    drop_index, image_id = condition_token_metadata(processor)
    inputs = prepare_condition_inputs(processor, prompt, images)
    mask = (inputs.input_ids[0] == image_id)[drop_index:]
    infer = QwenImage21TransformerInfer(config)
    layout = build_token_layout(mask.to(AI_DEVICE), shapes, config["axes_dims_rope"], rope=infer.rope)
    reference_sizes = [[image.height, image.width] for image in images]
    del inputs, processor, images

    transformer = config.get("transformer_model_path") or model_path / "transformer"
    blocks, manager, block_bytes = load_block(config, transformer, "transformer_blocks.0.", partial(QwenImage21BlockWeights, 0, config))
    heads, head_dim = config["num_attention_heads"], config["attention_head_dim"]
    dim = heads * head_dim
    torch.manual_seed(42)
    source = torch.randn(layout.target_len, dim, device=AI_DEVICE, dtype=GET_DTYPE()) * 0.05
    pre = QwenImage21PreOutput(
        hidden_states=source,
        temb=None,
        modulation=torch.randn(1, 4 * dim, device=AI_DEVICE, dtype=GET_DTYPE()) * 0.05,
        layout=layout,
        rotary=_slice_rotary(layout.rotary, layout.prefix_len, None),
        rotary_positions=layout.rotary_positions[: layout.target_len] if layout.rotary_positions is not None else None,
    )
    modulation = infer._modulation(pre)
    # Prefill is performed once per request, so it is not part of per-step c.
    cached_k = torch.randn(layout.prefix_len, heads, head_dim, device=AI_DEVICE, dtype=GET_DTYPE()) * 0.05
    cached_v = torch.randn_like(cached_k) * 0.05
    hidden = torch.empty_like(source)
    return SimpleNamespace(
        blocks=blocks,
        manager=manager,
        infer=infer,
        pre=pre,
        block_bytes=block_bytes,
        report=dict(
            block_grid=shapes[-1],
            pixel_size=pixel_size,
            text_tokens=(~mask).sum().item(),
            compute_phase="denoise",
            prefix_tokens=layout.prefix_len,
            target_tokens=layout.target_len,
            reference_image_sizes=reference_sizes,
        ),
        compute=lambda: (infer.run_block(0, manager.cuda_buffers[0], hidden, modulation, pre.rotary, pre.rotary_positions, cached_k, cached_v),),
        reset=lambda: hidden.copy_(source),
    )


def build_minimax_h3_case(config, prompt):
    """Measure the joint text/audio/video block using H3's packed layout and AdaLN cache."""
    import torch
    from transformers import Qwen2TokenizerFast

    from lightx2v.models.networks.minimax_h3.infer.module_io import MiniMaxH3PreInferOutput
    from lightx2v.models.networks.minimax_h3.infer.offload.transformer_infer import validate_minimax_h3_residency_config
    from lightx2v.models.networks.minimax_h3.infer.pre_infer import MiniMaxH3PreInfer
    from lightx2v.models.networks.minimax_h3.infer.transformer_infer import MiniMaxH3TransformerInfer
    from lightx2v.models.networks.minimax_h3.packing import TEXT_TAG, align_num_frames
    from lightx2v.models.networks.minimax_h3.weights.transformer_weights import MiniMaxH3TransformerBlockWeights
    from lightx2v.models.schedulers.minimax_h3.scheduler import MiniMaxH3Scheduler
    from lightx2v.utils.envs import GET_DTYPE
    from lightx2v_platform.base.global_var import AI_DEVICE

    validate_minimax_h3_residency_config(config)
    tokenizer_path = config.get("tokenizer_path") or os.path.join(config["model_path"], "tokenizer")
    tokenizer = Qwen2TokenizerFast.from_pretrained(tokenizer_path, local_files_only=True)
    text_tokens = len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
    if text_tokens == 0:
        raise ValueError("MiniMax-H3 measurement requires a nonempty --prompt matching inference")
    height, width = get_input_value(config, "size")
    num_frames = align_num_frames(get_input_value(config, "num_frames"))
    scheduler = MiniMaxH3Scheduler(config)
    scheduler.prepare(42, num_frames, height, width, torch.full((text_tokens,), TEXT_TAG, dtype=torch.long))
    sample_step = min(1, scheduler.infer_steps - 1)
    scheduler.step_pre(sample_step)
    layout = scheduler.layout
    torch.manual_seed(42)
    source = torch.randn(layout.sequence_length, config["hidden_size"], device=AI_DEVICE, dtype=GET_DTYPE()) * 0.05
    pre_infer = MiniMaxH3PreInfer(config)
    pre = MiniMaxH3PreInferOutput(
        hidden_states=source,
        temb=None,
        timestep_indices=scheduler.timestep_indices,
        adaln_indices=scheduler.timestep_indices * 3 + layout.token_tags.clamp(min=0),
        rotary_emb=pre_infer._rotary_embedding(layout.position_ids),
        video_indices=layout.video_indices,
        audio_indices=layout.audio_indices,
        text_indices=layout.text_indices,
    )
    infer = MiniMaxH3TransformerInfer(config)
    infer.set_scheduler(scheduler)
    infer.block_idx = 0
    infer._prepare_adaln_cache(pre)
    make_block = partial(MiniMaxH3TransformerBlockWeights, 0, config)
    blocks, manager, block_bytes = load_block(config, os.path.join(config["model_path"], "transformer"), "transformer_blocks.0.", make_block, exclude_keys=(".adaln_proj.",))
    hidden = torch.empty_like(source)
    patch = config["patch_size"]
    return SimpleNamespace(
        blocks=blocks,
        manager=manager,
        infer=infer,
        pre=pre,
        block_bytes=block_bytes,
        report=dict(
            block_grid=(scheduler.num_latent_frames // patch[0], scheduler.latent_height // patch[1], scheduler.latent_width // patch[2]),
            pixel_size=[height, width],
            num_frames=num_frames,
            text_tokens=text_tokens,
            model_variant=config["model_variant"],
            video_tokens=layout.video_indices.numel(),
            audio_tokens=layout.audio_indices.numel(),
            sample_step=sample_step,
        ),
        compute=lambda: (infer.run_block(0, manager.cuda_buffers[0], hidden, pre),),
        reset=lambda: hidden.copy_(source),
    )


def measure_ms(device, stream, action, prepare=None):
    samples = []
    start = device.Event(enable_timing=True)
    end = device.Event(enable_timing=True)
    for iteration in range(WARMUP + REPEATS):
        with device.stream(stream):
            if prepare is not None:
                prepare()
            start.record(stream)
            result = action()
            end.record(stream)
        end.synchronize()
        if iteration >= WARMUP:
            samples.append(start.elapsed_time(end))
    return statistics.median(samples), samples, result


def measure_block(case):
    import torch

    manager = case.manager
    device = manager.device_module
    device.synchronize()
    d, transfer_samples, _ = measure_ms(device, manager.cuda_load_stream, lambda: manager.copy_block_to_buffer(manager.cuda_buffers[0], 0, case.blocks))
    c, compute_samples, result = measure_ms(device, manager.compute_stream, case.compute, case.reset)
    if not all(torch.isfinite(tensor).all() for tensor in result):
        raise RuntimeError("The representative block produced non-finite output")
    return c, d, compute_samples, transfer_samples


def write_json(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False)
    try:
        with temporary:
            json.dump(content, temporary, indent=2, ensure_ascii=False)
            temporary.write("\n")
        os.replace(temporary.name, path)
    finally:
        Path(temporary.name).unlink(missing_ok=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-cls", choices=("wan2.1", "qwen_image", "qwen_image_21", "minimax_h3"), default="wan2.1")
    parser.add_argument("--task", choices=("t2v", "i2v", "t2i", "i2i", "t2av"), required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--image-path", nargs="+")
    parser.add_argument("--prompt")
    parser.add_argument("--negative-prompt", default=" ")
    parser.add_argument("--output-config", type=Path)
    args = parser.parse_args()
    if args.model_cls == "minimax_h3" and (args.task != "t2av" or not args.prompt):
        parser.error("MiniMax-H3 measurement requires --task t2av and --prompt matching inference")
    if args.model_cls in ("qwen_image", "qwen_image_21") and args.prompt is None:
        parser.error("Qwen measurement requires --prompt matching inference")
    if args.task == "i2v" and (not args.image_path or len(args.image_path) != 1):
        parser.error("Wan I2V requires exactly one --image-path")
    return args


def main():
    args = parse_args()

    import torch

    from lightx2v.common.offload.resident import uniform_resident_indices
    from lightx2v.models.runners.config import build_startup_config, read_config
    from lightx2v.utils.envs import GET_DTYPE

    started = time.perf_counter()
    output = args.output_config or args.config.with_suffix(".resident.json")
    deployment = read_config(args.config)
    deployment.pop("use_event_offload", None)
    deployment.setdefault("cpu_offload_block_contiguous", False)
    model = dict(model_cls=args.model_cls, model_path=args.model_path, task=args.task)
    deployment.update(model, cpu_offload=True, offload_granularity="block", offload_resident_blocks=0)
    if args.model_cls == "minimax_h3":
        deployment.setdefault("model_variant", "fl2av")
    config = build_startup_config(deployment)
    with torch.no_grad():
        if args.model_cls == "qwen_image":
            case = build_qwen_case(config, args.prompt, args.negative_prompt)
        elif args.model_cls == "qwen_image_21":
            case = build_qwen_image_21_case(config, args.prompt, args.image_path)
        elif args.model_cls == "minimax_h3":
            case = build_minimax_h3_case(config, args.prompt)
        else:
            case = build_wan_case(config, args.image_path[0] if args.image_path else None)
        try:
            c, d, compute_samples, transfer_samples = measure_block(case)
        finally:
            case.manager.compute_stream.synchronize()
            case.manager.cuda_load_stream.synchronize()
            if case.manager.contiguous_transfer is not None:
                case.manager.contiguous_transfer.close()

    num_blocks = config["num_layers"]
    count = estimate_resident_count(num_blocks, c, d)
    deployment["offload_resident_blocks"] = count
    if args.model_cls in ("wan2.1", "minimax_h3"):
        set_input_value(deployment, "num_frames", case.report["num_frames"])
    elif args.model_cls == "qwen_image_21":
        set_input_value(deployment, "size", case.report["pixel_size"])

    # A saved model path would override the inference CLI.
    for key in model:
        del deployment[key]
    report = {
        **model,
        "device": case.manager.device_module.get_device_name(),
        "dtype": str(GET_DTYPE()),
        "quant_scheme": config.get("dit_quant_scheme", "Default"),
        "layout": "contiguous" if deployment["cpu_offload_block_contiguous"] else "per_tensor",
        **case.report,
        "num_blocks": num_blocks,
        "compute_ms": c,
        "transfer_ms": d,
        "resident_blocks": count,
        "streamed_blocks": num_blocks - count,
        "resident_indices": uniform_resident_indices(num_blocks, count),
        "resident_weight_bytes": count * case.block_bytes,
        "execution_buffer_bytes": case.manager.slot_count * case.block_bytes,
        "warmup": WARMUP,
        "repeats": REPEATS,
        "compute_samples_ms": compute_samples,
        "transfer_samples_ms": transfer_samples,
        "elapsed_seconds": time.perf_counter() - started,
        "output_config": str(output),
    }
    write_json(output.with_suffix(".profile.json"), report)
    write_json(output, deployment)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
