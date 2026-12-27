# SPDX-License-Identifier: Apache-2.0
"""Rank-0 multimodal Qwen3.5-27B joint prompt/reference encoder with low-VRAM async block streaming."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import torch
import torch.distributed as dist
from PIL import Image
from loguru import logger
from safetensors import safe_open
from transformers import AutoProcessor, Qwen3_5Config, Qwen3_5Model
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5VisionRotaryEmbedding,
    create_causal_mask,
    create_recurrent_attention_mask,
)

from lightx2v.common.offload.event_manager import EventSlotWeightAsyncStreamManager, record_stream
from lightx2v.common.offload.module_adapter import (
    NativeModuleBlockSlot,
    NativeModuleBlockSource,
    temporary_device_weights,
)
from lightx2v.models.input_encoders.hf.q_linear import F16AccumQuantLinearFp8, QuantLinearFp8
from lightx2v.models.networks.magi2.references import (
    FFMPEG,
    MAX_REFERENCE_SECONDS,
    load_image,
    media_seconds,
    video_size,
)
from lightx2v.utils.fp8_f16_accum_checkpoint import ACTIVATION_QMAX
from lightx2v_platform.base.global_var import AI_DEVICE

torch_device_module = getattr(torch, AI_DEVICE)

# Conditioning text format, verbatim to official MAGI-2.
RULES = "以下是本次请求的参考素材。ref_N 是全局槽位编号；figure_N、video_N、\naudio_N 是各模态内的槽位编号。同一行两个编号指同一个参考槽位。\n请结合参考素材理解后面的 User Prompt。\n\n"
USER_PROMPT_LABEL = "User Prompt:"
USER_PROMPT_MARKER = "User Prompt:\n"
AUDIO_PLACEHOLDER = "[音频素材]"
QWEN_VIDEO_FPS = 2.0
QWEN_MAX_VIDEO_FRAMES = 768
TRANSFORMERS_VERSION = "5.17.0"
MAX_PROMPT_TOKENS = 16384
FEATURE_LAYER = 61  # output after layers[61] == hidden_states[-3] of 64 decoder layers
FEATURE_DIM = 5120

_LM_LAYER_RE = re.compile(r"^language_model\.layers\.(\d+)\.")


def _size_value(size, name: str) -> int:
    value = getattr(size, name, None)
    return int(value if value is not None else size[name])


def _qwen_video_frames(path: str, processor) -> tuple[list[Image.Image], float]:
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import smart_resize

    width, height = video_size(path)
    seconds = media_seconds(path)
    if not seconds or not math.isfinite(seconds):
        raise ValueError(f"cannot find the duration of {path}")
    seconds = min(seconds, MAX_REFERENCE_SECONDS)
    visual = processor.video_processor
    max_frames = min(QWEN_MAX_VIDEO_FRAMES, visual.max_frames)
    fps = min(QWEN_VIDEO_FPS, (max_frames - 1) / seconds)
    height, width = smart_resize(
        num_frames=max(2, min(max_frames, math.ceil(seconds * fps))),
        height=height,
        width=width,
        temporal_factor=visual.temporal_patch_size,
        factor=visual.patch_size * visual.merge_size,
        min_pixels=_size_value(visual.size, "shortest_edge"),
        max_pixels=_size_value(visual.size, "longest_edge"),
    )
    command = [
        FFMPEG,
        "-hide_banner",
        "-loglevel",
        "error",
        "-threads",
        "1",
        "-filter_threads",
        "1",
        "-t",
        f"{MAX_REFERENCE_SECONDS:g}",
        "-i",
        str(path),
        "-map",
        "0:V:0",
        "-an",
        "-sn",
        "-vf",
        f"fps={fps:.10f},scale={width}:{height}:flags=lanczos",
        "-frames:v",
        str(max_frames),
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    stdout = subprocess.run(command, capture_output=True, check=True).stdout
    frame_bytes = width * height * 3
    if not stdout or len(stdout) % frame_bytes:
        raise ValueError(f"could not decode Qwen frames of {path}")
    frames = [Image.frombytes("RGB", (width, height), stdout[i : i + frame_bytes]) for i in range(0, len(stdout), frame_bytes)]
    if len(frames) == 1:
        frames.append(frames[0].copy())
    return frames, fps


def _find_subseq(ids: list[int], needle: list[int], after: int = 0) -> int:
    for index in range(after, len(ids) - len(needle) + 1):
        if ids[index : index + len(needle)] == needle:
            return index
    raise ValueError(f"missing Qwen marker {needle}")


def _read_weight_map(checkpoint_dir: str) -> dict[str, str]:
    index_path = os.path.join(checkpoint_dir, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        with open(index_path, encoding="utf-8") as f:
            weight_map = json.load(f)["weight_map"]
        return {k: os.path.join(checkpoint_dir, v) for k, v in weight_map.items()}
    single = os.path.join(checkpoint_dir, "model.safetensors")
    if not os.path.isfile(single):
        raise FileNotFoundError(f"No Qwen3.5 safetensors found under {checkpoint_dir}")
    with safe_open(single, framework="pt") as handle:
        return {k: single for k in handle.keys()}


def _map_qwen_key(raw_key: str) -> str | None:
    name = raw_key[len("model.") :] if raw_key.startswith("model.") else raw_key
    if name.startswith(("mtp.", "lm_head.")):
        return None
    return name


def _install_fp8_linears(model: Qwen3_5Model, weight_map: dict[str, str], scheme: str) -> set[str]:
    scales = {_map_qwen_key(key) for key in weight_map if key.endswith(".weight_scale")}
    quantized = set()
    for name, module in list(model.named_modules()):
        if not isinstance(module, torch.nn.Linear) or f"{name}.weight_scale" not in scales:
            continue
        cls = F16AccumQuantLinearFp8 if scheme == "fp8-f16-accum" else QuantLinearFp8
        linear = cls(module.in_features, module.out_features, bias=module.bias is not None)
        if scheme == "fp8-f16-accum":
            linear.enable_fp8_f16_accum(ACTIVATION_QMAX)
        model.set_submodule(name, linear)
        quantized.add(f"{name}.weight")
    if not quantized:
        raise ValueError("MAGI-2 requires Qwen FP8 weights with per-channel scales")
    return quantized



def _ensure_biren_qwen35_gdn_cpu_patch(lm) -> None:
    """Route Qwen3.5 reference chunk_gated_delta_rule (5D matmul + solve_triangular) to CPU on BR166M."""
    import transformers.models.qwen3_5.modeling_qwen3_5 as q35

    orig_fn = getattr(q35, "_biren_orig_gdn", q35.torch_chunk_gated_delta_rule)
    q35._biren_orig_gdn = orig_fn

    def _cpu_gdn(*args, **kwargs):
        dev = None
        for v in list(args) + list(kwargs.values()):
            if isinstance(v, torch.Tensor) and v.device.type == "supa":
                dev = v.device
                break
        if dev is None:
            return orig_fn(*args, **kwargs)
        c_args = tuple(v.cpu() if isinstance(v, torch.Tensor) else v for v in args)
        c_kwargs = {k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in kwargs.items()}
        out, state = orig_fn(*c_args, **c_kwargs)
        return out.to(dev), (state.to(dev) if isinstance(state, torch.Tensor) else state)

    q35.torch_chunk_gated_delta_rule = _cpu_gdn
    for mod in lm.modules():
        if hasattr(mod, "chunk_gated_delta_rule"):
            mod.chunk_gated_delta_rule = _cpu_gdn


class Magi2JointQwen35Encoder:
    """Official MAGI-2 joint prompt/reference Qwen3.5-27B encoder on rank 0 with low-VRAM block streaming.

    Matches official `JointTextEncoder` (`hidden_states[-3]` after 62 decoder layers) while keeping
    rank-0 peak GPU VRAM under ~3 GiB when `cpu_offload=True` (critical for 8x80GB H100).
    """

    def __init__(
        self,
        *,
        checkpoint_dir: str,
        device: torch.device,
        param_dtype: torch.dtype = torch.bfloat16,
        cpu_offload: bool = True,
        pin_cpu_weights: bool = True,
        load_workers: int = 4,
        quant_scheme: str | None = None,
        pin_memory: bool = True,
        host_group: dist.ProcessGroup | None = None,
    ) -> None:
        import transformers

        if transformers.__version__ != TRANSFORMERS_VERSION:
            logger.warning(f"[magi2] official MAGI-2 text encoder expects transformers=={TRANSFORMERS_VERSION}, found {transformers.__version__}; features may differ across versions")
        if quant_scheme not in (None, "fp8-triton", "fp8-f16-accum"):
            raise ValueError(f"Unsupported MAGI-2 text_encoder_quant_scheme: {quant_scheme}")
        self.quant_scheme = quant_scheme
        self.checkpoint_dir = checkpoint_dir
        self.device = device
        self.param_dtype = param_dtype
        self.cpu_offload = bool(cpu_offload)
        self.pin_cpu_weights = bool(pin_cpu_weights and pin_memory)
        self.pin_memory = self.pin_cpu_weights
        self.host_group = host_group
        self.is_distributed = dist.is_initialized() and dist.get_world_size() > 1
        self.is_src_rank = (not dist.is_initialized()) or dist.get_rank() == 0

        self.processor = None
        self.model: Qwen3_5Model | None = None
        self.active_layers: int = FEATURE_LAYER + 1  # 62 layers -> output of layers[61] == hidden_states[-3]

        if self.is_src_rank:
            self.processor = AutoProcessor.from_pretrained(checkpoint_dir, local_files_only=True)
            self._load_rank0_model(load_workers=load_workers)

    def _load_rank0_model(self, *, load_workers: int) -> None:
        with open(os.path.join(self.checkpoint_dir, "config.json"), encoding="utf-8") as f:
            raw_cfg = json.load(f)

        text_cfg = dict(raw_cfg["text_config"])
        full_layers = int(text_cfg["num_hidden_layers"])
        hidden_size = int(text_cfg["hidden_size"])
        if full_layers != 64 or hidden_size != FEATURE_DIM:
            raise ValueError(f"MAGI-2 requires Qwen3.5-27B (64 layers, width {FEATURE_DIM}), got {full_layers}x{hidden_size}")

        # Keep only the first 62 decoder layers (0..61); layers 62..63 and final norm are unused.
        text_cfg["num_hidden_layers"] = self.active_layers
        text_cfg["layer_types"] = list(text_cfg["layer_types"])[: self.active_layers]
        cfg_dict = dict(raw_cfg)
        cfg_dict["text_config"] = text_cfg
        cfg = Qwen3_5Config(**cfg_dict)
        cfg._attn_implementation = "sdpa"
        cfg.text_config._attn_implementation = "sdpa"
        cfg.vision_config._attn_implementation = "sdpa"

        weight_map = _read_weight_map(self.checkpoint_dir)
        with torch.device("meta"):
            model = Qwen3_5Model(cfg)
            fp8_weights = _install_fp8_linears(model, weight_map, self.quant_scheme) if self.quant_scheme else set()

        required_keys = set(model.state_dict().keys())
        by_shard: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for src_key, path in weight_map.items():
            dst_key = _map_qwen_key(src_key)
            if dst_key is None:
                continue
            m = _LM_LAYER_RE.match(dst_key)
            if m and int(m.group(1)) >= self.active_layers:
                continue
            if dst_key not in required_keys:
                continue
            by_shard[path].append((src_key, dst_key))

        def read_shard(item: tuple[str, list[tuple[str, str]]]) -> dict[str, torch.Tensor]:
            path, entries = item
            out: dict[str, torch.Tensor] = {}
            with safe_open(path, framework="pt") as handle:
                for src, dst in entries:
                    out[dst] = handle.get_tensor(src)
            return out

        state: dict[str, torch.Tensor] = {}
        with ThreadPoolExecutor(max_workers=load_workers) as pool:
            for chunk in pool.map(read_shard, by_shard.items()):
                state.update(chunk)

        missing = sorted(required_keys - set(state))
        if missing:
            raise ValueError(f"Qwen3.5-27B missing {len(missing)} tensor(s), first: {missing[:8]}")

        target_device = torch.device("cpu") if self.cpu_offload else self.device
        for k in list(state.keys()):
            t = state.pop(k)
            if (k in fp8_weights) != (t.dtype == torch.float8_e4m3fn):
                raise ValueError(f"Qwen checkpoint dtype {t.dtype} for {k} does not match text_encoder_quant_scheme={self.quant_scheme}")
            # Slot copies must retain the FP8 weights and the corresponding FP32 scales.
            dtype = torch.float32 if k.endswith(".weight_scale") else self.param_dtype
            t = t.to(device=target_device, dtype=torch.float8_e4m3fn if k in fp8_weights else dtype)
            if self.cpu_offload and self.pin_cpu_weights and k.startswith("language_model.layers.") and t.device.type == "cpu":
                try:
                    t = t.pin_memory()
                except RuntimeError:
                    logger.warning("[magi2] Qwen pin_memory failed; keeping remaining encoder layers pageable")
                    self.pin_cpu_weights = False
                    self.pin_memory = False
            state[k] = t

        model.load_state_dict(state, strict=True, assign=True)
        del state

        # Re-materialize non-persistent rotary buffers skipped during meta init.
        lm_rot_cls = type(model.language_model.rotary_emb)
        model.language_model.rotary_emb = lm_rot_cls(cfg.text_config).to(self.device)
        model.visual.rotary_pos_emb = Qwen3_5VisionRotaryEmbedding(cfg.vision_config).to(target_device)

        for p in model.parameters():
            p.requires_grad = False
        self.model = model.eval()
        logger.info(
            f"[magi2] loaded multimodal Qwen3.5-27B encoder on rank 0 ({self.active_layers}/{full_layers} active layers + visual tower, "
            f"cpu_offload={self.cpu_offload}, {self.quant_scheme} linears={len(fp8_weights)})"
        )

    def _inputs(self, prompt: str, groups: list[dict]) -> tuple[dict, int]:
        from transformers.video_utils import VideoMetadata

        assert self.processor is not None
        content: list[dict[str, Any]] = [{"type": "text", "text": RULES}]
        counts = {"image": 0, "video": 0, "audio": 0}
        metadata = []
        for ordinal, group in enumerate(groups, 1):
            kind = next(k for k in ("image", "video", "audio") if k + "_path" in group)
            counts[kind] += 1
            name = {"image": "figure", "video": "video", "audio": "audio"}[kind]
            content.append({"type": "text", "text": f"ref_{ordinal} / {name}_{counts[kind]}: "})
            path = group[kind + "_path"]
            if kind == "image":
                content.append({"type": "image", "image": load_image(path)})
            elif kind == "video":
                frames, fps = _qwen_video_frames(path, self.processor)
                content.append({"type": "video", "video": frames})
                w, h = frames[0].size
                metadata.append(
                    VideoMetadata(
                        total_num_frames=len(frames),
                        fps=fps,
                        width=w,
                        height=h,
                        duration=len(frames) / fps,
                        frames_indices=list(range(len(frames))),
                    )
                )
            else:
                content.append({"type": "text", "text": AUDIO_PLACEHOLDER})
            content.append({"type": "text", "text": "\n"})
        content.append({"type": "text", "text": USER_PROMPT_MARKER + prompt})

        options: dict[str, Any] = {"cap_pixels_per_frame": False}
        if metadata:
            options.update(video_metadata=metadata, fps=QWEN_VIDEO_FPS)
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs=options,
        )

        # Rebuild tail after "User Prompt:" so "\n" and prompt are tokenized separately (exact official match).
        tokenizer = self.processor.tokenizer
        ids = inputs["input_ids"][0].tolist()
        label = tokenizer.encode(USER_PROMPT_LABEL, add_special_tokens=False)
        separator = _find_subseq(ids, label) + len(label)
        end_marker = tokenizer.convert_tokens_to_ids("<|im_end|>")
        prompt_end = max((i for i in range(separator, len(ids)) if ids[i] == end_marker), default=len(ids))
        delimiter = tokenizer.encode("\n", add_special_tokens=False)
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        if len(prompt_ids) > MAX_PROMPT_TOKENS:
            raise ValueError(f"at most {MAX_PROMPT_TOKENS} prompt tokens are supported, got {len(prompt_ids)}")
        tail = delimiter + prompt_ids
        for key in ("input_ids", "attention_mask", "mm_token_type_ids"):
            if key in inputs:
                old = inputs[key][0].tolist()
                fill = tail if key == "input_ids" else [int(key == "attention_mask")] * len(tail)
                inputs[key] = torch.tensor([old[:separator] + fill + old[prompt_end:]], dtype=inputs[key].dtype)
        return inputs, separator + len(delimiter)

    def _embed(self, inputs: dict) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.model is not None
        model = self.model
        ids_cpu = inputs["input_ids"]
        has_visual = ("pixel_values" in inputs) or ("pixel_values_videos" in inputs)

        if self.cpu_offload:
            embeds = model.get_input_embeddings()(ids_cpu).to(device=self.device, dtype=self.param_dtype)
            ids_dev = ids_cpu.to(self.device)
        else:
            ids_dev = ids_cpu.to(self.device)
            embeds = model.get_input_embeddings()(ids_dev)

        if has_visual:
            with temporary_device_weights(model.visual, device=self.device, enabled=self.cpu_offload):
                for kind, key in (("image", "pixel_values"), ("video", "pixel_values_videos")):
                    if key not in inputs:
                        continue
                    grid_thw = inputs[f"{kind}_grid_thw"].to(self.device)
                    slots = (ids_dev[0] == getattr(model.config, f"{kind}_token_id")).nonzero().squeeze(1).split((grid_thw.prod(-1) // model.visual.spatial_merge_size**2).tolist())
                    for pixels, grid, at in zip(inputs[key].split(grid_thw.prod(-1).tolist()), grid_thw.split(1), slots):
                        features = getattr(model, f"get_{kind}_features")(pixels.to(self.device), grid, return_dict=True)
                        embeds[0, at] = features.pooler_output[0].to(embeds.dtype)
            if self.cpu_offload:
                torch_device_module.empty_cache()

        positions = model.compute_3d_position_ids(
            input_ids=ids_dev,
            inputs_embeds=embeds,
            image_grid_thw=inputs["image_grid_thw"].to(self.device) if "image_grid_thw" in inputs else None,
            video_grid_thw=inputs["video_grid_thw"].to(self.device) if "video_grid_thw" in inputs else None,
            attention_mask=inputs["attention_mask"].to(self.device),
            mm_token_type_ids=inputs["mm_token_type_ids"].to(self.device),
        )
        return embeds, positions

    def _run_active_layers_streamed(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        causal_mask_mapping: dict[str, torch.Tensor | None],
        text_position_ids: torch.Tensor | None,
    ) -> torch.Tensor:
        assert self.model is not None
        lm = self.model.language_model
        if self.device.type == "supa":
            _ensure_biren_qwen35_gdn_cpu_patch(lm)
        layers = lm.layers
        layer_types = lm.config.layer_types
        num_layers = len(layers)

        load_stream = torch_device_module.Stream(device=self.device)
        compute_stream = torch_device_module.Stream(device=self.device)
        caller = torch_device_module.current_stream()
        compute_stream.wait_stream(caller)
        load_stream.wait_stream(caller)
        for t in (
            hidden_states,
            position_embeddings[0],
            position_embeddings[1],
            text_position_ids,
            causal_mask_mapping.get("full_attention"),
            causal_mask_mapping.get("linear_attention"),
        ):
            if t is not None:
                record_stream(t, compute_stream)

        pools: dict[str, dict] = {}
        for idx, ltype in enumerate(layer_types):
            if ltype not in pools:
                slots = [NativeModuleBlockSlot(layers[idx], self.device) for _ in range(2)]
                mgr = EventSlotWeightAsyncStreamManager("block", load_stream=load_stream, compute_stream=compute_stream)
                mgr.init_cuda_buffer(blocks_cuda_buffer=slots)
                pools[ltype] = {"indices": [], "sources": {}, "manager": mgr, "cursor": 0}
            pools[ltype]["indices"].append(idx)
            pools[ltype]["sources"][idx] = NativeModuleBlockSource(layers[idx])

        assigned: dict[int, tuple[dict, int]] = {}
        for pool in pools.values():
            count = min(2, len(pool["indices"]))
            for slot_idx in range(count):
                b_idx = pool["indices"][slot_idx]
                pool["manager"].prefetch_to_slot(slot_idx, b_idx, pool["sources"])
                assigned[b_idx] = (pool, slot_idx)
            pool["cursor"] = count

        try:
            with torch_device_module.stream(compute_stream):
                for b_idx in range(num_layers):
                    pool, slot_idx = assigned.pop(b_idx)
                    slot = pool["manager"].wait_ready(slot_idx, stream=compute_stream)
                    hidden_states = slot.module(
                        hidden_states,
                        position_embeddings=position_embeddings,
                        attention_mask=causal_mask_mapping[layer_types[b_idx]],
                        position_ids=text_position_ids,
                        past_key_values=None,
                        use_cache=False,
                    )
                    pool["manager"].record_free(slot_idx, stream=compute_stream)
                    next_pos = pool["cursor"]
                    if next_pos < len(pool["indices"]):
                        next_idx = pool["indices"][next_pos]
                        pool["cursor"] = next_pos + 1
                        pool["manager"].prefetch_to_slot(slot_idx, next_idx, pool["sources"])
                        assigned[next_idx] = (pool, slot_idx)
            caller.wait_stream(compute_stream)
            record_stream(hidden_states, caller)
            return hidden_states
        finally:
            compute_stream.synchronize()
            load_stream.synchronize()
            for pool in pools.values():
                pool["manager"].reset_slots()
            del pools

    @torch.no_grad()
    def _encode_rank0(self, prompt: str, groups: list[dict]) -> torch.Tensor:
        assert self.model is not None
        lm = self.model.language_model
        inputs, prompt_start = self._inputs(prompt, groups)
        embeds, position_ids = self._embed(inputs)

        if position_ids is None:
            position_ids = torch.arange(embeds.shape[1], device=embeds.device).view(1, 1, -1).expand(4, embeds.shape[0], -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(4, position_ids.shape[0], -1)

        if position_ids.ndim == 3 and position_ids.shape[0] == 4:
            text_position_ids = position_ids[0]
            mrope_position_ids = position_ids[1:]
        else:
            text_position_ids = None
            mrope_position_ids = position_ids

        attention_mask = inputs["attention_mask"].to(self.device)
        mask_kwargs = {
            "config": lm.config,
            "inputs_embeds": embeds,
            "attention_mask": attention_mask,
            "past_key_values": None,
            "position_ids": text_position_ids,
        }
        causal_mask_mapping = {
            "full_attention": create_causal_mask(**mask_kwargs),
            "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
        }
        lm.rotary_emb = lm.rotary_emb.to(self.device)
        position_embeddings = lm.rotary_emb(embeds, mrope_position_ids)

        if self.cpu_offload:
            hidden_states = self._run_active_layers_streamed(embeds, position_embeddings, causal_mask_mapping, text_position_ids)
        else:
            hidden_states = embeds
            layer_types = lm.config.layer_types
            for idx, decoder_layer in enumerate(lm.layers):
                hidden_states = decoder_layer(
                    hidden_states,
                    position_embeddings=position_embeddings,
                    attention_mask=causal_mask_mapping[layer_types[idx]],
                    position_ids=text_position_ids,
                    past_key_values=None,
                    use_cache=False,
                )

        feature = hidden_states[0, prompt_start:].to(dtype=torch.bfloat16).contiguous()
        if self.cpu_offload and self.device.type != "cpu":
            feature = feature.cpu()
            lm.rotary_emb = lm.rotary_emb.to("cpu")
            del hidden_states, embeds, position_embeddings, causal_mask_mapping, attention_mask
            import gc
            gc.collect()
            torch_device_module.empty_cache()
        if not torch.isfinite(feature).all():
            raise ValueError("Magi2JointQwen35Encoder returned nonfinite features")
        return feature

    def _broadcast_tensor(self, tensor: torch.Tensor | None, *, error: Exception | None = None) -> torch.Tensor:
        if not self.is_distributed:
            if error is not None:
                raise error
            assert tensor is not None
            return tensor.to(self.device)
        if self.is_src_rank:
            if error is not None:
                meta = [f"{type(error).__name__}: {error}", None, None]
            else:
                assert tensor is not None
                meta = [None, tuple(tensor.shape), tensor.dtype]
        else:
            meta = [None, None, None]
        dist.broadcast_object_list(meta, src=0, group=self.host_group)
        err_msg, shape, dtype = meta
        if err_msg is not None:
            if error is not None:
                raise error
            raise RuntimeError(f"Rank 0 text encoding failed: {err_msg}")
        if not self.is_src_rank:
            tensor = torch.empty(shape, dtype=dtype, device=self.device)
        else:
            assert tensor is not None
            tensor = tensor.to(self.device).contiguous()
        dist.broadcast(tensor, src=0)
        return tensor

    def encode(self, prompt: str, groups: list[dict] | None = None) -> torch.Tensor:
        """Encode prompt (+ optional multimodal reference groups) on rank 0 and broadcast `[L, 5120]` bf16."""
        raw: torch.Tensor | None = None
        error: Exception | None = None
        if self.is_src_rank:
            try:
                raw = self._encode_rank0(prompt, groups or [])
            except Exception as exc:
                error = exc
        return self._broadcast_tensor(raw, error=error)
