# SPDX-License-Identifier: Apache-2.0
"""Qwen3.5 prompt features conditioned on MAGI-2 reference slots."""

import math

import torch
import transformers
from PIL import Image
from transformers import AutoProcessor, Qwen3_5Model
from transformers.models.qwen3_vl.video_processing_qwen3_vl import smart_resize
from transformers.video_utils import VideoMetadata

from .references import duration, load_image, video_frames, video_size

# The slot labels and punctuation are part of SandAI's MAGI-2 conditioning format.
_RULES = "以下是本次请求的参考素材。ref_N 是全局槽位编号；figure_N、video_N、\naudio_N 是各模态内的槽位编号。同一行两个编号指同一个参考槽位。\n请结合参考素材理解后面的 User Prompt。\n\n"
_LABEL = "User Prompt:"


def _video(path, processor):
    w, h = video_size(path)
    seconds = duration(path)
    if not seconds:
        raise ValueError(f"Missing video duration for {path}")
    seconds = min(seconds, 30)
    limit = min(768, processor.max_frames)
    fps = min(2.0, (limit - 1) / seconds)
    h, w = smart_resize(
        num_frames=max(2, math.ceil(seconds * fps)),
        height=h,
        width=w,
        temporal_factor=processor.temporal_patch_size,
        factor=processor.patch_size * processor.merge_size,
        min_pixels=processor.size["shortest_edge"],
        max_pixels=processor.size["longest_edge"],
    )
    frames = [Image.fromarray(frame) for frame in video_frames(path, w, h, f"{fps:.10f}", limit)]
    if len(frames) == 1:
        frames.append(frames[0].copy())
    count = len(frames)
    metadata = VideoMetadata(total_num_frames=count, fps=fps, width=w, height=h, duration=count / fps, frames_indices=list(range(count)))
    return frames, metadata


class JointEncoder:
    def __init__(self, path, device, offload, devices=1):
        if transformers.__version__ != "5.17.0":
            raise RuntimeError("MAGI-2 requires transformers==5.17.0 for Qwen chat and video preprocessing")
        self.device = device
        self.processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        self.model = Qwen3_5Model.from_pretrained(path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa").eval().requires_grad_(False)
        config = self.model.config.text_config
        if (config.num_hidden_layers, config.hidden_size) != (64, 5120):
            raise ValueError("Expected Qwen3.5-27B for MAGI-2")
        self.host = {k: t.data for k, t in self._tensors()} if offload else {}
        if devices > 1:
            from accelerate import dispatch_model

            # Keep vision and embeddings beside the VAEs. Split decoder layers across the remaining local devices.
            if devices > getattr(torch, device.type).device_count():
                raise ValueError("text_encoder_devices exceeds the local device count")
            layout = {"visual": device, "language_model.embed_tokens": device, "language_model.rotary_emb": device, "language_model.norm": devices - 1}
            layout.update({f"language_model.layers.{i}": 1 + i * (devices - 1) // config.num_hidden_layers for i in range(config.num_hidden_layers)})
            self.model = dispatch_model(self.model, layout, main_device=device)
        elif not offload:
            self.model.to(device)

    def _tensors(self):
        yield from self.model.named_parameters()
        yield from self.model.named_buffers()

    def _inputs(self, prompt, groups):
        content = [{"type": "text", "text": _RULES}]
        counts = {"figure": 0, "video": 0, "audio": 0}
        videos = []
        for index, group in enumerate(groups, 1):
            kind = "figure" if "image_path" in group else "video" if "video_path" in group else "audio"
            counts[kind] += 1
            content.append({"type": "text", "text": f"ref_{index} / {kind}_{counts[kind]}: "})
            if kind == "figure":
                content.append({"type": "image", "image": load_image(group["image_path"])})
            elif kind == "video":
                frames, info = _video(group["video_path"], self.processor.video_processor)
                content.append({"type": "video", "video": frames})
                videos.append(info)
            else:
                content.append({"type": "text", "text": "[音频素材]"})
            content.append({"type": "text", "text": "\n"})
        content.append({"type": "text", "text": _LABEL + "\n" + prompt})
        options = {"cap_pixels_per_frame": False}
        if videos:
            options.update(video_metadata=videos, fps=2.0)
        inputs = self.processor.apply_chat_template([{"role": "user", "content": content}], tokenize=True, add_generation_prompt=False, return_dict=True, return_tensors="pt", processor_kwargs=options)

        # Tokenize the separator and prompt independently so BPE cannot merge the newline or trim trailing spaces.
        tok = self.processor.tokenizer
        ids = inputs["input_ids"][0]
        label = torch.tensor(tok.encode(_LABEL, add_special_tokens=False))
        offset = (ids.unfold(0, len(label), 1) == label).all(-1).nonzero()[0].item() + len(label)
        end = (ids == tok.convert_tokens_to_ids("<|im_end|>")).nonzero()[-1].item()
        newline = tok.encode("\n", add_special_tokens=False)
        tokens = tok.encode(prompt, add_special_tokens=False)
        if len(tokens) > 16384:
            raise ValueError("MAGI-2 accepts up to 16384 prompt tokens")
        tail = ids.new_tensor([newline + tokens])
        for key, replacement in (("input_ids", tail), ("attention_mask", torch.ones_like(tail)), ("mm_token_type_ids", torch.zeros_like(tail))):
            original = inputs[key]
            inputs[key] = torch.cat((original[:, :offset], replacement.to(original.dtype), original[:, end:]), 1)
        return inputs, offset + len(newline)

    def _embed(self, inputs):
        model = self.model
        ids = inputs["input_ids"]
        embeds = model.get_input_embeddings()(ids)
        if "image_grid_thw" not in inputs and "video_grid_thw" not in inputs:
            # An inputs_embeds-only call can reuse the preceding request's visual RoPE offset.
            return embeds, torch.arange(ids.size(1), device=ids.device)[None]
        for kind, key in (("image", "pixel_values"), ("video", "pixel_values_videos")):
            if key not in inputs:
                continue
            grid = inputs[f"{kind}_grid_thw"]
            sizes = grid.prod(-1)
            indices = torch.where(ids[0] == getattr(model.config, f"{kind}_token_id"))[0]
            slots = indices.split((sizes // model.visual.spatial_merge_size**2).tolist())
            extract = getattr(model, f"get_{kind}_features")
            for pixels, shape, at in zip(inputs[key].split(sizes.tolist()), grid.split(1), slots):
                visual = extract(pixels.to(self.device), shape, return_dict=True)
                embeds[0, at] = visual.pooler_output[0].to(embeds.dtype)
        positions = model.compute_3d_position_ids(
            input_ids=ids,
            inputs_embeds=embeds,
            attention_mask=inputs["attention_mask"],
            mm_token_type_ids=inputs["mm_token_type_ids"],
            image_grid_thw=inputs.get("image_grid_thw"),
            video_grid_thw=inputs.get("video_grid_thw"),
        )
        return embeds, positions

    @torch.inference_mode()
    def encode(self, prompt, groups):
        inputs, start = self._inputs(prompt, groups)
        for key, value in inputs.items():
            if isinstance(value, torch.Tensor) and not key.startswith("pixel_values"):
                inputs[key] = value.to(self.device)
        try:
            if self.host:
                self.model.to(self.device)
            embeds, positions = self._embed(inputs)
            output = self.model(inputs_embeds=embeds, position_ids=positions, attention_mask=inputs["attention_mask"], use_cache=False, output_hidden_states=[61])
            features = output.hidden_states[-3][0, start:].to("cpu", torch.bfloat16)
        finally:
            if self.host:
                for key, tensor in self._tensors():
                    tensor.data = self.host[key]
        if not torch.isfinite(features).all():
            raise ValueError("Non-finite Qwen prompt features")
        return features
