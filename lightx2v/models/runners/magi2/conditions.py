# SPDX-License-Identifier: Apache-2.0
"""Rank-zero conditioning and media decoding for MAGI-2."""

from contextlib import contextmanager

import torch

from lightx2v.models.audio_encoders.hf.magi2.ear_vae import EarVAE
from lightx2v.models.input_encoders.hf.magi2.joint_encoder import JointEncoder
from lightx2v.models.input_encoders.hf.magi2.references import first_frame, load_audio, parse_groups, reference_image, reference_video
from lightx2v.models.video_encoders.hf.magi2.base_vae import BaseTurboVAE, BaseWanVAE, video_pixels


class Magi2Conditions:
    sample_rate = 44100

    def __init__(self, config: dict, device: torch.device):
        self.device = device
        self.offload = config["vae_cpu_offload"]
        vae_device = "cpu" if self.offload else device
        self.text = JointEncoder(config["text_encoder_ckpt"], device, config["text_encoder_cpu_offload"], config.get("text_encoder_devices", 1))
        self.wan = BaseWanVAE(vae_path=config["video_vae_ckpt"], device=device, cpu_offload=self.offload)
        if config["video_decoder"] == "turbo":
            # Only the Wan encoder is used for image and reference conditioning.
            self.wan.decoder.to_empty(device="meta")
        if config["use_compile"]:
            self.wan.compile_encoder()
            if config["video_decoder"] == "wan":
                self.wan.compile_decoder()
        self.audio = EarVAE(config["audio_vae_ckpt"], config["audio_latent_stats_path"]).to(vae_device)
        self.turbo = BaseTurboVAE(config["turbo_vae_ckpt"], device).to(vae_device) if config["video_decoder"] == "turbo" else None

    @contextmanager
    def _active(self, model):
        try:
            if self.offload:
                model.to(self.device)
            yield model
        finally:
            if model is self.wan.encoder or model is self.wan.decoder:
                self.wan.reset_decode_state()
            if self.offload:
                model.cpu()

    def _encode_video(self, pixels):
        return self.wan.encode(pixels.to(self.device)).cpu()

    @torch.inference_mode()
    def encode(self, prompt, image_path, reference_groups, height, width):
        groups = parse_groups(reference_groups)
        text = self.text.encode(prompt, groups)
        image_paths, video_paths, audio_paths, parents = [], [], [], []
        for group in groups:
            if "image_path" in group:
                image_paths.append(group["image_path"])
            if "video_path" in group:
                video_paths.append(group["video_path"])
            if "audio_path" in group:
                parents.append(len(video_paths) - 1 if "video_path" in group else -1)
                audio_paths.append((group["audio_path"], group.get("video_path") == group["audio_path"]))

        image, images, videos, audios = None, [], [], []
        if image_path or image_paths or video_paths:
            with self._active(self.wan.encoder):
                if image_path:
                    image = self._encode_video(first_frame(image_path, height, width))
                images = [self._encode_video(reference_image(path)) for path in image_paths]
                videos = [self._encode_video(reference_video(path)) for path in video_paths]
        if audio_paths:
            with self._active(self.audio) as vae:
                audios = [vae.encode(load_audio(path, own_track).to(self.device)).cpu() for path, own_track in audio_paths]
        return dict(text=text, first_frame=image, audio_parents=parents, ref_images=images, ref_videos=videos, ref_audios=audios)

    @torch.inference_mode()
    def decode_video(self, video):
        if self.turbo is None:
            with self._active(self.wan.decoder):
                frames = video_pixels(self.wan.decode(video.to(self.device, torch.float32)))
        else:
            with self._active(self.turbo) as vae:
                frames = vae.decode(video.to(self.device))
        return torch.cat((frames, frames[-1:]))

    @torch.inference_mode()
    def decode_audio(self, audio):
        with self._active(self.audio) as vae:
            return vae.decode(audio.to(self.device)).float().cpu()
