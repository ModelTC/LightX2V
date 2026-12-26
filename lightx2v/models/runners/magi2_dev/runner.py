"""LightX2V entry point for the single-stage MAGI-2 Base (Dev and release) model."""

import gc
import os
import sys
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from loguru import logger

from lightx2v.models.networks.magi2_dev.checkpoint import load_transformer
from lightx2v.models.networks.magi2_dev.transformer import install
from lightx2v.models.runners.base_runner import BaseRunner
from lightx2v.utils.registry_factory import RUNNER_REGISTER


def _native_config(config):
    root = Path(config["native_root"])
    if not (root / "inference/model/magi2.py").is_file():
        raise FileNotFoundError(f"Expected the MAGI-2 source tree at {root}")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import inference

    if not Path(inference.__file__).resolve().is_relative_to(root):
        raise ImportError(f"Another 'inference' module is already loaded: {inference.__file__}")
    from inference.common.magi2_config import load_config

    cfg = load_config(str(root / "configs/magi2.json"))
    ec = cfg.evaluation_config
    ec.model_path = config["dit_original_ckpt"]
    ec.txt_model_path = config["text_encoder_ckpt"]
    ec.audio_vae_model_path = config["audio_vae_ckpt"]
    ec.turbo_vae_model_path = config["turbo_vae_ckpt"]
    ec.audio_latent_stats_path = str(Path(ec.model_path) / "audio_latent_stats.safetensors")
    return cfg


def _report_layer(index):
    def report(module, inputs, output):
        logger.info(f"MAGI-2 layer {index + 1}, output {tuple(output.shape)} on {output.device}")

    return report


@RUNNER_REGISTER("magi2_dev")
class Magi2DevRunner(BaseRunner):
    def init_modules(self):
        self.model = None
        rank = int(os.environ.get("LOCAL_RANK", "0"))
        self.device = torch.device("cpu")
        if self.config["dit_device"] == "mlu":
            import torch_mlu  # noqa: F401

            if not torch.mlu.is_available():
                raise RuntimeError("MAGI-2 requires a visible MLU. Check the host driver and container device mounts.")
            torch.mlu.set_device(rank)
            self.device = torch.device("mlu", rank)
        elif self.config["text_device"] != "cpu" or self.config["decode_device"] != "cpu":
            raise ValueError("CPU verification requires CPU text and decoder devices")
        world = int(os.environ.get("WORLD_SIZE", "1"))
        if world > 1 and not dist.is_initialized():
            # The native model uses the whole world for both Ulysses and EP.
            dist.init_process_group("cncl" if self.device.type == "mlu" else "gloo", timeout=timedelta(minutes=60))
        self.native = _native_config(self.config)
        install()
        logger.info(f"MAGI-2 Base on {self.device}, WORLD_SIZE={world}")

    def _prompt(self, prompt):
        from inference.infra import parallel

        from lightx2v.models.input_encoders.hf.magi2_dev.text import encode_prompt

        features = None
        if parallel.is_main():
            encoder_device = self.device if self.config["text_device"] == "mlu" else torch.device("cpu")
            logger.info(f"Encoding prompt using Qwen3.5-27B on {encoder_device}")
            features = encode_prompt(self.native.evaluation_config.txt_model_path, prompt, encoder_device)
            gc.collect()
            if encoder_device.type == "mlu":
                torch.mlu.empty_cache()
            features = features.to(self.device).contiguous()
        if parallel.world_size() > 1:
            count = torch.tensor([0 if features is None else features.shape[0]], device=self.device, dtype=torch.int32)
            dist.broadcast(count, src=0)
            if not parallel.is_main():
                features = torch.empty((int(count.item()), self.native.arch_config.text_in_channels), dtype=torch.bfloat16, device=self.device)
            dist.broadcast(features, src=0)
        return features

    @torch.no_grad()
    def run_pipeline(self, input_info):
        from inference.infra import parallel
        from inference.pipeline.data_proxy import References, Sequence
        from inference.pipeline.pipeline import FPS, denoise, latent_lengths, sample_noise, save_video

        from lightx2v.models.video_encoders.hf.magi2_dev.decode import decode

        if not input_info.prompt.strip():
            raise ValueError("A nonempty --prompt is required")
        if not input_info.return_result_tensor and not input_info.save_result_path:
            raise ValueError("Specify --save_result_path or --return_result_tensor")
        if len(input_info.size) != 2 or any(x < 32 or x % 16 for x in input_info.size):
            raise ValueError("--size requires HEIGHT WIDTH, each a multiple of 16 and at least 32")
        if input_info.seconds <= 0 or input_info.infer_steps < 1:
            raise ValueError("seconds and infer_steps must be positive")
        ec = self.native.evaluation_config
        stride, sy, sx = ec.vae_stride
        height, width = input_info.size
        frames, audio_rows = latent_lengths(input_info.seconds, stride)
        grid = (frames, height // sy, width // sx)
        text = self._prompt(input_info.prompt)
        seq = Sequence(ec.data_proxy_config, grid=grid, fps=FPS, stride=stride, audio_len=audio_rows, text=text, refs=References(), device=self.device)
        if self.model is None:
            self.model = load_transformer(self.native, self.device, self.config["resident_gib"])
            if parallel.is_main() and self.config.get("log_layers"):
                for i, layer in enumerate(self.model.block.layers):
                    layer.register_forward_hook(_report_layer(i))
        seed = input_info.seed
        logger.info(f"T2AV {width}x{height}, grid={grid}, audio={audio_rows}, text={len(text)}, steps={input_info.infer_steps}, seed={seed}")
        video, audio = denoise(
            self.model,
            seq,
            video=sample_noise((1, ec.z_dim, *grid), seed=seed, stream="base_video", device=self.device)[0],
            audio=sample_noise((1, audio_rows, 64), seed=seed, stream="base_audio", device=self.device)[0],
            first_frame=None,
            steps=input_info.infer_steps,
            video_shift=ec.shift,
            audio_shift=ec.audio_shift,
        )
        del seq
        result = {"video": None, "audio": None}
        if parallel.is_main():
            if not torch.isfinite(video).all() or not torch.isfinite(audio).all():
                raise FloatingPointError("Non-finite MAGI-2 output latents")
            decoder_device = self.device if self.config["decode_device"] == "mlu" else torch.device("cpu")
            logger.info(f"Decoding MAGI-2 video and audio latents on {decoder_device}")
            rgb, waveform = decode(video, audio, self.native, decoder_device)
            if input_info.return_result_tensor:
                result.update(video=rgb, audio=waveform, fps=FPS, sampling_rate=44100)
            else:
                save_video(input_info.save_result_path, rgb, FPS, waveform, 44100)
                self.record_output("video", input_info.save_result_path)
                logger.info(f"Saved {len(rgb)} frames + {len(waveform)} stereo samples to {input_info.save_result_path}")
        parallel.barrier()
        return result

    def close(self):
        self.model = None
