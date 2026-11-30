"""End-to-end source/reference audio conversion on the standard runner lifecycle."""

import json
import random
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.distributed as dist
from loguru import logger

from lightx2v.models.audio_encoders.hf.seedvc.vocoder import SeedVCVocoder
from lightx2v.models.audio_encoders.hf.yingmusic.frontend import YingMusicFrontend, shift_f0
from lightx2v.models.networks.yingmusic.model import YingMusicModel
from lightx2v.models.runners.default_runner import DefaultRunner
from lightx2v.models.schedulers.yingmusic.scheduler import YingMusicScheduler
from lightx2v.utils.input_info import InputInfo
from lightx2v.utils.registry_factory import RUNNER_REGISTER


@RUNNER_REGISTER("yingmusic")
class YingMusicRunner(DefaultRunner):
    input_info_state = InputInfo

    def set_init_device(self):
        if not torch.cuda.is_available():
            raise RuntimeError("YingMusic requires CUDA")
        self.init_device = torch.device("cuda", torch.cuda.current_device())

    def init_scheduler(self):
        self.scheduler = YingMusicScheduler()

    def init_modules(self):
        self.model = self.frontend = self.vocoder = None
        self.warmup_passes, self.warmup_seconds, self.compile_graphs_after_warmup = 0, 0.0, 0
        self.last_metrics = {}
        self.model = YingMusicModel(self.config, self.init_device)
        self.model.set_scheduler(self.scheduler)
        self.frontend = self.rank_zero(lambda: YingMusicFrontend(self.config, self.init_device))
        self.vocoder = self.rank_zero(lambda: SeedVCVocoder(self.config["vocoder_path"], self.init_device, 44100, 128, 512))
        self.config.lock()

    def rank_zero(self, fn):
        if self.model.tp_size == 1:
            return fn()
        value, error = None, None
        if self.model.tp_rank == 0:
            try:
                value = fn()
            except Exception as exc:  # noqa: BLE001 - propagate rank-zero failures to every TP rank
                error = f"{type(exc).__name__}: {exc}"
        message = [error]
        dist.broadcast_object_list(message, src=0, group=self.model.tp_group)
        error = message[0]
        if error:
            raise RuntimeError(error)
        return value

    def create_input_info(self, request_data):
        info = super().create_input_info(request_data)
        for key in ("source_audio", "reference_audio"):
            path = getattr(info, key)
            if not path or not Path(path).expanduser().is_file():
                raise ValueError(f"{key} must be an existing audio file")
            setattr(info, key, str(Path(path).expanduser().resolve()))
        if not isinstance(info.diffusion_steps, int) or not 1 <= info.diffusion_steps <= 200:
            raise ValueError("diffusion_steps must be 1–200")
        if not 0 <= info.cfg_rate <= 10 or not 0 < info.length_adjust <= 4:
            raise ValueError("Invalid cfg_rate or length_adjust")
        if not isinstance(info.semitone_shift, int) or not -24 <= info.semitone_shift <= 24:
            raise ValueError("semitone_shift must be an integer from -24 to 24")
        if info.auto_f0_adjust and info.semitone_shift:
            raise ValueError("Choose automatic pitch adjustment or an explicit nonzero shift")
        if info.save_result_path and Path(info.save_result_path).suffix.lower() not in (".wav", ".flac"):
            raise ValueError("YingMusic output must be WAV or FLAC")
        return info

    def get_output_extension(self, input_info):
        return ".wav"

    def graph_count(self):
        if not self.config["use_compile"]:
            return 0
        from torch._dynamo.utils import counters

        return counters["stats"]["unique_graphs"]

    def encode(self, info):
        # Do not call collective check_stop from rank zero alone.
        encoded = self.rank_zero(lambda: self.frontend.encode(info.source_audio, info.reference_audio))
        if self.model.tp_size == 1:
            return encoded
        descriptors = [None]
        if self.model.tp_rank == 0:
            values, metadata = encoded
            descriptors[0] = ({k: (tuple(v.shape), v.dtype) for k, v in values.items()}, metadata)
        dist.broadcast_object_list(descriptors, src=0, group=self.model.tp_group)
        shapes, metadata = descriptors[0]
        if self.model.tp_rank != 0:
            values = {k: torch.empty(shape, dtype=dtype, device=self.init_device) for k, (shape, dtype) in shapes.items()}
        for tensor in values.values():
            dist.broadcast(tensor, src=0, group=self.model.tp_group)
        return values, metadata

    @torch.inference_mode()
    def generate(self, info):
        self.check_stop()
        started = time.perf_counter()
        values, metadata = self.encode(info)
        torch.cuda.synchronize(self.init_device)
        encoded = time.perf_counter()
        source_f0, applied_shift = shift_f0(values["source_f0"], values["reference_f0"], info.semitone_shift, info.auto_f0_adjust)
        mel, style = values["reference_mel"], values["style"]
        frames = int(metadata["source_mel_frames"] * info.length_adjust)
        if frames < 1:
            raise ValueError("length_adjust produces empty audio")
        condition, residual = self.model.regulator.infer(values["source_content"], frames, source_f0, style)
        reference, reference_residual = self.model.regulator.infer(values["reference_content"], mel.shape[-1], values["reference_f0"], style)
        generator = torch.Generator(device=self.init_device).manual_seed(info.seed)
        window, overlap = 44100 // 512 * 30 - mel.shape[-1], 16 * 512
        if window <= 16:
            raise ValueError("Reference leaves no usable generation context")
        processed, chunks, output, previous, dit_seconds, decode_seconds = 0, 0, [], None, 0.0, 0.0
        while processed < frames:
            self.check_stop()
            chunk = condition[:, processed : processed + window]
            style_chunk = residual[:, processed : processed + window]
            last = processed + window >= frames
            torch.cuda.synchronize(self.init_device)
            tick = time.perf_counter()
            prediction = self.scheduler.sample(
                self.model, torch.cat((reference, chunk), 1), mel, style, torch.cat((reference_residual, style_chunk), 1), info.diffusion_steps, info.cfg_rate, generator, self.check_stop
            )
            torch.cuda.synchronize(self.init_device)
            dit_seconds += time.perf_counter() - tick
            tick = time.perf_counter()
            wave = self.rank_zero(lambda mel=prediction: self.vocoder.decode(mel))
            decode_seconds += time.perf_counter() - tick
            if self.model.tp_rank == 0:
                wave = wave.numpy()
                keep = wave if last else wave[:-overlap]
                if previous is not None:
                    count = min(overlap, len(keep))
                    fade = np.cos(np.linspace(0, np.pi / 2, overlap)) ** 2
                    keep = keep.copy()
                    keep[:count] = previous[:count] * fade[:count] + keep[:count] * (np.cos(np.linspace(np.pi / 2, 0, overlap)) ** 2)[:count]
                output.append(keep)
                previous = None if last else wave[-overlap:].copy()
            chunks += 1
            if last:
                break
            processed += chunk.shape[1] - 16
        audio = torch.from_numpy(np.concatenate(output).astype(np.float32)) if self.model.tp_rank == 0 else None
        self.rank_zero(lambda: self.validate_audio(audio, frames * 512))
        torch.cuda.synchronize(self.init_device)
        elapsed = time.perf_counter() - started
        return audio, metadata | {
            "generation_seconds": elapsed,
            "frontend_seconds": encoded - started,
            "dit_seconds": dit_seconds,
            "vocoder_seconds": decode_seconds,
            "chunks": chunks,
            "audio_frames": frames * 512,
            "rtf": elapsed / (frames * 512 / 44100),
            "diffusion_steps": info.diffusion_steps,
            "cfg_rate": info.cfg_rate,
            "seed": info.seed,
            "applied_semitones": applied_shift,
            "cfg_branches": 2 if info.cfg_rate > 0 else 1,
        }

    @staticmethod
    def validate_audio(audio, frames):
        if audio.numel() != frames or not torch.isfinite(audio).all() or audio.abs().max() == 0:
            raise FloatingPointError("Generated audio has invalid length, values or silence")

    def run_request(self, input_info):
        self._outputs = []
        return self.run_pipeline(input_info)

    @torch.inference_mode()
    def run_pipeline(self, input_info):
        self.input_info = input_info
        torch.cuda.reset_peak_memory_stats(self.init_device)
        before = self.model.runtime_stats()
        try:
            audio, metrics = self.generate(input_info)
            stats = self.model.runtime_stats()
            for key in ("blocks_executed", "offload_transfers", "offload_bytes"):
                stats[key] -= before[key]
            self.last_metrics = (
                metrics
                | stats
                | {
                    "warmup_passes": self.warmup_passes,
                    "warmup_seconds": self.warmup_seconds,
                    "compile_graphs_after_warmup": self.compile_graphs_after_warmup,
                    "compile_graphs_total": self.graph_count(),
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(self.init_device),
                }
            )

            def save():
                if input_info.save_result_path:
                    path = Path(input_info.save_result_path).expanduser().resolve()
                    path.parent.mkdir(parents=True, exist_ok=True)
                    sf.write(path, audio.numpy(), 44100, subtype="FLOAT" if path.suffix.lower() == ".wav" else "PCM_24")
                    self.record_output("audio", path)
                    path.with_suffix(".json").write_text(json.dumps(self.last_metrics, indent=2) + "\n")

            self.rank_zero(save)
            logger.info("YingMusic metrics: {}", json.dumps(self.last_metrics))
            return {"audio": audio if input_info.return_result_tensor else None, "sample_rate": 44100, "metrics": self.last_metrics}
        finally:
            self.input_info = None

    def run_warmup(self):
        requests = self.config.get("warmup_requests", [])
        if not requests:
            raise ValueError("warmup=true requires representative source_audio/reference_audio warmup_requests")
        started = time.perf_counter()
        python_rng, numpy_rng = random.getstate(), np.random.get_state()
        self.warmup_passes += 1
        try:
            with torch.random.fork_rng(devices=[self.init_device.index]):
                for request in requests:
                    for cfg in (0.0, 0.7):
                        info = self.create_input_info(dict(request) | {"task": "a2a", "diffusion_steps": 1, "cfg_rate": cfg, "seed": 0})
                        self.generate(info)
            torch.cuda.synchronize(self.init_device)
        finally:
            random.setstate(python_rng)
            np.random.set_state(numpy_rng)
            self.input_info = None
            self._outputs = []
        self.warmup_seconds = time.perf_counter() - started
        self.compile_graphs_after_warmup = self.graph_count()
        logger.info("YingMusic startup warmup: {:.3f}s, {} graphs", self.warmup_seconds, self.compile_graphs_after_warmup)

    def close(self):
        for key in ("model", "frontend", "vocoder"):
            component = getattr(self, key, None)
            if component is not None:
                component.close()
                setattr(self, key, None)
        super().close()
