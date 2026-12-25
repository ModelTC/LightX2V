"""Offline audio frontend. Neural helper implementations retain upstream semantics."""

import hashlib
from pathlib import Path

import librosa
import numpy as np
import torch
import torchaudio
from transformers import AutoFeatureExtractor, WhisperModel

from .campplus import CAMPPlus
from .mel import mel_spectrogram
from .rmvpe import RMVPE


def audio_identity(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": str(Path(path).resolve()), "sha256": digest.hexdigest()}


def shift_f0(source, reference, semitones, automatic):
    shifted = (source + 1e-5).log().exp()
    applied = semitones
    if automatic:
        src = source[source > 1].cpu().numpy()
        ref = reference[reference > 1].cpu().numpy()
        base = 0.0 if len(src) == 0 or len(ref) == 0 else 12 * (np.log(ref).mean() - np.log(src).mean()) / np.log(2)
        mean = ref.mean() if len(ref) else 0.0
        factor = 1.0
        if mean > 205:
            factor = max(0.3, 1 - (mean - 205) / (560 - 205))
        elif 0 < mean < 120:
            factor = 1 - (120 - mean) / 120 * 1.2
        predicted = float(np.clip(base * factor + 3.5, -24, 24))
        applied = 12 if predicted >= 7 else -12 if predicted <= -7 else 0
    if applied:
        voiced = shifted > 1
        shifted[voiced] *= 2 ** (applied / 12)
    return shifted, applied


class YingMusicFrontend:
    def __init__(self, config, device):
        self.device = device
        self.whisper = WhisperModel.from_pretrained(config["whisper_path"], torch_dtype=torch.float16, local_files_only=True).eval().to(device)
        del self.whisper.decoder
        self.extractor = AutoFeatureExtractor.from_pretrained(config["whisper_path"], local_files_only=True)
        self.pitch = RMVPE(config["rmvpe_path"], is_half=False, device=device)
        self.speaker = CAMPPlus(feat_dim=80, embedding_size=192).eval().to(device)
        self.speaker.load_state_dict(torch.load(config["campplus_path"], map_location="cpu", weights_only=True), strict=True)

    def semantic_chunk(self, wave):
        if wave.shape[-1] > 30 * 16000:
            raise ValueError("Whisper context exceeds 30 seconds")
        inputs = self.extractor([wave.squeeze(0).cpu().numpy()], sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
        features = self.whisper._mask_input_features(inputs.input_features, attention_mask=inputs.attention_mask).to(self.device)
        outputs = self.whisper.encoder(features.to(self.whisper.encoder.dtype), head_mask=None, output_attentions=False, output_hidden_states=False, return_dict=True)
        return outputs.last_hidden_state.float()[:, : wave.shape[-1] // 320 + 1]

    def semantic(self, wave):
        if wave.shape[-1] <= 30 * 16000:
            return self.semantic_chunk(wave)
        chunks, buffer, traversed = [], None, 0
        while traversed < wave.shape[-1]:
            chunk = wave[:, traversed : traversed + 30 * 16000] if buffer is None else torch.cat((buffer, wave[:, traversed : traversed + 25 * 16000]), -1)
            values = self.semantic_chunk(chunk)
            chunks.append(values if traversed == 0 else values[:, 250:])
            buffer = chunk[:, -5 * 16000 :]
            traversed += 30 * 16000 if traversed == 0 else chunk.shape[-1] - 5 * 16000
        return torch.cat(chunks, 1)

    @staticmethod
    def mel(wave):
        return mel_spectrogram(wave.float(), n_fft=2048, num_mels=128, sampling_rate=44100, hop_size=512, win_size=2048, fmin=0, fmax=None, center=False)

    @torch.inference_mode()
    def encode(self, source_path, reference_path):
        source = librosa.load(source_path, sr=44100, mono=True)[0]
        reference = librosa.load(reference_path, sr=44100, mono=True)[0]
        if len(source) < 2048 or not 44100 <= len(reference) <= 25 * 44100:
            raise ValueError("Source must exceed one FFT window; reference must be 1–25 seconds (select a segment explicitly)")
        if not all(np.isfinite(x).all() and np.max(np.abs(x)) > 0 for x in (source, reference)):
            raise ValueError("Audio must be finite and non-silent")
        source = torch.from_numpy(source)[None].to(self.device)
        reference = torch.from_numpy(reference)[None].to(self.device)
        source16 = torchaudio.functional.resample(source, 44100, 16000)
        ref16 = torchaudio.functional.resample(reference, 44100, 16000)
        content = self.semantic(source16)
        ref_content = self.semantic_chunk(ref16)
        source_frames = self.mel(source).shape[-1]
        ref_mel = self.mel(reference)
        features = torchaudio.compliance.kaldi.fbank(ref16, num_mel_bins=80, dither=0, sample_frequency=16000)
        features = features - features.mean(0, keepdim=True)
        style = self.speaker(features.unsqueeze(0))

        def pitch(wave):
            values = torch.from_numpy(self.pitch.infer_from_audio(wave[0], thred=0.03))
            if self.device.type == "mps":
                values = values.float()
            return values[None].to(self.device)

        ref_f0 = pitch(ref16)
        source_f0 = pitch(source16)
        return {"source_content": content, "reference_content": ref_content, "reference_mel": ref_mel, "style": style, "source_f0": source_f0, "reference_f0": ref_f0}, {
            "source": audio_identity(source_path),
            "reference": audio_identity(reference_path),
            "source_mel_frames": source_frames,
            "source_audio_frames": source.shape[-1],
            "reference_audio_frames": reference.shape[-1],
            "sample_rate": 44100,
            "reference_truncated": False,
        }

    def close(self):
        self.whisper = self.pitch = self.speaker = self.extractor = None
