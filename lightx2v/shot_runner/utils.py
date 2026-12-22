import subprocess

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio as ta

from lightx2v.utils.utils import is_main_process
from lightx2v.utils.video_io import atomic_video_output, write_rgb_video


class SlidingWindowReader:
    def __init__(self, samples: torch.Tensor, frame_len: int, sr=16000, fps=16):
        assert isinstance(samples, torch.Tensor)
        assert samples.dim() == 1, "samples 必须是 1D Tensor"

        self.samples = samples
        self.frame_len = frame_len  # 单位：视频帧
        self.audio_per_frame = sr // fps  # samples / frame
        self.pos = 0  # 单位：视频帧

    def next_frame(self, overlap: int):
        assert 0 <= overlap < self.frame_len

        hop_frames = self.frame_len - overlap

        start_sample = self.pos * self.audio_per_frame
        end_sample = start_sample + self.frame_len * self.audio_per_frame

        if end_sample > self.samples.numel():
            return None

        frame = self.samples[start_sample:end_sample]

        self.pos += hop_frames
        return frame.float()


class RS2V_SlidingWindowReader:
    def __init__(
        self,
        samples: torch.Tensor,
        first_clip_len: int = 81,
        clip_len: int = 84,
        sr: int = 16000,
        fps: int = 16,
    ):
        assert isinstance(samples, torch.Tensor)
        assert samples.dim() in [1, 2], "samples 必须是 1D 或 2D Tensor"
        if samples.dim() == 1:
            samples = samples.unsqueeze(0)

        self.samples = samples
        self.first_clip_len = first_clip_len
        self.clip_len = clip_len

        self.audio_per_frame = sr // fps
        self.pos_frame = 0
        self.chunk_idx = 0

    def next_frame(self):
        cur_clip_len = self.first_clip_len if self.chunk_idx == 0 else self.clip_len

        start_sample = self.pos_frame * self.audio_per_frame
        if start_sample >= self.samples.shape[1]:
            return None, 0

        end_sample = start_sample + cur_clip_len * self.audio_per_frame
        real_end = min(end_sample, self.samples.shape[1])

        frame = self.samples[:, start_sample:real_end].float()

        expected_samples = cur_clip_len * self.audio_per_frame
        real_samples = frame.shape[1]
        pad_len = expected_samples - real_samples

        if pad_len > 0:
            frame = F.pad(frame, (0, pad_len))

        self.pos_frame += cur_clip_len
        self.chunk_idx += 1

        return frame, pad_len


def merge_and_save_clips(video_clips, audio_clips, fps, sample_rate, output_path):
    video = torch.cat(video_clips, dim=2).float().clamp_(-1, 1)
    audio = torch.cat(audio_clips).float()
    if not output_path or not is_main_process():
        return video, audio

    frames = video[0].permute(1, 2, 3, 0).cpu().numpy()
    frames = (frames * 127.5 + 127.5).astype(np.uint8)
    height, width = frames.shape[1:3]
    if height % 2 or width % 2:
        frames = np.pad(frames, ((0, 0), (0, height % 2), (0, width % 2), (0, 0)))

    with atomic_video_output(output_path) as temporary:
        video_path = temporary.parent / "video.mp4"
        audio_path = temporary.parent / "audio.wav"
        write_rgb_video(frames, video_path, fps, ffmpeg_exe="ffmpeg")
        ta.save(str(audio_path), audio.unsqueeze(0), sample_rate=sample_rate)
        video_options = ["-c:v", "copy"] if temporary.suffix.lower() == ".mp4" else []
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", video_path, "-i", audio_path, *video_options, temporary], check=True)
    return video, audio
