"""H3 reader that owns its Bilibili adapter and background services."""

import threading
from pathlib import Path

from lightx2v.utils.va_reader_ws import MinimaxH3CausalWSReader

from .adapter import BiliLiveChatAdapter
from .config import BilibiliConfig


class BiliLiveOmniVAReader(MinimaxH3CausalWSReader):
    def __init__(self, *args, stream_config=None, **kwargs):
        self.started_event = threading.Event()
        self._chunk_credits = None
        self._shared_credits = None
        super().__init__(*args, stream_config=dict(stream_config or {}), **kwargs)
        task = self.model_runner.config.get("task")
        if task not in ("refa2v", "refa2av"):
            raise ValueError("Bilibili H3 input requires server task=refa2v or refa2av")
        if self.rank == self.target_rank:
            image_path = self.model_runner.input_info.image_path
            work_dir = self.stream_config.get("bilibili_work_dir") or str(Path(image_path).parent)
            self.chat_adapter = BiliLiveChatAdapter(
                config=BilibiliConfig.from_env(self.stream_config, requires_tts=task == "refa2v"),
                image_path=image_path,
                work_dir=work_dir,
                model_runner=self.model_runner,
            )
            # Reuse the base reader's binding logic without accepting a source
            # from the session or serializing runtime objects in input_info.
            self._preset_audio_source = self.chat_adapter

    def start(self) -> None:
        try:
            if self.rank == self.target_rank:
                self.chat_adapter.seg_duration = self.segment_duration
                self.chat_adapter.skip_immediate_switch = True
                self.chat_adapter.start()
            # H3 still owns audio chunk geometry, resampling and rank barriers.
            super().start()
            self.started_event.set()
        except Exception:
            self.stop()
            raise

    def on_clear_audio(self, note: str = "", command_id: str = "") -> None:
        self._control_adapter().on_clear_audio(note, command_id=command_id)

    def on_image_switch(self, image_path: str, command_id: str = "", global_prompt: str = "") -> None:
        self._control_adapter().on_image_switch(image_path, command_id=command_id, global_prompt=global_prompt)

    def on_action_switch(self, prompt: str, duration: float = 0, command_id: str = "") -> None:
        self._control_adapter().on_action_switch(prompt, duration, command_id=command_id)

    def prepare_audio_data(self, audio):
        self._chunk_credits = getattr(audio[1], "song_credits", None) if audio else None
        if self._chunk_credits is None and (title := self.chat_adapter.preparing_song_title):
            self._chunk_credits = ("preparing", title, "")
        return super().prepare_audio_data(audio)

    def braodcast_valid_duration(self, valid_duration):
        if self.target_rank == self.model_runner.va_controller.target_recorder_rank:
            return super().braodcast_valid_duration(valid_duration)
        import torch.distributed as dist

        # A separate recorder rank needs the title only when the audio source changes.
        # Send that flag in the existing duration collective.
        if self.valid_duration_tensor.numel() == 1:
            self.valid_duration_tensor = self.valid_duration_tensor.new_empty(2)
        if self.rank == self.target_rank:
            self.valid_duration_tensor[0] = valid_duration
            self.valid_duration_tensor[1] = self._chunk_credits != self._shared_credits
        dist.broadcast(self.valid_duration_tensor, src=self.target_rank)
        duration, changed = self.valid_duration_tensor.tolist()
        if changed:
            credits = self.broadcast_data(self._chunk_credits)
            self._shared_credits = tuple(credits) if credits else None
        self._chunk_credits = self._shared_credits
        return duration

    def get_audio_segment(self, segment_duration):
        self._chunk_credits = None
        waveform, duration = super().get_audio_segment(segment_duration)
        recorder = self.model_runner.va_controller.recorder
        if waveform is not None and recorder is not None:
            recorder.queue_song_credits(self._chunk_credits)
        return waveform, duration

    def _control_adapter(self) -> BiliLiveChatAdapter:
        if not self.started_event.is_set() or self.chat_adapter is None:
            raise RuntimeError("Bilibili reader is not ready on this rank")
        return self.chat_adapter

    def stop(self) -> None:
        try:
            super().stop()
        finally:
            self._preset_audio_source = None
            self.started_event.clear()
