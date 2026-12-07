import math
import os

import torch
import torch.distributed as dist
from loguru import logger

from lightx2v.models.runners.vsr.vsr_wrapper import compute_scaled_and_target_dims
from lightx2v.utils.request_defaults import get_input_value
from lightx2v_platform.base.global_var import AI_DEVICE


class NextControl:
    def __init__(self, action: str, data: any = None):
        # action: blank_to_voice, data: prev_video tensor
        # action: wait, data: None
        # action: fetch, data: None
        # action: switch_image, data: image_path
        # action: perform_action, data: action_switch (str or dict)
        self.action = action
        self.data = data


class VAController:
    def __init__(self, model_runner):
        self.reader = None
        self.recorder = None
        self.rank = 0
        self.world_size = 1
        if dist.is_initialized():
            self.rank = dist.get_rank()
            self.world_size = dist.get_world_size()
        self.target_reader_rank = int(os.getenv("READER_RANK", "0")) % self.world_size
        self.target_recorder_rank = int(os.getenv("RECORDER_RANK", "0")) % self.world_size
        vsr_model = getattr(model_runner, "vsr_model", None)
        self.init_base(model_runner.config, model_runner.input_info, vsr_model is not None)
        self.init_recorder()
        self.init_reader(model_runner)

    def init_base(self, config, input_info, has_vsr_model):
        self.stream_config = getattr(input_info, "stream_config", {})
        logger.info(f"VAController init base with stream config: {self.stream_config}")
        self.audio_path = getattr(input_info, "audio_path", None)
        self.video_path = getattr(input_info, "video_path", None)
        self.output_video_path = input_info.save_result_path
        self.ws_output = None
        self.no_output_audio = False
        if isinstance(self.output_video_path, dict):
            self.no_output_audio = bool(self.output_video_path.get("no_output_audio", False))
            if self.output_video_path.get("type") == "ws":
                self.ws_output = self.output_video_path
                self.output_video_path = "ws://session"
            else:
                self.output_video_path = self.output_video_path.get("data", "")

        self.audio_sr = config.get("audio_sr", 16000)
        self.target_fps = config.get("fps", 16)
        self.max_num_frames = get_input_value(config, "num_frames", 81)
        self.prev_frame_length = config.get("prev_frame_length", 1)

        self.record_fps = config.get("record_fps", self.target_fps)

        self.tgt_h = input_info.size[0]
        self.tgt_w = input_info.size[1]
        self.record_h, self.record_w = self.tgt_h, self.tgt_w
        if "video_super_resolution" in config and has_vsr_model:
            _, _, self.record_w, self.record_h = compute_scaled_and_target_dims(
                self.record_w,
                self.record_h,
                scale=config["video_super_resolution"]["scale"],
                multiple=128,
            )

        # how many frames to publish stream as a batch
        self.slice_frame = config.get("slice_frame", self.prev_frame_length)
        # estimate the max infer seconds, for immediate switch with local omni
        slice_interval = max(1e-5, self.slice_frame / self.record_fps)

        est_max_infer_secs = config.get("est_max_infer_secs", 0.6)
        est_max_switch_image_secs = config.get("est_max_switch_image_secs", 0)
        est_max_switch_action_secs = config.get("est_max_switch_action_secs", 0)

        self.est_infer_end_idx = math.ceil(est_max_infer_secs / slice_interval)
        self.est_switch_image_end_idx = math.ceil(est_max_switch_image_secs / slice_interval)
        self.est_switch_action_end_idx = math.ceil(est_max_switch_action_secs / slice_interval)

        max_end_idx = max(self.est_infer_end_idx, self.est_switch_image_end_idx, self.est_switch_action_end_idx)
        self.min_stay_queue_num = max_end_idx * 2 + 1

        # for seko_talk_ar, the audio_sr is the same as the sample_rate
        self.is_seko_talk_ar = config.get("model_cls") == "seko_talk_ar"
        self.is_minimax_h3_causal = config.get("model_cls") == "minimax_h3_causal"
        if self.is_seko_talk_ar:
            self.latent_per_chunk = config["ar_config"]["num_frame_per_chunk"]
            self.audio_window_secs = config.get("audio_window", 1.0)
            self.look_ahead_secs = config.get("look_ahead", 0.0)
        self.record_audio_sr = self.audio_sr
        if self.is_minimax_h3_causal:
            self.audio_sr = int(config.get("audio_sampling_rate", 32000))
            self.record_audio_sr = int(config.get("target_audio_sampling_rate", 24000))

    def init_recorder(self):
        if not self.output_video_path or self.rank != self.target_recorder_rank:
            return
        logger.info(f"Rank {self.rank} init recorder with: {self.output_video_path}")
        from lightx2v.server.ws.bilibili.config import is_bilibili_input

        if is_bilibili_input(self.stream_config):
            from lightx2v.server.ws.bilibili.recorder import BiliLiveVARecorder

            self.recorder = BiliLiveVARecorder(
                livestream_url=self.output_video_path,
                fps=self.record_fps,
                sample_rate=self.record_audio_sr,
                slice_frame=self.slice_frame,
                prev_frame=self.prev_frame_length,
                stream_config=self.stream_config,
            )
            return
        if self.ws_output is not None:
            from lightx2v.utils.va_recorder_ws import WsVideoChunkRecorder

            self.recorder = WsVideoChunkRecorder(
                fps=self.record_fps,
                sample_rate=self.record_audio_sr,
                slice_frame=self.slice_frame,
                prev_frame=self.prev_frame_length,
                on_output=self.ws_output.get("on_output") or self.ws_output.get("on_chunk"),
                stream_config=self.stream_config,
                chunk_frames=self.ws_output.get("chunk_frames"),
            )
            return
        whip_shared_path = os.getenv("WHIP_SHARED_LIB", None)
        if whip_shared_path and self.output_video_path.startswith("http"):
            from lightx2v.utils.va_recorder_x264 import X264VARecorder

            self.recorder = X264VARecorder(
                whip_shared_path=whip_shared_path,
                livestream_url=self.output_video_path,
                fps=self.record_fps,
                sample_rate=self.record_audio_sr,
                slice_frame=self.slice_frame,
                prev_frame=self.prev_frame_length,
            )
        elif self.no_output_audio:
            from lightx2v.utils.video_recorder import VideoRecorder

            self.recorder = VideoRecorder(
                livestream_url=self.output_video_path,
                fps=self.record_fps,
                slice_frame=self.slice_frame,
                prev_frame=self.prev_frame_length,
            )
        else:
            from lightx2v.utils.va_recorder import VARecorder

            self.recorder = VARecorder(
                livestream_url=self.output_video_path,
                fps=self.record_fps,
                sample_rate=self.record_audio_sr,
                slice_frame=self.slice_frame,
                prev_frame=self.prev_frame_length,
                stream_config=self.stream_config,
            )

    def init_reader(self, model_runner=None):
        if isinstance(self.video_path, dict) and self.video_path.get("type") == "stream":
            from lightx2v.utils.video_reader import VideoOnlyReader

            stride = int(model_runner.config["vae_stride"][0])
            per_chunk = int(model_runner.config["ar_config"]["num_frame_per_chunk"])
            self.reader = VideoOnlyReader(
                rank=self.rank,
                world_size=self.world_size,
                stream_url=self.video_path["data"],
                fps=self.target_fps,
                num_frame=stride * per_chunk,
                height=self.tgt_h,
                width=self.tgt_w,
                target_rank=self.target_reader_rank,
            )
            return

        if not isinstance(self.audio_path, dict):
            return
        from lightx2v.server.ws.bilibili.config import is_bilibili_input

        if is_bilibili_input(self.stream_config):
            from lightx2v.server.ws.bilibili.reader import BiliLiveOmniVAReader

            if not self.is_minimax_h3_causal:
                raise ValueError("Bilibili input currently requires model_cls=minimax_h3_causal")
            self.reader = BiliLiveOmniVAReader(
                rank=self.rank,
                world_size=self.world_size,
                stream_url=self.audio_path.get("data", ""),
                sample_rate=self.audio_sr,
                target_rank=self.target_reader_rank,
                model_runner=model_runner,
                stream_config=self.stream_config,
            )
            return
        audio_type = self.audio_path.get("type")
        segment_duration = self.max_num_frames / self.target_fps
        prev_duration = self.prev_frame_length / self.target_fps
        if audio_type == "ws":
            from lightx2v.utils.va_reader_ws import MinimaxH3CausalWSReader, SekoARWSReader

            if self.is_minimax_h3_causal:
                self.reader = MinimaxH3CausalWSReader(
                    rank=self.rank,
                    world_size=self.world_size,
                    stream_url=self.audio_path.get("data", ""),
                    sample_rate=self.audio_sr,
                    target_rank=self.target_reader_rank,
                    model_runner=model_runner,
                    audio_source=self.audio_path.get("source"),
                    audio_format=self.audio_path.get("audio_format", "pcm_s16le/16000/1"),
                )
                return
            if not self.is_seko_talk_ar:
                raise ValueError("audio_path type=ws currently requires model_cls=seko_talk_ar")
            self.reader = SekoARWSReader(
                rank=self.rank,
                world_size=self.world_size,
                stream_url=self.audio_path.get("data", ""),
                sample_rate=self.audio_sr,
                latent_per_chunk=self.latent_per_chunk,
                audio_window_secs=self.audio_window_secs,
                look_ahead_secs=self.look_ahead_secs,
                video_fps=self.target_fps,
                target_rank=self.target_reader_rank,
                model_runner=model_runner,
                stream_config=self.stream_config,
                audio_source=self.audio_path.get("source"),
            )
            return
        assert audio_type == "stream", f"unexcept audio_path: {self.audio_path}"
        omni_work_dir = os.getenv("OMNI_WORK_DIR", None)
        if omni_work_dir:
            from lightx2v.utils.va_reader_omni import OmniVAReader, SekoAROmniVAReader

            if self.is_seko_talk_ar:
                self.reader = SekoAROmniVAReader(
                    rank=self.rank,
                    world_size=self.world_size,
                    stream_url=self.audio_path["data"],
                    sample_rate=self.audio_sr,
                    latent_per_chunk=self.latent_per_chunk,
                    audio_window_secs=self.audio_window_secs,
                    look_ahead_secs=self.look_ahead_secs,
                    video_fps=self.target_fps,
                    target_rank=self.target_reader_rank,
                    model_runner=model_runner,
                    huoshan_tts_voice_type=self.audio_path.get("huoshan_tts_voice_type", None),
                    stream_config=self.stream_config,
                )
                return

            self.reader = OmniVAReader(
                rank=self.rank,
                world_size=self.world_size,
                stream_url=self.audio_path["data"],
                sample_rate=self.audio_sr,
                segment_duration=segment_duration,
                prev_duration=prev_duration,
                target_rank=self.target_reader_rank,
                model_runner=model_runner,
                huoshan_tts_voice_type=self.audio_path.get("huoshan_tts_voice_type", None),
                stream_config=self.stream_config,
                va_recorder=self.recorder,
            )
        else:
            from lightx2v.utils.va_reader import VAReader

            self.reader = VAReader(
                rank=self.rank,
                world_size=self.world_size,
                stream_url=self.audio_path["data"],
                sample_rate=self.audio_sr,
                segment_duration=segment_duration,
                prev_duration=prev_duration,
                target_rank=self.target_reader_rank,
            )

    def start(self):
        self.reader.start()
        if self.rank == self.target_recorder_rank:
            assert self.recorder is not None, f"recorder is required for stream audio input for rank {self.rank}"
            self.recorder.start(self.record_w, self.record_h)
        if self.world_size > 1:
            dist.barrier()

    def next_control(self, chunk_index=None):
        from lightx2v.utils.va_reader_omni import OmniVAReader
        from lightx2v.utils.video_reader import VideoOnlyReader

        if isinstance(self.reader, (OmniVAReader, VideoOnlyReader)):
            action_control = self.omni_reader_action_control(chunk_index)
            if action_control is not None:
                return action_control
            image_control = self.omni_reader_image_control()
            if image_control is not None:
                return image_control
            return self.omni_reader_next_control()
        return NextControl(action="fetch")

    def before_control(self):
        from lightx2v.utils.va_reader_omni import OmniVAReader
        from lightx2v.utils.video_reader import VideoOnlyReader

        if isinstance(self.reader, (OmniVAReader, VideoOnlyReader)):
            self.len_tensor = torch.tensor([0], dtype=torch.int32, device=AI_DEVICE)
            self.flag_tensor = torch.tensor([0], dtype=torch.int32, device=AI_DEVICE)
            if self.is_seko_talk_ar or self.is_minimax_h3_causal:
                self.prev_tensor = torch.zeros((1, 1, self.prev_frame_length), dtype=torch.int64, device=AI_DEVICE)
                return
            self.prev_tensor = torch.zeros((1, 3, self.prev_frame_length, self.tgt_h, self.tgt_w), dtype=torch.float, device=AI_DEVICE)

    def truncate_buffer(self, size: int, prefix: str):
        # truncate the stream buffer to keep the max infer time length
        # and broadcast the prev video tensor to all ranks
        if self.rank == self.target_recorder_rank:
            logger.warning(f"runner recv {prefix}, truncate stream buffer")
            video_tensor = self.recorder.truncate_stream_buffer(self.est_infer_end_idx)
            if video_tensor is not None:
                self.flag_tensor.fill_(1)
                self.prev_tensor.copy_(video_tensor)
            else:
                self.flag_tensor.fill_(0)
        if self.world_size > 1:
            dist.broadcast(self.flag_tensor, src=self.target_recorder_rank)
        if self.flag_tensor.item() == 1:
            if self.world_size > 1:
                dist.broadcast(self.prev_tensor, src=self.target_recorder_rank)
            return True

    def omni_reader_next_control(self):
        immediate_switch = self.reader.get_immediate_switch()
        if immediate_switch == 1:
            ret = self.truncate_buffer(self.est_infer_end_idx, "immediate switch")
            if ret:
                return NextControl(action="blank_to_voice", data=self.prev_tensor)
        else:
            # get the length of stream buffer, broadcast to all ranks
            if self.rank == self.target_recorder_rank:
                stream_buffer_length = self.recorder.get_buffer_stream_size()
                self.len_tensor.fill_(int(stream_buffer_length))
            if self.world_size > 1:
                dist.broadcast(self.len_tensor, src=self.target_recorder_rank)
            buffer_length = self.len_tensor.item()
            # stream buffer is enough, skip infer
            if buffer_length >= self.min_stay_queue_num:
                return NextControl(action="wait")
        return NextControl(action="fetch")

    def omni_reader_image_control(self):
        image_switch = self.reader.get_image_switch()
        if not image_switch:
            return None
        if self.is_minimax_h3_causal:
            # H3 validates the reference collectively on all ranks.
            return NextControl(action="switch_image", data=image_switch)
        if not os.path.exists(image_switch):
            logger.warning(f"Switch image path {image_switch} does not exist")
            return None
        # self.truncate_buffer(self.est_switch_image_end_idx + self.est_infer_end_idx, "image switch")
        return NextControl(action="switch_image", data=image_switch)

    def omni_reader_action_control(self, chunk_index=None):
        action_switch = self.reader.get_action_switch() if chunk_index is None else self.reader.get_action_switch(chunk_index)
        if not action_switch:
            return None
        # self.truncate_buffer(self.est_switch_action_end_idx + self.est_infer_end_idx, "action switch")
        return NextControl(action="perform_action", data=action_switch)

    def pub_livestream(self, images: torch.Tensor, audios: torch.Tensor, gen_video: torch.Tensor, valid_duration=1e9):
        if self.recorder.realtime:
            self.recorder.buffer_stream(images, audios, gen_video, valid_duration=valid_duration)
        else:
            self.recorder.pub_livestream(images, audios)

    def clear(self):
        self.len_tensor = None
        self.flag_tensor = None
        self.prev_tensor = None
        if self.reader is not None:
            try:
                self.reader.stop()
            except Exception as e:
                logger.warning(f"Error stopping reader: {e}")
            self.reader = None
        if self.recorder is not None:
            try:
                self.recorder.stop()
            except Exception as e:
                logger.warning(f"Error stopping recorder: {e}")
            self.recorder = None

    def __del__(self):
        self.clear()
