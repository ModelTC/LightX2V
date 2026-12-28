import math
import os
from dataclasses import dataclass

import torch
import torch.distributed as dist
from loguru import logger

from lightx2v.common.request import get_input_value
from lightx2v.utils.parallel import get_rank_and_world_size
from lightx2v_platform.base.global_var import AI_DEVICE


@dataclass
class NextControl:
    action: str
    data: torch.Tensor | str | None = None


def get_recorder_rank(world_size):
    return int(os.getenv("RECORDER_RANK", "0")) % world_size


class VAController:
    def __init__(self, model_runner):
        self.reader = None
        self.recorder = None
        self.use_omni = False
        self.rank, self.world_size = get_rank_and_world_size()
        self.target_recorder_rank = get_recorder_rank(self.world_size)

        config = model_runner.config
        input_info = model_runner.input_info
        self.is_seko_talk_ar = config.get("model_cls") == "seko_talk_ar"
        self.output_video_path = input_info.save_result_path
        if isinstance(self.output_video_path, dict):
            self.output_video_path = self.output_video_path["data"]

        self.audio_sr = config.get("audio_sr", 16000)
        self.target_fps = config.get("fps", 16)
        self.prev_frame_length = config.get("prev_frame_length", 5)
        self.record_fps = config.get("record_fps", self.target_fps)
        self.slice_frame = config.get("slice_frame", self.prev_frame_length)
        self.tgt_h, self.tgt_w = input_info.size
        self.record_h, self.record_w = self.tgt_h, self.tgt_w
        if "video_super_resolution" in config and model_runner.vsr_model is not None:
            from lightx2v.models.runners.vsr.vsr_wrapper import compute_scaled_and_target_dims

            _, _, self.record_w, self.record_h = compute_scaled_and_target_dims(
                self.record_w,
                self.record_h,
                scale=config["video_super_resolution"]["scale"],
                multiple=128,
            )

        self.init_recorder()
        self.init_reader(model_runner)

    def init_recorder(self):
        if not self.output_video_path or self.rank != self.target_recorder_rank:
            return
        logger.info(f"Rank {self.rank} init recorder with: {self.output_video_path}")
        recorder_args = dict(
            livestream_url=self.output_video_path,
            fps=self.record_fps,
            sample_rate=self.audio_sr,
            slice_frame=self.slice_frame,
            prev_frame=self.prev_frame_length,
        )
        whip_shared_path = os.getenv("WHIP_SHARED_LIB")
        if whip_shared_path and self.output_video_path.startswith("http"):
            from lightx2v.models.runners.wan.va_recorder_x264 import X264VARecorder

            self.recorder = X264VARecorder(whip_shared_path=whip_shared_path, **recorder_args)
        else:
            from lightx2v.models.runners.wan.va_recorder import VARecorder

            self.recorder = VARecorder(**recorder_args)

    def init_reader(self, model_runner):
        audio_path = model_runner.input_info.audio_path
        if not isinstance(audio_path, dict):
            return
        assert audio_path["type"] == "stream", f"Unexpected audio_path: {audio_path}"
        config = model_runner.config
        reader_args = dict(
            rank=self.rank,
            world_size=self.world_size,
            stream_url=audio_path["data"],
            sample_rate=self.audio_sr,
            target_rank=int(os.getenv("READER_RANK", "0")) % self.world_size,
        )
        if os.getenv("OMNI_WORK_DIR"):
            from lightx2v.models.runners.wan.va_reader_omni import OmniVAReader, SekoAROmniVAReader

            self.use_omni = True
            # Keep enough queued slices to cover inference or an Omni switch.
            slice_interval = max(1e-5, self.slice_frame / self.record_fps)
            self.est_infer_end_idx = math.ceil(config.get("est_max_infer_secs", 0.6) / slice_interval)
            self.est_switch_image_end_idx = math.ceil(config.get("est_max_switch_image_secs", 0) / slice_interval)
            self.est_switch_action_end_idx = math.ceil(config.get("est_max_switch_action_secs", 0) / slice_interval)
            self.min_stay_queue_num = max(self.est_infer_end_idx, self.est_switch_image_end_idx, self.est_switch_action_end_idx) * 2 + 1

            reader_args["model_runner"] = model_runner
            if self.is_seko_talk_ar:
                self.reader = SekoAROmniVAReader(**reader_args, video_fps=self.target_fps)
                return
            reader_class = OmniVAReader
        else:
            if self.is_seko_talk_ar:
                raise ValueError("seko_talk_ar streaming audio requires OMNI_WORK_DIR to provide latent audio chunks.")
            from lightx2v.models.runners.wan.va_reader import VAReader

            reader_class = VAReader

        self.reader = reader_class(
            **reader_args,
            segment_duration=get_input_value(config, "num_frames", 81) / self.target_fps,
            prev_duration=self.prev_frame_length / self.target_fps,
        )

    def start(self):
        self.reader.start()
        if self.rank == self.target_recorder_rank:
            assert self.recorder is not None, f"recorder is required for stream audio input for rank {self.rank}"
            self.recorder.start(self.record_w, self.record_h)

    def next_control(self):
        if not self.use_omni:
            return NextControl(action="fetch")
        return self.omni_reader_action_control() or self.omni_reader_image_control() or self.omni_reader_next_control()

    def before_control(self):
        if not self.use_omni:
            return
        self.len_tensor = torch.zeros(1, dtype=torch.int32, device=AI_DEVICE)
        self.flag_tensor = torch.zeros(1, dtype=torch.int32, device=AI_DEVICE)
        if self.is_seko_talk_ar:
            self.prev_tensor = torch.full((1, 1, self.prev_frame_length), -1, dtype=torch.int64, device=AI_DEVICE)
        else:
            self.prev_tensor = torch.zeros((1, 3, self.prev_frame_length, self.tgt_h, self.tgt_w), dtype=torch.float, device=AI_DEVICE)

    def omni_reader_next_control(self):
        immediate_switch = self.reader.get_immediate_switch()
        if immediate_switch == 1:
            # truncate the stream buffer to keep the max infer time length
            # and broadcast the prev video tensor to all ranks
            if self.rank == self.target_recorder_rank:
                logger.warning(f"runner recv immediate switch, truncate stream buffer")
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
                return NextControl(action="blank_to_voice", data=self.prev_tensor)
        else:
            # get the length of stream buffer, broadcast to all ranks
            if self.rank == self.target_recorder_rank:
                stream_buffer_length = self.recorder.get_buffer_stream_size()
                self.len_tensor.copy_(stream_buffer_length)
            if self.world_size > 1:
                dist.broadcast(self.len_tensor, src=self.target_recorder_rank)
            buffer_length = self.len_tensor.item()
            # stream buffer is enough, skip infer
            if buffer_length >= self.min_stay_queue_num:
                return NextControl(action="wait")
        return NextControl(action="fetch")

    def omni_reader_image_control(self):
        image_switch = self.reader.get_image_switch()
        if not isinstance(image_switch, str) or len(image_switch) == 0:
            return None
        if not os.path.exists(image_switch):
            logger.warning(f"Switch image path {image_switch} does not exist")
            return None
        # truncate the stream buffer to keep the max infer time length
        if self.rank == self.target_recorder_rank:
            logger.warning(f"runner recv image switch, truncate stream buffer")
            self.recorder.truncate_stream_buffer(self.est_switch_image_end_idx)
        return NextControl(action="switch_image", data=image_switch)

    def omni_reader_action_control(self):
        action_switch = self.reader.get_action_switch()
        if not isinstance(action_switch, str) or len(action_switch) == 0:
            return None
        # truncate the stream buffer to keep the max infer time length
        if self.rank == self.target_recorder_rank:
            logger.warning(f"runner recv action switch, truncate stream buffer")
            self.recorder.truncate_stream_buffer(self.est_switch_action_end_idx)
        return NextControl(action="perform_action", data=action_switch)

    def pub_livestream(self, images: torch.Tensor, audios: torch.Tensor, gen_video: torch.Tensor, valid_duration=1e9):
        if self.recorder.realtime:
            self.recorder.buffer_stream(images, audios, gen_video, valid_duration=valid_duration)
        else:
            self.recorder.pub_livestream(images, audios)

    def clear(self, *, success=True):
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
            recorder, self.recorder = self.recorder, None
            if success:
                recorder.stop()
            else:
                recorder.abort()

    def __del__(self):
        self.clear(success=False)
