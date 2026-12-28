import asyncio
import gc
import io
import json
import math
import os
import queue
import tempfile
import threading
import traceback
import wave
from typing import Optional

import torch
from PIL import Image
from loguru import logger

from lightx2v.server.ws.bilibili.config import DEFAULT_IDLE_PROMPT, BilibiliConfig, is_bilibili_input
from lightx2v.server.ws.protocol import (
    AudioChunk,
    ClientMessage,
    Start,
    error_message,
    event_message,
    video_message,
    video_start_message,
)
from lightx2v.utils.va_reader_ws import WsAudioSource, parse_pcm_audio_format
from lightx2v.utils.va_text_source_ws import RefA2AVWsTextSource

ASPECT_RATIOS = {
    "480p": {
        "1:1": [480, 480],
        "16:9": [352, 640],
        "9:16": [640, 352],
    },
    "720p": {
        "1:1": [704, 704],
        "16:9": [704, 1280],
        "9:16": [1280, 704],
    },
}
WS_SEND_TIMEOUT_S = 10.0
DEFAULT_RESOLUTION = "480p"
DEFAULT_ASPECT_RATIO = "16:9"
DEFAULT_SET_PROMPT_DURATION = float(os.getenv("SET_PROMPT_DURATION", "3"))


async def send_with_timeout(websocket, data):
    await asyncio.wait_for(websocket.send_bytes(data), timeout=WS_SEND_TIMEOUT_S)


def resolve_set_prompt_duration(value) -> float:
    # -1: hold until next SetPrompt; 0: server default; >0: client duration
    duration = float(value)
    if duration == 0:
        duration = DEFAULT_SET_PROMPT_DURATION
    if math.isfinite(duration) and (duration == -1 or duration > 0):
        return duration
    raise ValueError(f"SetPrompt.duration must be finite and resolve to -1 or > 0 (0 selects the server default), got {duration}")


def _parse_ratio_shapes(resolution: str, ratios: dict) -> dict:
    if not isinstance(ratios, dict) or not ratios:
        raise ValueError(f"resolution {resolution!r} must map to a non-empty aspect_ratio object")
    parsed = {}
    for ratio, shape in ratios.items():
        if not isinstance(ratio, str):
            raise ValueError(f"aspect ratio key must be str, got {type(ratio).__name__}: {ratio}")
        if not (isinstance(shape, list) and len(shape) == 2):
            raise ValueError(f"{resolution}/{ratio} must map to [height, width], got {shape}")
        height, width = shape
        if not isinstance(height, int) or not isinstance(width, int) or height <= 0 or width <= 0:
            raise ValueError(f"{resolution}/{ratio} must map to positive integer [height, width], got {shape}")
        parsed[ratio] = [height, width]
    return parsed


def parse_aspect_ratios(value: str) -> dict:
    data = json.loads(value)
    if not isinstance(data, dict) or not data:
        raise ValueError("aspect_ratios must be a non-empty JSON object")
    parsed = {}
    for resolution, ratios in data.items():
        if not isinstance(resolution, str) or not resolution.strip():
            raise ValueError(f"resolution key must be a non-empty str, got {resolution!r}")
        parsed[resolution.strip()] = _parse_ratio_shapes(resolution.strip(), ratios)
    return parsed


DEFAULT_PROMPT = "The video features a person is saying something."
DEFAULT_NEGATIVE_PROMPT = "镜头晃动，色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
URL_PREFIXES = ("http://", "https://", "rtmp://")


def resolve_aspect_ratio(value: str, resolution: Optional[str] = None) -> tuple[str, list[int]]:
    res = (resolution or DEFAULT_RESOLUTION).strip()
    if res not in ASPECT_RATIOS:
        raise ValueError(f"invalid resolution {res!r}, valid: {list(ASPECT_RATIOS)}")
    ratios = ASPECT_RATIOS[res]
    ar = (value or DEFAULT_ASPECT_RATIO).strip()
    if ar not in ratios:
        raise ValueError(f"invalid aspect_ratio {ar!r} for resolution {res!r}, valid: {list(ratios)}")
    return ar, list(ratios[ar])


def uses_video_input(runner, task) -> bool:
    fields = runner.get_supported_request_fields(task)
    return "video_path" in fields and "audio_path" not in fields


def uses_no_output_audio(runner) -> bool:
    return "edenlive" in str(runner.config.get("model_cls", ""))


def parse_stream_config(config_json, runner, task) -> dict:
    config = dict(config_json or {})
    output_url = config.get("output_url")
    if output_url is not None and (not isinstance(output_url, str) or not output_url.startswith(URL_PREFIXES)):
        raise ValueError("config_json.output_url must start with http://, https://, or rtmp://")
    input_url = config.get("input_url")
    if input_url is not None and (not isinstance(input_url, str) or not input_url.startswith(URL_PREFIXES)):
        raise ValueError("config_json.input_url must start with http:// or https://")
    if "resolution" in config:
        resolution = config["resolution"]
        if not isinstance(resolution, str) or not resolution.strip():
            raise ValueError("config_json.resolution must be a non-empty string")
        resolution = resolution.strip()
        if resolution not in ASPECT_RATIOS:
            raise ValueError(f"invalid resolution {resolution!r}, valid: {list(ASPECT_RATIOS)}")
        config["resolution"] = resolution
    if runner.config.get("model_cls") == "minimax_h3_causal" and task == "refa2av":
        reference_audio = config.get("reference_audio_path")
        if not isinstance(reference_audio, str) or not reference_audio.strip():
            raise ValueError("RefA2AV live input requires Start.audio_data or config_json.reference_audio_path on the server")
    config["video_input"] = uses_video_input(runner, task)
    config["no_output_audio"] = uses_no_output_audio(runner)
    if is_bilibili_input(config):
        config.setdefault("idle_prompt", DEFAULT_IDLE_PROMPT)
        if runner.config.get("model_cls") != "minimax_h3_causal":
            raise ValueError("Bilibili input requires model_cls=minimax_h3_causal")
        if not output_url:
            raise ValueError("Bilibili input requires config_json.output_url (RTMP or HTTP(S) WHIP)")
    if config["video_input"]:
        if not config.get("input_url"):
            raise ValueError("config_json.input_url is required")
        if not config.get("output_url"):
            raise ValueError("config_json.output_url is required")
    return config


def apply_run_input(
    input_info,
    *,
    prompt,
    negative_prompt,
    image_path,
    size,
    audio_source=None,
    video_source=None,
    on_output=None,
    init_video_slots=None,
    chunk_frames=8,
    stream_config=None,
):
    stream_config = dict(stream_config or {})

    # 模型为视频输入
    if stream_config.get("video_input"):
        input_key = "video_path"
        source = video_source
    else:
        input_key = "audio_path"
        source = audio_source

    # 输入是 stream url 时，使用 stream 类型
    input_url = stream_config.get("input_url")
    if input_url:
        input_path = {"type": "stream", "data": input_url}
    elif source:
        input_path = {"type": "ws", "source": source}
    else:
        input_path = {"type": "ws"}

    # 输出是 stream url 时，使用 stream 类型
    output_url = stream_config.get("output_url")
    if output_url:
        no_output_audio = bool(stream_config.get("no_output_audio", False))
        save_result_path = {"type": "stream", "data": output_url, "no_output_audio": no_output_audio}
    elif on_output is not None:
        save_result_path = {
            "type": "ws",
            "on_output": on_output,
            "init_video_slots": init_video_slots,
            "chunk_frames": int(chunk_frames or 8),
        }
    else:
        save_result_path = {"type": "ws"}

    # 设置 seed 会导致片段间有雪花点，因此暂不设置 seed
    input_info.update(
        {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "size": size,
            "image_path": image_path,
            input_key: input_path,
            "save_result_path": save_result_path,
            "stream_config": stream_config,
        }
    )


class RunnerThread(threading.Thread):
    def __init__(self, loop, future, run_func, rank, *args, **kwargs):
        super().__init__(daemon=True)
        self.loop = loop
        self.future = future
        self.run_func = run_func
        self.args = args
        self.kwargs = kwargs
        self.rank = rank

    def run(self):
        status = False
        err = ""
        try:
            if torch.cuda.is_available():
                torch.cuda.set_device(self.rank if torch.cuda.device_count() > 1 else torch.cuda.current_device())
            gc.collect()
            with torch.inference_mode():
                self.run_func(*self.args, **self.kwargs)
            status = True
        except Exception:
            logger.error(f"Rank {self.rank} pipeline failed: {traceback.format_exc()}")
        finally:
            gc.collect()

            async def set_future_result():
                if not self.future.done():
                    self.future.set_result((status, err))

            asyncio.run_coroutine_threadsafe(set_future_result(), self.loop)


def launch_pipeline(runner, input_info, rank: int, loop: asyncio.AbstractEventLoop):
    if not hasattr(runner, "stop_signal"):
        runner.stop_signal = False
    if not hasattr(runner, "can_pause"):
        runner.can_pause = False
    if not hasattr(runner, "pause_signal"):
        runner.pause_signal = False
    runner.stop_signal = False
    future = loop.create_future()
    device_rank = rank if torch.cuda.is_available() else 0
    thread = RunnerThread(loop, future, runner.run_pipeline, device_rank, input_info)
    thread.start()
    return thread, future


async def join_pipeline(thread, future, rank: int, timeout: float = 5):
    if future is not None and not future.done():
        try:
            await future
        except Exception:
            logger.warning(f"Rank {rank} wait pipeline future failed: {traceback.format_exc()}")
    if thread is not None and thread.is_alive():
        thread.join(timeout=timeout)
    if thread is not None and thread.is_alive():
        logger.error(f"Rank {rank} pipeline thread still running after join")
        return False
    return True


def _image_suffix(image_fromat: str) -> str:
    fmt = (image_fromat or "jpg").lower().lstrip(".")
    if fmt in ("jpg", "jpeg"):
        return ".jpg"
    if fmt == "png":
        return ".png"
    if fmt in ("webp", "bmp"):
        return f".{fmt}"
    return ".jpg"


class LiveSession:
    def __init__(self, runner, input_info, rank: int, loop: asyncio.AbstractEventLoop):
        self.runner = runner
        self.input_info = input_info
        self.rank = rank
        self.loop = loop
        self.audio_source: Optional[WsAudioSource] = None
        self.video_source = None
        self.video_queue: queue.Queue = queue.Queue()
        self.video_slots = None
        self.thread: Optional[RunnerThread] = None
        self.future: Optional[asyncio.Future] = None
        self.tmp_dir = None
        self.request_id = ""
        self.stream_config = {}
        self.video_input = False
        self.bilibili_input = False

    def _init_video_slots(self, capacity):
        self.video_slots = threading.BoundedSemaphore(capacity)
        return self.video_slots

    def _on_output(self, item):
        self.video_queue.put(item)

    def apply_start(self, start: Start) -> dict:
        parse_pcm_audio_format(start.audio_format or "pcm_s16le/16000/1")
        images = start.image_data or []
        if not images or not images[0]:
            raise ValueError("Start.image_data is required")

        self.audio_source = None
        self.video_source = None
        self.request_id = start.request_id or "ws-session"
        config_json = dict(start.config_json or {})
        audio_data = list(start.audio_data)
        if audio_data:
            if self.runner.config.get("model_cls") != "minimax_h3_causal" or self.input_info.task != "refa2av":
                raise ValueError("Start.audio_data requires minimax_h3_causal task=refa2av")
            if len(audio_data) != 1 or not audio_data[0]:
                raise ValueError("Start.audio_data must contain exactly one nonempty WAV voice reference")
            try:
                with wave.open(io.BytesIO(audio_data[0]), "rb") as audio:
                    frames = audio.getnframes()
                    if frames < 1 or audio.getframerate() <= 0 or len(audio.readframes(frames)) != frames * audio.getnchannels() * audio.getsampwidth():
                        raise ValueError("empty or incomplete WAV")
            except (wave.Error, EOFError, ValueError) as exc:
                raise ValueError("Start.audio_data must contain a complete, nonempty PCM WAV file") from exc
            self.tmp_dir = tempfile.TemporaryDirectory(prefix="lightx2v_ws_voice_")
            audio_path = os.path.join(self.tmp_dir.name, "voice_reference.wav")
            with open(audio_path, "wb") as audio_file:
                audio_file.write(audio_data[0])
            config_json["reference_audio_path"] = audio_path
        self.stream_config = parse_stream_config(config_json, self.runner, self.input_info.task)
        self.video_input = self.stream_config["video_input"]
        self.bilibili_input = is_bilibili_input(self.stream_config)
        logger.info(f"Rank {self.rank} stream_config: {self.stream_config}")
        if self.tmp_dir is None:
            self.tmp_dir = tempfile.TemporaryDirectory(prefix="lightx2v_ws_")
        image_path = os.path.join(self.tmp_dir.name, f"ref{_image_suffix(start.image_fromat)}")
        with open(image_path, "wb") as f:
            f.write(images[0])

        prompt = start.prompt or DEFAULT_PROMPT
        negative_prompt = start.negative_prompt or DEFAULT_NEGATIVE_PROMPT
        seed = int(start.seed or 42)
        _, size = resolve_aspect_ratio(start.aspect_ratio, self.stream_config.get("resolution"))

        world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
        if self.bilibili_input or (not self.video_input and not self.stream_config.get("input_url")):
            if int(os.getenv("READER_RANK", "0")) % world_size != self.rank:
                raise ValueError("WS control input requires READER_RANK to match the websocket server rank (WORKER_RANK)")
        if self.sends_ws_output and int(os.getenv("RECORDER_RANK", "0")) % world_size != self.rank:
            raise ValueError("WS output requires RECORDER_RANK to match the websocket server rank (WORKER_RANK)")
        if self.bilibili_input:
            # Fail configuration checks before broadcasting work to the other ranks.
            # Only serializable settings travel to the reader; it owns the adapter.
            BilibiliConfig.from_env(self.stream_config, requires_tts=self.input_info.task != "refa2av")
        elif not self.video_input:
            seg_duration = 1.0
            try:
                fps = float(self.runner.config.get("target_fps", 16))
                latent_per_chunk = int(self.runner.config.get("ar_config", {}).get("num_frame_per_chunk", 3))
                look_ahead = float(self.runner.config.get("look_ahead", 0.0))
                seg_duration = ((latent_per_chunk - 1) * 4 + 1) / fps + look_ahead
            except Exception:
                pass

            source_cls = RefA2AVWsTextSource if self.supports_text_input else WsAudioSource
            self.audio_source = source_cls(
                seg_duration=seg_duration,
                sample_rate=int(self.runner.config.get("audio_sr", 16000)),
                audio_format=start.audio_format or "pcm_s16le/16000/1",
                model_runner=self.runner,
            )

        apply_run_input(
            self.input_info,
            prompt=prompt,
            negative_prompt=negative_prompt,
            image_path=image_path,
            size=size,
            audio_source=self.audio_source,
            video_source=self.video_source,
            on_output=self._on_output,
            init_video_slots=self._init_video_slots,
            chunk_frames=start.chunk_frames,
            stream_config=self.stream_config,
        )
        logger.info(f"Rank {self.rank} input_info: {self.input_info}")
        return {
            "op": "run",
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            # "seed": seed,
            "image_path": image_path,
            "size": size,
            "stream_config": self.stream_config,
        }

    @property
    def sends_ws_output(self):
        return not self.stream_config.get("output_url")

    @property
    def has_input(self) -> bool:
        return self.video_input or self.bilibili_input or self.audio_source is not None

    @property
    def supports_text_input(self) -> bool:
        return self.runner.config.get("model_cls") == "minimax_h3_causal" and self.input_info.task == "refa2av" and not self.stream_config.get("input_url")

    def _live_reader(self):
        return getattr(getattr(self.runner, "va_controller", None), "reader", None)

    def _control_target(self):
        target = self._live_reader() if self.bilibili_input else self.audio_source
        if target is None:
            raise RuntimeError("Live input is not ready")
        return target

    def start_pipeline(self):
        self.thread, self.future = launch_pipeline(self.runner, self.input_info, self.rank, self.loop)

    def _set_image(self, message, target):
        if self.runner.config.get("model_cls") != "minimax_h3_causal":
            raise ValueError("SetImage currently requires minimax_h3_causal")
        handler = getattr(target, "on_image_switch", None)
        if handler is None:
            raise ValueError("Live input does not support SetImage")
        if self.tmp_dir is None:
            raise RuntimeError("session not started")
        data = message.image_data
        if not data:
            if not message.global_prompt.strip():
                raise ValueError("SetImage requires image_data or a nonempty global_prompt")
            handler("", command_id=message.command_id, global_prompt=message.global_prompt)
            return
        try:
            with Image.open(io.BytesIO(data)) as image:
                image.load()
                image_format = message.image_format or image.format
        except Exception as exc:
            raise ValueError("SetImage.image_data must contain a valid image") from exc
        with tempfile.NamedTemporaryFile(prefix="ref_switch_", suffix=_image_suffix(image_format), dir=self.tmp_dir.name, delete=False) as image_file:
            image_file.write(data)
            image_path = image_file.name
        try:
            handler(image_path, command_id=message.command_id, global_prompt=message.global_prompt)
        except Exception:
            os.unlink(image_path)
            raise

    def handle_client_body(self, msg: ClientMessage):
        which = msg.which()
        if which in {"text_start", "text", "text_end"} and not self.supports_text_input:
            raise ValueError("Text messages require minimax_h3_causal RefA2AV with WebSocket input")
        if self.video_input:
            logger.info(f"Rank {self.rank} ignore {which} during video input session")
            return
        if which in {"audio_start", "audio", "audio_end"} and (self.bilibili_input or self.input_info.task == "refa2av"):
            raise ValueError("This session generates audio on the server; client audio messages are disabled")
        target = self._control_target()
        if which == "audio_start":
            target.on_audio_start()
        elif which == "audio":
            chunk: AudioChunk = msg.audio
            target.on_audio_chunk(chunk.data, chunk.sequence)
        elif which == "audio_end":
            target.on_audio_end()
        elif which == "text_start":
            target.on_text_start()
        elif which == "text":
            text = msg.text
            target.on_text_chunk(
                text.text,
                prompt_template=text.prompt_template,
                word_per_5chunk=text.word_per_5chunk if text.HasField("word_per_5chunk") else None,
                command_id=text.command_id,
            )
        elif which == "text_end":
            target.on_text_end()
        elif which == "interrupt":
            target.on_clear_audio(msg.interrupt.reason, command_id=msg.interrupt.command_id)
        elif which == "set_image":
            self._set_image(msg.set_image, target)
        elif which == "set_prompt":
            prompt = msg.set_prompt.prompt
            duration = resolve_set_prompt_duration(msg.set_prompt.duration)
            if not prompt.strip():
                raise ValueError("SetPrompt.prompt must be nonempty")
            target.on_action_switch(prompt, duration, command_id=msg.set_prompt.command_id)
        else:
            raise ValueError(f"unexpected client message {which}")

    def request_stop(self):
        self.runner.stop_signal = True

    async def wait_started(self, timeout: float = 120.0):
        if self.video_input:
            return
        if self.audio_source is None and not self.bilibili_input:
            raise RuntimeError("session not started")
        deadline = self.loop.time() + timeout
        while True:
            if self.future is not None and self.future.done():
                status, _ = self.future.result()
                raise RuntimeError("pipeline exited before the reader started (status=%s)" % status)
            target = self._live_reader() if self.bilibili_input else self.audio_source
            event = getattr(target, "started_event", None)
            if event is not None and event.is_set():
                return
            if self.loop.time() >= deadline:
                raise TimeoutError("reader did not start in time")
            await asyncio.sleep(0.05)

    async def watch_pipeline(self, websocket):
        status, _ = await asyncio.shield(self.future)
        if not status:
            await send_with_timeout(websocket, error_message("pipeline_failed", "Live pipeline failed; check server logs", True, request_id=self.request_id))

    async def pump_video(self, websocket):
        while True:
            item = await asyncio.to_thread(self.video_queue.get)
            kind = item[0]
            if kind == "video_start":
                _, width, height = item
                await send_with_timeout(websocket, video_start_message(width, height))
            elif kind == "video":
                _, seq, audio_data, video_data = item
                await send_with_timeout(websocket, video_message(seq, audio_data, video_data))
                if self.video_slots is not None:
                    self.video_slots.release()
            elif kind == "event":
                _, event_type, message, command_id = item
                await send_with_timeout(websocket, event_message(event_type, message, request_id=self.request_id, command_id=command_id))
            elif kind == "error":
                _, code, message, command_id = item
                await send_with_timeout(websocket, error_message(code, message, False, request_id=self.request_id, command_id=command_id))
            elif kind == "done":
                if not item[1]:
                    await send_with_timeout(websocket, error_message("pipeline_failed", "Live pipeline failed; check server logs", True, request_id=self.request_id))
                return

    def mark_pipeline_done(self, status: bool, err: str):
        self.video_queue.put(("done", status, err))

    async def stop_and_join(self):
        self.request_stop()
        if not await join_pipeline(self.thread, self.future, self.rank):
            return False
        logger.info("pipeline stopped")
        return True

    def close(self):
        if self.tmp_dir is not None:
            try:
                self.tmp_dir.cleanup()
            except Exception:
                pass
            self.tmp_dir = None
        self.audio_source = None
        self.video_source = None
