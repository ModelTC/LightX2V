"""Shared LightX2V task client for image edits and full-song voice conversion."""

import asyncio
import base64
import io
import time
import uuid
from contextlib import asynccontextmanager, contextmanager, nullcontext
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from functools import cached_property
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import aiohttp
from loguru import logger

from .config import BilibiliConfig
from .logging_utils import log_preview

SONG_MODEL = "YingMusic"
SONG_TIMEOUT = 600
MAX_SONG_BYTES = 512 * 1024 * 1024


@dataclass
class _TaskAPI:
    base_url: str
    api_key: str = field(repr=False)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    next_request_at: float = 0.0


class ImageTaskClient:
    REQUEST_INTERVAL = 0.1
    MAX_RATE_LIMIT_RETRIES = 3

    def __init__(self, session: aiohttp.ClientSession, config: BilibiliConfig, output_dir: str):
        self.session = session
        self.config = config
        self.output_dir = Path(output_dir)

    @cached_property
    def _image_api(self) -> _TaskAPI:
        return _TaskAPI(self.config.image_base_url, self.config.image_api_key)

    @cached_property
    def _m2m_api(self) -> _TaskAPI:
        image = self._image_api
        base_url = self.config.m2m_base_url or image.base_url
        api_key = self.config.m2m_api_key or image.api_key
        # Only requests using the same service and credentials share a rate limit.
        if base_url == image.base_url and api_key == image.api_key:
            return image
        return _TaskAPI(base_url, api_key)

    @property
    def enabled(self) -> bool:
        return bool(self._image_api.base_url and self._image_api.api_key)

    @property
    def m2m_enabled(self) -> bool:
        return bool(self._m2m_api.base_url and self._m2m_api.api_key)

    async def _json(self, method, path, *, api, **kwargs):
        async with self._request(method, api.base_url + path, api=api, **kwargs) as response:
            return await response.json()

    @asynccontextmanager
    async def _request(self, method, url, *, api: _TaskAPI, task="", log_request=True, headers=None, timeout=30, data_factory=None, **kwargs):
        headers = dict(headers or {})
        parts = urlsplit(url)
        # Download paths and query strings can contain signed credentials.
        origin = f"{parts.scheme}://{parts.netloc.rsplit('@', 1)[-1]}"
        safe_url = log_preview(origin + (parts.path if task else ""), self.config)
        if parts[:2] == urlsplit(api.base_url)[:2]:
            headers["Authorization"] = "Bearer " + api.api_key
        if method == "POST":
            logger.info("[Bili] LightX2V 提交任务 | task={} | method={} | url={}", task, method, safe_url)
        elif not task:
            logger.debug("[Bili] LightX2V 下载结果 | method={} | origin={}", method, safe_url)
        elif log_request:
            logger.debug("[Bili] LightX2V 请求 | task={} | method={} | url={}", task, method, safe_url)
        for attempt in range(self.MAX_RATE_LIMIT_RETRIES + 1):
            async with api.lock:
                wait = api.next_request_at - time.monotonic()
                if wait > 0:
                    await asyncio.sleep(wait)
                delay = self.REQUEST_INTERVAL
                try:
                    with data_factory() if data_factory else nullcontext() as data:
                        async with self.session.request(method, url, headers=headers, timeout=aiohttp.ClientTimeout(total=timeout), data=data, **kwargs) as response:
                            if response.status == 429 and attempt < self.MAX_RATE_LIMIT_RETRIES:
                                delay = self._retry_delay(response.headers.get("Retry-After"), attempt)
                                logger.warning("[Bili] 服务请求限流 | retry={}/{} | wait={:.2f}s | url={}", attempt + 1, self.MAX_RATE_LIMIT_RETRIES, delay, safe_url)
                                continue
                            if response.status != 200:
                                logger.warning("[Bili] LightX2V 请求失败 | method={} | status={} | url={}", method, response.status, safe_url)
                                raise RuntimeError("LightX2V task service failed (HTTP %s)" % response.status)
                            yield response
                            return
                finally:
                    api.next_request_at = time.monotonic() + delay

    @classmethod
    def _retry_delay(cls, retry_after: str | None, attempt: int) -> float:
        try:
            delay = float(retry_after)
        except (TypeError, ValueError):
            try:
                delay = parsedate_to_datetime(retry_after).timestamp() - time.time()
            except (TypeError, ValueError, OverflowError):
                delay = 0.5 * 2**attempt
        return max(cls.REQUEST_INTERVAL, delay)

    async def task_result_url(self, output_name: str | None = None, *, api: _TaskAPI | None = None, song_file: str = "", **submit_kwargs) -> str:
        """Submit once, poll completion, and resolve a named output to its download URL."""
        api = api or self._image_api
        if song_file:
            logger.debug("[Bili][点歌] 提交 LightX2V m2m 换声任务 | model={} | file={}", SONG_MODEL, song_file)
        task = "m2m" if song_file else "i2i"
        submitted = await self._json("POST", "/api/v1/task/submit", api=api, task=task, **submit_kwargs)
        task_id = submitted["task_id"]
        if song_file:
            logger.debug("[Bili][点歌] LightX2V m2m 已受理 | task_id={} | file={}", log_preview(task_id, self.config), song_file)
        started = last_status_log = time.monotonic()
        first_poll = True
        while True:
            result = await self._json("GET", "/api/v1/task/query", api=api, task=task, log_request=first_poll, params={"task_id": task_id})
            first_poll = False
            status = str(result.get("status", "")).upper()
            pending = status in {"CREATED", "PENDING", "RUNNING"}
            now = time.monotonic()
            if now - last_status_log >= 10 or not pending:
                logger.debug(
                    "{} LightX2V 任务状态 | task_id={} | status={} | elapsed={:.1f}s",
                    "[Bili][点歌]" if song_file else "[Bili][图片]",
                    log_preview(task_id, self.config),
                    log_preview(status, self.config),
                    now - started,
                )
                last_status_log = now
            if status == "SUCCEED":
                outputs = result.get("outputs") or {}
                name = output_name if output_name is not None else next(iter(outputs), None)
                if name is None or name not in outputs:
                    raise RuntimeError("LightX2V task succeeded without the requested output")
                break
            if not pending:
                raise RuntimeError("LightX2V task ended with status %s" % status)
            await asyncio.sleep(self.config.image_poll_interval)
        result = await self._json("GET", "/api/v1/task/result_url", api=api, task=task, params={"task_id": task_id, "name": name})
        link = result["url"]
        if not isinstance(link, str) or not link.strip():
            raise ValueError("LightX2V task returned an empty result URL")
        url = urljoin(api.base_url + "/", link)
        parts = urlsplit(url)
        if parts.scheme not in {"http", "https"} or not parts.hostname or parts.username is not None or parts.password is not None:
            raise ValueError("LightX2V task returned an invalid result URL")
        return url

    async def edit(self, prompt: str, image_path: str) -> str:
        if not self.enabled:
            raise ValueError("Set X2V_API_BASE_URL and X2V_API_KEY to enable image editing")
        # Bound the entire operation, including a successful-but-never-finishing poll.
        return await asyncio.wait_for(self._edit(prompt, image_path), timeout=self.config.image_timeout)

    async def _edit(self, prompt: str, image_path: str) -> str:
        from PIL import Image

        image = await asyncio.to_thread(Path(image_path).read_bytes)
        with Image.open(io.BytesIO(image)) as source:
            custom_shape = [source.height, source.width]
        payload = {
            "task": "i2i",
            "model_cls": self.config.image_model,
            "stage": "single_stage",
            "prompt": "仅需要改变：%s，保留人物身份和其余画面内容" % prompt,
            "seed": time.time_ns() % (2**30),
            "custom_shape": custom_shape,
            "input_image": {"type": "base64", "data": base64.b64encode(image).decode("ascii")},
        }
        url = await self.task_result_url(json=payload)
        async with self._request("GET", url, api=self._image_api, timeout=60) as response:
            content = await response.read()
        path = self.output_dir / ("avatar_" + uuid.uuid4().hex + ".png")
        await asyncio.to_thread(self._save_image, content, path)
        return str(path)

    @staticmethod
    def _save_image(content: bytes, path: Path) -> None:
        from PIL import Image

        path.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(io.BytesIO(content)) as image:
            image.convert("RGB").save(path, format="PNG")

    async def convert_song(self, source: Path, reference: Path, destination: Path) -> None:
        """Convert a song to the reference voice and stream the result to a temporary file."""
        if not self.m2m_enabled:
            raise ValueError("Set M2M_API_BASE_URL and M2M_API_KEY or the X2V defaults to enable voice conversion")
        await asyncio.wait_for(self._convert_song(source, reference, destination), timeout=SONG_TIMEOUT)

    async def _convert_song(self, source, reference, destination):
        prefix = b'{"task":"m2m","model_cls":"%s","stage":"single_stage","input_audio":{"type":"base64","data":"' % SONG_MODEL.encode("ascii")
        middle = b'"},"input_music":{"type":"base64","data":"'
        suffix = b'"}}'
        sizes = (reference.stat().st_size, source.stat().st_size)
        if any(size <= 0 or size > MAX_SONG_BYTES for size in sizes):
            raise ValueError("Song input is empty or too large")
        length = len(prefix) + len(middle) + len(suffix) + sum(4 * ((size + 2) // 3) for size in sizes)

        async def body(voice, song):
            for marker, stream, remaining in ((prefix, voice, sizes[0]), (middle, song, sizes[1])):
                yield marker
                while remaining:
                    # Complete base64 triples so only the file's last block may have padding.
                    count = min(remaining, 3 * 64 * 1024)
                    chunk = await asyncio.to_thread(stream.read, count)
                    if len(chunk) != count:
                        raise OSError("Song input changed during upload")
                    yield base64.b64encode(chunk)
                    remaining -= count
            yield suffix

        @contextmanager
        def upload():
            # Start both files at byte zero again when the server requests a retry.
            with reference.open("rb") as voice, source.open("rb") as song:
                yield body(voice, song)

        song_file = log_preview(source.name, self.config)
        url = await self.task_result_url(
            api=self._m2m_api,
            output_name="output_audio",
            song_file=song_file,
            data_factory=upload,
            timeout=SONG_TIMEOUT,
            headers={"Content-Type": "application/json", "Content-Length": str(length)},
        )
        async with self._request("GET", url, api=self._m2m_api, timeout=SONG_TIMEOUT) as response:
            with destination.open("wb") as output:
                async for block in response.content.iter_chunked(128 * 1024):
                    if output.tell() + len(block) > MAX_SONG_BYTES:
                        raise ValueError("Song result is too large")
                    output.write(block)
                downloaded = output.tell()
                if not downloaded:
                    raise ValueError("Song result is empty")
        logger.debug("[Bili][点歌] LightX2V m2m 成品下载成功 | file={} | bytes={}", song_file, downloaded)
