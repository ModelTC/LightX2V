"""Score T2I with the original UnifiedReward rubric over a Responses API."""

import asyncio
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

import aiohttp

from lightx2v_rl.rewards import unifiedreward
from lightx2v_rl.rewards.async_http import RewardHTTPError, post_json
from lightx2v_rl.rewards.client import RemoteRewardError
from lightx2v_rl.rewards.endpoint_pool import normalize_endpoints


def validate_options(base_url, model, max_retries):
    """Resolve the Responses endpoint and model, preferring explicit recipe values."""
    if base_url is None:
        base_url = os.environ.get("TOKENHUB_BASE_URL")
    if model is None:
        model = os.environ.get("TOKENHUB_MODEL")
    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError("Set reward.unifiedreward_api_base_url or TOKENHUB_BASE_URL to a single HTTPS base URL.")
    normalize_endpoints(base_url, name="unifiedreward_api_base_url")
    parts = urlsplit(base_url)
    if parts.scheme != "https" or parts.username is not None or parts.password is not None:
        raise ValueError("unifiedreward_api_base_url must use HTTPS without credentials in the URL.")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Set reward.unifiedreward_api_model or TOKENHUB_MODEL to a nonempty model ID.")
    if type(max_retries) is not int or not 0 <= max_retries <= 5:
        raise ValueError("unifiedreward_api_max_retries must be an integer from 0 to 5.")
    return base_url, model


def load_api_key():
    key = os.environ.get("TOKENHUB_API_KEY", "").strip()
    if not key:
        path = os.environ.get("TOKENHUB_API_KEY_FILE")
        if path:
            try:
                key = Path(path).expanduser().read_text(encoding="utf-8").strip()
            except (OSError, UnicodeError) as exc:
                raise ValueError("Could not read TOKENHUB_API_KEY_FILE.") from exc
    if not key or any(not 33 <= ord(char) <= 126 for char in key):
        raise ValueError("Set TOKENHUB_API_KEY or TOKENHUB_API_KEY_FILE to a valid bearer token.")
    return key


def proxy_settings():
    proxy = os.environ.get("TOKENHUB_PROXY", "")
    if not proxy:
        return None
    try:
        parts = urlsplit(proxy)
        valid = (
            parts.scheme in {"socks5", "socks5h"}
            and bool(parts.hostname)
            and parts.port is not None
            and parts.username is None
            and parts.password is None
            and not (parts.path not in ("", "/") or parts.query or parts.fragment)
        )
    except ValueError:
        valid = False
    if not valid:
        raise ValueError("TOKENHUB_PROXY must be a SOCKS5 URL with a host and port, without credentials.")
    try:
        from aiohttp_socks import ProxyConnector
    except ImportError as exc:
        raise RuntimeError("Install lightx2v-rl[tokenhub-proxy] to use TOKENHUB_PROXY.") from exc
    return ProxyConnector, parts._replace(scheme="socks5").geturl()


def preflight():
    """Check local credentials and the optional proxy dependency before loading CUDA."""
    load_api_key()
    proxy_settings()


def build_request(prompt, image, *, model, max_tokens):
    old = unifiedreward.build_request("t2i", prompt, image, model=model, max_tokens=max_tokens)
    content = [
        {"type": "input_image", "image_url": item["image_url"]["url"]} if item["type"] == "image_url" else {"type": "input_text", "text": item["text"]} for item in old["messages"][0]["content"]
    ]
    return {
        "model": model,
        "input": [{"role": "user", "content": content}],
        "temperature": 0.0,
        "max_output_tokens": max_tokens,
    }


def parse_completion(response):
    if response.get("error") or response.get("status") not in (None, "completed"):
        raise RemoteRewardError("Responses API did not complete image scoring.")
    try:
        text = "\n".join(part["text"] for item in response.get("output", []) if item.get("type") == "message" for part in item.get("content", []) if part.get("type") == "output_text")
    except (AttributeError, KeyError, TypeError) as exc:
        raise RemoteRewardError("Responses API returned malformed output.") from exc
    if not text:
        text = response.get("output_text", "")
    if isinstance(text, str):
        text = text.replace("**", "").replace("__", "")
    return unifiedreward.parse_response(text, "t2i")


async def score_image_async(
    prompt,
    image,
    *,
    base_url=None,
    model=None,
    timeout_seconds=120,
    max_tokens=4096,
    max_retries=2,
):
    base_url, model = validate_options(base_url, model, max_retries)
    headers = {"Authorization": f"Bearer {load_api_key()}"}
    proxy = proxy_settings()

    def encode():
        return json.dumps(build_request(prompt, image, model=model, max_tokens=max_tokens)).encode("utf-8")

    payload = await asyncio.to_thread(encode)
    connector = proxy[0].from_url(proxy[1], rdns=True) if proxy else None
    async with aiohttp.ClientSession(connector=connector, trust_env=False) as session:
        for attempt in range(max_retries + 1):
            try:
                response = await post_json(
                    session,
                    base_url,
                    "/responses",
                    payload=payload,
                    content_type="application/json",
                    timeout_seconds=timeout_seconds,
                    headers=headers,
                    include_error_details=False,
                )
            except RewardHTTPError as exc:
                if attempt == max_retries or (exc.status not in {408, 429} and exc.status < 500):
                    raise
                retry_after = exc.retry_after or ""
                delay = int(retry_after) if len(retry_after) <= 5 and retry_after.isdecimal() else 2**attempt
                await asyncio.sleep(min(delay, 30))
            except RemoteRewardError:
                if attempt == max_retries:
                    raise
                await asyncio.sleep(2**attempt)
            else:
                return parse_completion(response)
