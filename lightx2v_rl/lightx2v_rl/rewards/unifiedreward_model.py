"""Local UnifiedReward-Edit inference shared by the HTTP and colocated workers."""

import base64
import binascii
import json
import time
import uuid
from io import BytesIO

from lightx2v_rl.rewards.unifiedreward import _parse_completion

_JPEG_PREFIX = "data:image/jpeg;base64,"
_FIELDS = {"model", "messages", "temperature", "max_tokens", "chat_template_kwargs", "stream", "n"}


class InvalidRequest(ValueError):
    """The request does not meet the UnifiedReward client contract."""


def _decode_image(part):
    from PIL import Image

    data = part.get("image_url")
    url = data.get("url") if isinstance(data, dict) else None
    if not isinstance(url, str) or not url.startswith(_JPEG_PREFIX):
        raise InvalidRequest("Expected an inline JPEG image")
    try:
        encoded = base64.b64decode(url[len(_JPEG_PREFIX) :], validate=True)
        with Image.open(BytesIO(encoded), formats=["JPEG"]) as image:
            return image.convert("RGB")
    except (binascii.Error, ValueError, OSError, Image.DecompressionBombError) as exc:
        raise InvalidRequest("Invalid JPEG image") from exc


def _messages(request, served_model):
    """Validate the narrow client API before passing any input to Transformers."""
    if not isinstance(request, dict) or request.get("model") != served_model:
        raise InvalidRequest("Unexpected UnifiedReward model")
    if request.keys() - _FIELDS:
        raise InvalidRequest("Unsupported completion options")
    if request.get("stream", False) is not False or request.get("n", 1) != 1:
        raise InvalidRequest("Only one non-streaming completion is supported")
    options = request.get("chat_template_kwargs", {})
    if not isinstance(options, dict) or options.keys() - {"enable_thinking"} or options.get("enable_thinking", False) is not False:
        raise InvalidRequest("UnifiedReward requires thinking disabled")
    if request.get("temperature", 0) != 0:
        raise InvalidRequest("UnifiedReward requires greedy decoding")
    limit = request.get("max_tokens")
    if type(limit) is not int or limit < 1:
        raise InvalidRequest("max_tokens must be a positive integer")
    messages = request.get("messages")
    if not isinstance(messages, list) or len(messages) != 1 or not isinstance(messages[0], dict) or messages[0].get("role") != "user":
        raise InvalidRequest("Expected one user message")
    content = messages[0].get("content")
    if not isinstance(content, list) or len(content) not in (2, 3) or not all(isinstance(p, dict) for p in content):
        raise InvalidRequest("Expected one or two images followed by text")
    if any(part.get("type") != "image_url" for part in content[:-1]):
        raise InvalidRequest("Invalid image block")
    text = content[-1].get("text")
    if content[-1].get("type") != "text" or not isinstance(text, str) or not text.strip():
        raise InvalidRequest("Expected the UnifiedReward scoring prompt")
    # Retain the caller's reference-before-result order and the exact rubric.
    parts = [{"type": "image", "image": _decode_image(part)} for part in content[:-1]]
    parts.append({"type": "text", "text": text})
    return [{"role": "user", "content": parts}]


class UnifiedRewardModel:
    def __init__(self, path):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        self.model = AutoModelForImageTextToText.from_pretrained(path, dtype="bfloat16", local_files_only=True, trust_remote_code=False, use_safetensors=True).eval()

    def complete(self, request, device, *, served_model="UnifiedReward", max_model_len=None):
        import torch

        messages = _messages(request, served_model)
        limit = request["max_tokens"]
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompt_tokens = inputs.input_ids.shape[-1]
        if max_model_len is not None and prompt_tokens + limit > max_model_len:
            raise InvalidRequest("Prompt and requested generation exceed max_model_len")
        with torch.inference_mode():
            tokens = self.model.generate(**inputs.to(device), do_sample=False, max_new_tokens=limit, return_dict_in_generate=False)
        generated = tokens[0, prompt_tokens:].tolist()
        eos = self.model.generation_config.eos_token_id
        if eos is None:
            eos = self.processor.tokenizer.eos_token_id
        eos_ids = (eos,) if isinstance(eos, int) else eos or ()
        stopped = bool(generated) and (len(generated) < limit or generated[-1] in eos_ids)
        text = self.processor.tokenizer.decode(generated, skip_special_tokens=True)
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": served_model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop" if stopped else "length"}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": len(generated), "total_tokens": prompt_tokens + len(generated)},
        }

    def score(self, payload, device):
        task, request = json.loads(payload)
        return _parse_completion(self.complete(request, device), task)
