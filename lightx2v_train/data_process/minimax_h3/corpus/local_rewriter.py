"""Serve the H3 prompt rewriters on independent local vLLM replicas."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from queue import Queue
import re
import threading
import time

import requests

from .local_vllm import serve_replicas
from .prompts import CINE_SELECTION, PROMPT_SCHEMA_VERSION, SYSTEM, build_rewrite_payload, conditioning_images, finalize_rewrite, image_content, rewrite_sampling


@dataclass(frozen=True)
class Model:
    name: str
    revision: str
    guide: str


MODELS = {
    "fl2av": Model("MiniMax-H3-Prompt-Rewriter-Qwen3.8-27B-FL2VA", "9b67172092af7d779a37c56850ea37cb23bcfc8f",
                  "VIDEO_PROMPT_WRITING_GUIDE_base_en.md"),
    "ref2av": Model("MiniMax-H3-Prompt-Rewriter-Qwen3.8-27B-Ref2VA", "ca617d2f9bf7ec98818a7e536a7817c01ae9bcda",
                   "VIDEO_PROMPT_WRITING_GUIDE_ref_en.md"),
}
MAX_OBSERVATIONS = 12
MAX_REFERENCES = 8
MAX_IMAGE_PIXELS = 768**2
FP8_SCHEME = "fp8_per_block"
FP8_CONFIG = {"ignore": [r"re:(?:.*\.)?visual\..*", r"re:.*\.linear_attn\..*"]}
LOCAL_SYSTEM = (
    "Preserve speaker identity across excerpts. Resolve <charN> to a description with (SN) using the same number. "
    "Keep quoted dialogue verbatim in its original language and preserve the distinction between on-screen and off-screen speech. "
    "Use the target frames to interpret the requested scene. Reference pictures are not target keyframes. "
    "Only use audio annotations and transcribed dialogue as audio evidence. Do not infer audio from the images. "
    "The requested JSON structure replaces the writing guide's plain-text format. "
    "Inside shot_descriptions, begin with the observed scene directly. Do not start with a shot title, "
    "clock time, or seconds offset. The numeric index already identifies the shot. "
    "Ref2VA auxiliary sections may cross-reference existing shot numbers but may not propose cut times. "
)
LOCAL_REQUEST_VERSION = 6
SHOT_PREFIX = re.compile(r"^\s*(?:\[Shot\s+(\d+)\]|Shot\s+(\d+)\s*:)[\s:—-]*", re.IGNORECASE)
TIME_PREFIX = re.compile(r"^\s*(?:at\s+)?(?:\d{1,2}:\d{2}(?:\.\d+)?|\d+(?:\.\d+)?\s*(?:s|seconds?))[,;:—]\s*", re.IGNORECASE)


def checkpoint_paths(root, families):
    from huggingface_hub import snapshot_download

    paths = {}
    for family in families:
        model = MODELS[family]
        destination = root / model.name
        stamp = destination / ".lightx2v_revision"
        if not (stamp.is_file() and stamp.read_text().strip() == model.revision):
            # A predownloaded checkpoint from the same pinned revision is reusable.
            fingerprint = destination / ".hub_snapshot.json"
            existing = json.loads(fingerprint.read_text()) if fingerprint.is_file() else {}
            verified = existing.get("sha") == model.revision and all(
                (destination / f["rfilename"]).is_file()
                and (destination / f["rfilename"]).stat().st_size == f["size"]
                for f in existing.get("siblings", [])
            )
            if not verified:
                print(f"Downloading {model.name} into {destination}", flush=True)
                snapshot_download(f"lightx2v/{model.name}", revision=model.revision, local_dir=destination,
                                  allow_patterns=["*.json", "*.jinja", "*.safetensors", model.guide])
            stamp.write_text(model.revision + "\n")
        paths[family] = destination
    return paths


def rewrite_schema(sample):
    string = {"type": "string", "minLength": 1}
    properties = dict(overall_soundscape=string, non_diegetic_music=string)
    count = len(sample["shots"])
    properties["shot_descriptions"] = {
        "type": "array", "minItems": count, "maxItems": count,
        "items": {"type": "object", "properties": {"index": {"type": "integer"}, "text": {"enum": ["concise", "detailed"], "type": "string"} if sample["dataset"] == "cinedance" else string},
                  "required": ["index", "text"], "additionalProperties": False},
    }
    if sample["family"] == "ref2av":
        properties.update(subject_definitions=string, summary=string, retention_analysis=string)
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def normalize_shots(body):
    for shot in body["shot_descriptions"]:
        text = shot["text"]
        prefix = SHOT_PREFIX.match(text)
        if prefix and int(prefix.group(1) or prefix.group(2)) == shot["index"]:
            text = text[prefix.end():]
        shot["text"] = TIME_PREFIX.sub("", text, count=1).strip()
    return body


def has_audio_annotation(sample):
    if "window_caption" in sample:
        return True
    if sample["dataset"] == "cinedance":
        # Published and text-exported captions can embed sound or dialogue in the shot prose.
        return bool(sample.get("transcript") or any(
            not shot.get("cropped") and (shot.get("text") or shot.get("audio")) for shot in sample["shots"]
        ))
    return bool(sample.get("audio") or sample.get("audio_segments") or any(
        not shot.get("cropped") and (shot.get("audio") or shot.get("audio_prompt")) for shot in sample["shots"]
    ))


def scaled_image(path):
    from io import BytesIO
    import base64
    from PIL import Image, ImageOps

    with Image.open(path) as original:
        resized = ImageOps.exif_transpose(original).convert("RGB")
        resized.thumbnail((768, 768))
        buffer = BytesIO()
        resized.save(buffer, "JPEG", quality=90)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + encoded}}


def build_request(sample, system, max_tokens):
    evidence = build_rewrite_payload(sample)
    for shot in evidence["segment_evidence"]["shots"]:
        # CineDance publishes both the original caption names and normalized
        # text/audio aliases. One copy of each description is enough.
        for duplicate in ("start_sec", "end_sec", "shot_id"):
            shot.pop(duplicate, None)
        for fields in (shot, shot.get("source_context", {})):
            if fields.get("text"):
                fields.pop("detailed_caption", None)
                fields.pop("brief_caption", None)
            if fields.get("audio"):
                fields.pop("audio_prompt", None)
    content = [{"type": "text", "text": json.dumps(evidence, ensure_ascii=False)}]
    frames = [] if sample["dataset"] == "cinedance" else sample["caption_frames"]
    if len(frames) > MAX_OBSERVATIONS:
        frames = [frames[round(i * (len(frames) - 1) / (MAX_OBSERVATIONS - 1))] for i in range(MAX_OBSERVATIONS)]
    for frame in frames:
        content.append({"type": "text", "text": f"Observed target frame at local {frame['time']:.3f}s."})
        content.append(image_content(frame["path"]))
    for label, path in conditioning_images(sample):
        content.append({"type": "text", "text": label})
        content.append(scaled_image(path))
    return {
        "model": MODELS[sample["family"]].name,
        "messages": [{"role": "system", "content": system + ("\n" + CINE_SELECTION if sample["dataset"] == "cinedance" else "")},
                     {"role": "user", "content": content}],
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "h3_caption", "schema": rewrite_schema(sample), "strict": True}},
        "chat_template_kwargs": {"enable_thinking": False},
        "max_tokens": max_tokens,
        **rewrite_sampling(),
    }


class LocalRewriter:
    def __init__(self, paths, quantization, max_tokens, concurrency):
        self.quantization = quantization
        self.max_tokens = max_tokens
        self.concurrency = concurrency
        self.system = {}
        self.identities = {}
        self.endpoints = {family: Queue() for family in paths}
        self.threads = threading.local()
        for family, path in paths.items():
            model = MODELS[family]
            guide = (path / model.guide).read_text()
            self.system[family] = SYSTEM + "\n\nH3 writing guide:\n" + guide + "\n\n" + LOCAL_SYSTEM
            config = [PROMPT_SCHEMA_VERSION, LOCAL_REQUEST_VERSION, "local_vllm", model.revision, quantization, max_tokens, MAX_OBSERVATIONS,
                      MAX_REFERENCES, MAX_IMAGE_PIXELS, FP8_SCHEME, FP8_CONFIG, self.system[family]]
            self.identities[family] = hashlib.sha256(json.dumps(config).encode()).hexdigest()

    def cache_identity(self, sample):
        return self.identities[sample["family"]]

    def register(self, servers):
        replicas = Counter(family for family, _, _, _ in servers)
        for _ in range(self.concurrency):
            for family, endpoint, _, _ in servers:
                self.endpoints[family].put(endpoint)
        return {family: count * self.concurrency for family, count in replicas.items()}

    def rewrite(self, sample):
        family = sample["family"]
        if len(sample["reference_images"]) > MAX_REFERENCES:
            raise ValueError(f"{sample['key']}: supports at most {MAX_REFERENCES} reference images")
        request = build_request(sample, self.system[family], self.max_tokens)
        if not hasattr(self.threads, "session"):
            self.threads.session = requests.Session()
            self.threads.session.trust_env = False
        queue = self.endpoints[family]
        endpoint = queue.get()
        try:
            for attempt in range(3):
                try:
                    response = self.threads.session.post(endpoint + "/v1/chat/completions", json=request, timeout=(5, 240))
                    if response.status_code < 500 and response.status_code != 429 and not response.ok:
                        raise RuntimeError(f"vLLM {response.status_code}: {response.text[:700]}")
                    response.raise_for_status()
                    result = response.json()
                    choice = result["choices"][0]
                    if choice["finish_reason"] != "stop":
                        raise ValueError(f"vLLM finish_reason={choice['finish_reason']}")
                    body = normalize_shots(json.loads(choice["message"]["content"] or ""))
                    audio_annotated = has_audio_annotation(sample)
                    if not audio_annotated:
                        body["overall_soundscape"] = "Unspecified in source audio annotations."
                        body["non_diegetic_music"] = "Unspecified in source audio annotations."
                    selection = sample["dataset"] == "cinedance"
                    rewrite = finalize_rewrite(body, sample, require_cine_selection=selection)
                    grounding = {"visual_selections": [d["text"] for d in body["shot_descriptions"]]} if selection else {}
                    model = MODELS[family]
                    return rewrite, {**grounding, "provider": "local_vllm", "model": model.name, "revision": model.revision,
                                     "quantization": self.quantization, "vision_dtype": "bfloat16",
                                     "seed": request["seed"], "temperature": request["temperature"], "top_p": request["top_p"],
                                     "audio_annotations": audio_annotated,
                                     "usage": result.get("usage", {})}
                except (requests.RequestException, ValueError, KeyError, TypeError) as error:
                    if attempt == 2:
                        raise RuntimeError(f"{sample['key']}: {error}") from error
                    if isinstance(error, ValueError):
                        request["messages"][0]["content"] = self.system[family] + (
                            f"\nThe prior draft failed validation ({error}). Write fresh JSON. "
                            "Leave all shot labels and timing phrases out of the shot prose."
                        )
                    time.sleep(2**attempt)
        finally:
            queue.put(endpoint)


@contextmanager
def serve_local(args, family):
    model_root = (args.rewriter_model_dir or args.root / "models").expanduser().resolve()
    paths = checkpoint_paths(model_root, (family,))
    client = LocalRewriter(paths, args.rewriter_quant, args.rewriter_max_tokens, args.rewriter_concurrency)
    options = ["--max-model-len", "32768", "--gpu-memory-utilization", "0.85",
               "--limit-mm-per-prompt", json.dumps({"image": MAX_OBSERVATIONS + MAX_REFERENCES, "video": 0}),
               "--mm-processor-kwargs", json.dumps({"size": {"shortest_edge": 65536, "longest_edge": MAX_IMAGE_PIXELS}}),
               "--enable-prefix-caching"]
    if args.rewriter_quant == "fp8":
        options += ["--quantization", FP8_SCHEME, "--quantization-config", json.dumps(FP8_CONFIG)]
    with serve_replicas(args, family, paths[family], MODELS[family].name, args.rewriter_concurrency, options) as servers:
        yield client, client.register(servers)
