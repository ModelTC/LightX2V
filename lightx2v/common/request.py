"""Request data and inference outputs shared by runners, services and tools."""

import mimetypes
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, make_dataclass
from typing import Any


def _copy_input_containers(value):
    if isinstance(value, dict):
        return {key: _copy_input_containers(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy_input_containers(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_copy_input_containers(item) for item in value)
    return value


@dataclass
class InputInfo:
    def update(self, values: Mapping[str, Any], *, copy_nested: bool = False) -> None:
        for input_field in fields(self):
            if input_field.name in values:
                value = values[input_field.name]
                if copy_nested:
                    value = _copy_input_containers(value)
                elif isinstance(value, list):
                    value = value.copy()
                elif isinstance(value, dict):
                    value = dict(value)
                setattr(self, input_field.name, value)


def build_input_info_type(name, arguments, state_type=InputInfo):
    request_fields = [(name, argument.type, argument.input_field()) for name, argument in arguments.items()]
    return make_dataclass(name, request_fields, bases=(state_type,))


@dataclass
class ShapeState(InputInfo):
    latent_shape: list = field(default_factory=list)
    original_shape: list = field(default_factory=list)
    resized_shape: list = field(default_factory=list)


@dataclass
class AudioVideoState(ShapeState):
    video_latent_shape: list = field(default_factory=list)
    audio_latent_shape: list = field(default_factory=list)


@dataclass
class ImageState(ShapeState):
    image_shapes: list = field(default_factory=list)
    txt_seq_lens: list = field(default_factory=list)
    processed_image_size: list = field(default_factory=list)
    original_size: list = field(default_factory=list)
    latent_image_ids: Any = field(default=None, repr=False)
    txt_ids: Any = field(default=None, repr=False)
    revised_prompts: Any = field(default=None, repr=False)
    image_encoder_output: Any = field(default=None, repr=False)
    input_image: Any = field(default=None, repr=False)


@dataclass
class SRState(ShapeState):
    output_fps: float | None = field(default=None, repr=False)


@dataclass
class Output:
    name: str
    type: str
    path: str | None = None
    content: bytes | None = None
    image_format: str | None = None

    @property
    def media_type(self):
        if self.image_format is not None:
            return f"image/{self.image_format}"
        return mimetypes.guess_type(self.path or "")[0] or "application/octet-stream"


_MISSING = object()


def get_input_value(config, name, default=_MISSING):
    """Read a fixed/explicit input or a nested default without changing config.

    Startup configs keep request fields exclusively in request_defaults. A
    dispatched request may also carry explicit inputs at its top level.
    """
    if name in config:
        return config[name]
    defaults = config.get("request_defaults", {})
    if name in defaults:
        return defaults[name]
    if default is _MISSING:
        raise KeyError(name)
    return default
