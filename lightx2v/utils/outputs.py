"""Artifacts produced by an inference request."""

import mimetypes
from dataclasses import dataclass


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
