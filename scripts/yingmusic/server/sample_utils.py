"""Resolve numbered source/reference samples for both CLI and HTTP clients."""

import json
import sys
from pathlib import Path


def read_sample(directory, function_id):
    root = Path(directory).expanduser().resolve()
    function_id = int(function_id)
    presets = json.loads((root / "presets.json").read_text(encoding="utf-8"))
    preset = presets["functions"][str(function_id)]
    request = {}
    for key in ("source_audio", "reference_audio"):
        path = (root / preset[key]).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        request[key] = str(path)
    if function_id == 3:
        request["semitone_shift"] = 2
    return request


if __name__ == "__main__":
    for key, value in read_sample(sys.argv[1], sys.argv[2]).items():
        sys.stdout.buffer.write(f"--{key}\0{value}\0".encode())
