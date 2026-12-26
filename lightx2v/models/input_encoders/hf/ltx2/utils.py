from pathlib import Path
from typing import Callable, NamedTuple

import torch


def find_matching_file(root_path: str, pattern: str) -> Path:
    match = next(Path(root_path).rglob(pattern), None)
    if match is None:
        raise FileNotFoundError(f"No files matching pattern '{pattern}' found under {root_path}")
    return match


class ModuleOps(NamedTuple):
    """
    Defines a named operation for matching and mutating PyTorch modules.
    Used to selectively transform modules in a model (e.g., replacing layers with quantized versions).
    """

    name: str
    matcher: Callable[[torch.nn.Module], bool]
    mutator: Callable[[torch.nn.Module], torch.nn.Module]
