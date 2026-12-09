"""Exercise output-transfer recovery without importing model weights."""
import ast
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch


def copy_method():
    path = Path(__file__).resolve().parents[1] / "lightx2v/models/runners/swiftvr/swiftvr_runner.py"
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SwiftVRRunner")
    node = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "copy_frames_to_cpu")
    node.decorator_list = []
    scope = {"torch": torch, "logger": SimpleNamespace(warning=lambda *args: None)}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
    return scope["copy_frames_to_cpu"]


def test_unavailable_pinned_buffer_keeps_every_frame_pixel(monkeypatch):
    frames = torch.arange(120, dtype=torch.uint8).reshape(2, 4, 5, 3)
    calls = []
    def reject_pinned(*args, **kwargs):
        calls.append(kwargs)
        raise RuntimeError("CUDA error: invalid argument")
    monkeypatch.setattr(torch, "empty", reject_pinned)
    output, event = copy_method()(frames, object())
    assert torch.equal(output, frames)
    assert event is None
    assert len(calls) == 1 and calls[0]["pin_memory"] is True


def test_stream_errors_after_allocation_still_propagate(monkeypatch):
    frames = torch.arange(12, dtype=torch.uint8).reshape(1, 2, 2, 3)
    monkeypatch.setattr(torch, "empty", lambda *args, **kwargs: object())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *args: object())
    def fail_wait(_):
        raise RuntimeError("real stream failure")
    with pytest.raises(RuntimeError, match="real stream failure"):
        copy_method()(frames, SimpleNamespace(wait_stream=fail_wait))
