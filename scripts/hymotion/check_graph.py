"""Device smoke test for eager vs. graph generation with changed conditioning."""

import os
from pathlib import Path
from unittest.mock import patch

import torch

from lightx2v.models.runners.runner_factory import build_runner
from lightx2v.utils.set_config import build_startup_config


@torch.inference_mode()
def check(model):
    graph = model.transformer_infer
    for prompt, frames in (("A person jumps.", 20), ("A person slowly walks forward and then raises both arms.", 360)):
        model.transformer_infer = graph.original
        try:
            expected = model.generate(prompt, 42, frames, steps=50, cfg_scale=5.0)
        finally:
            model.transformer_infer = graph

        with patch.object(graph.original, "infer", side_effect=AssertionError("Unexpected graph fallback")):
            result = model.generate(prompt, 42, frames, steps=50, cfg_scale=5.0)
        if graph.graph is None:
            raise AssertionError("Graph was not captured")
        for key in ("rot6d", "transl"):
            torch.testing.assert_close(result[key], expected[key], rtol=0, atol=0)
        print(f"Matched rotations and translations for {frames} frames")


if __name__ == "__main__":
    config = build_startup_config(
        {"model_cls": "hymotion", "task": "t2m", "model_path": os.environ["MODEL_PATH"], "config_json": str(Path(__file__).resolve().parents[2] / "configs/hymotion/hymotion_graph.json")}
    )
    runner = build_runner(config)
    try:
        check(runner.model)
    finally:
        runner.close()
