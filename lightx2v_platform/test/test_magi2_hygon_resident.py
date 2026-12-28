# SPDX-License-Identifier: Apache-2.0
"""Queue, sampler parity, text reuse and output duration on the BW1000 resident path."""

import json
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from lightx2v_platform.ops.magi2.hygon_dcu import runner as hygon_runner
from scripts.magi2.server import hygon_resident as service


def test_matching_presets():
    folder = Path(__file__).resolve().parents[2] / "configs/magi2/platforms/hygon_bw1000"
    baseline = json.loads((folder / "magi2_bw1000_8gpu_sp8_ep8_bf16.json").read_text())
    for cards in (8, 16):
        config = json.loads((folder / f"magi2_bw1000_{cards}gpu_resident.json").read_text())
        assert config["request_defaults"] == baseline["request_defaults"]
        assert config["magi2_reference_precision"] and config["warmup"] and config["magi2_warmup_request_shape"]
        assert config["parallel"]["seq_p_size"] == config["parallel"]["ep_size"] == cards
        assert not config.get("taylor_skip_steps")
        assert config["magi2_measure_dit"] and config["magi2_hygon_pin_experts"]
        assert config.get("magi2_pin_video_output", True) == (cards == 16)
        assert config["magi2_hygon_pin_dense"] and not config["pin_cpu_weights"]
        assert config["parallel"]["overlap_ep"] and config["parallel"]["ep_chunk_size"] * cards == 59200
        assert config["parallel"].get("hygon_all_to_all", "flat") == ("kv" if cards == 16 else "flat")
    assert len({prompt for _, _, prompt in service.SAMPLES}) == 3


@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("mode", ["flat", "kv"])
def test_hygon_load_status_uses_cpu_store(monkeypatch, fail, mode):
    pytest.importorskip("triton")
    pytest.importorskip("av")
    from lightx2v.common.offload import shared_weight_coordinator
    from lightx2v.models.runners.magi2.base_magi2_runner import Magi2BaseRunner
    from lightx2v_platform.ops.magi2.hygon_dcu import kernels

    error = RuntimeError("local load failure") if fail else None
    statuses = []
    registrations = []

    def load():
        assert registrations == ([(runner.sp_group, mode)] if mode == "kv" else [])
        if error:
            raise error

    def exchange(stage, local):
        statuses.append(local)
        if local:
            raise local

    monkeypatch.setattr(Magi2BaseRunner, "_model_load_stage", hygon_runner._model_load_stage)
    monkeypatch.setattr(kernels, "register_exchange", lambda group, transport: registrations.append((group, transport)))
    monkeypatch.setattr(shared_weight_coordinator, "coordinate_rank_local_error", exchange)
    monkeypatch.setattr(service.dist, "all_gather_object", lambda *args, **kwargs: pytest.fail("GPU collective during host registration"))
    runner = object.__new__(Magi2BaseRunner)
    runner._warmup_done = True
    runner.config = {"magi2_hygon_pin_experts": True, "parallel": {"hygon_all_to_all": mode}}
    runner.world_size = 16 if mode == "kv" else 8
    runner.sp_group = runner.ep_group = object()
    runner._init_parallel_groups = lambda: None
    runner.init_scheduler = lambda: None
    runner.load_model = load
    if fail:
        with pytest.raises(RuntimeError, match="local load failure"):
            runner.init_modules()
    else:
        runner.init_modules()
    assert statuses == [error]


def test_rank_zero_stage_times(monkeypatch, tmp_path):
    ticks = iter([10.0, 33.0, 34.0])
    monkeypatch.setattr(service, "time", SimpleNamespace(perf_counter=lambda: next(ticks), time=lambda: 1000.0))
    monkeypatch.setattr(service.torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(service.torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(service.torch.cuda, "max_memory_allocated", lambda: 10)
    monkeypatch.setattr(service.torch.cuda, "max_memory_reserved", lambda: 20)
    monkeypatch.setattr(service.dist, "barrier", lambda: None)
    monkeypatch.setattr(service.dist, "get_world_size", lambda: 2)

    def collect(ranks, local):
        ranks[:] = [local, dict(local, elapsed_s=24.2, dit_s=20.1)]

    monkeypatch.setattr(service.dist, "all_gather_object", collect)
    runner = SimpleNamespace(
        is_main_process=True,
        prepare_request=lambda job: job,
        run_request=lambda info: None,
        broadcast_rank0_object=lambda fn, label: None,
        last_dit_seconds=20.0,
        last_stage_seconds=dict(text_encoder=1.0, conditions_and_setup=0.25, dit=20.0, video_decode=1.0, audio_decode=0.25),
    )
    service.generate(runner, tmp_path, ("toy", 43, "car"))
    record = json.loads((tmp_path / "toy.json").read_text())
    assert record["elapsed_s"] == 24.2 and record["dit_s"] == 20.1
    stages = record["rank0_stage_s"]
    assert stages == dict(runner.last_stage_seconds, save_and_sync=1.0, request_overhead=0.5)
    assert sum(stages.values()) == record["ranks"][0]["elapsed_s"]


def test_rank_zero_queue(tmp_path):
    pending = tmp_path / "pending"
    pending.mkdir()
    (pending / "a.json").write_text("{")
    (pending / "b.json").write_text('{"prompt":"bad","seed":false}')
    (pending / "c.json").write_text('{"prompt":"bad","seconds":1}')
    (pending / "d.json").write_text('{"prompt":"bad"}')
    (tmp_path / "d.mp4").touch()
    service.write_json(pending / "e.json", {"prompt": "coast"})
    service.write_json(pending / "f.json", {"prompt": "train", "seed": 9})
    assert service.next_job(tmp_path) == ("e", 42, "coast")
    assert len(list(pending.glob("*.rejected"))) == 4
    assert (pending / "e.running").exists()
    (tmp_path / "STOP").touch()
    assert service.next_job(tmp_path) == "stop"
    assert service.next_job(tmp_path) == ("f", 9, "train")


def test_trim_decoder_padding(tmp_path, monkeypatch):
    pytest.importorskip("triton")
    pytest.importorskip("av")
    from lightx2v.models.runners.magi2 import base_magi2_runner

    saved = {}
    monkeypatch.setattr(base_magi2_runner, "save_av_mp4", lambda **kw: saved.update(kw))
    result = dict(video=torch.arange(126), audio=torch.zeros(2, 218 * 1024), fps=25.0, sampling_rate=44100)
    service.save_clip(result, SimpleNamespace(seconds=5), tmp_path / "clip.mp4", {})
    assert saved["frames_thwc"].tolist() == list(range(125))
    assert saved["audio_waveform"].shape == (2, 220500)
    with pytest.raises(ValueError, match="shorter"):
        service.save_clip(result, SimpleNamespace(seconds=6), tmp_path / "clip.mp4", {})


def test_prompt_lru_and_reference_bypass():
    pytest.importorskip("triton")
    pytest.importorskip("transformers")
    from lightx2v.models.input_encoders.hf.magi2.joint_qwen35_encoder import Magi2JointQwen35Encoder

    encoder = object.__new__(Magi2JointQwen35Encoder)
    encoder._text_cache = OrderedDict()
    encoder.text_cache_size = 2
    encoder.is_src_rank = True
    encoder.is_distributed = False
    encoder.device = torch.device("cpu")
    calls = []

    def encode(prompt, groups):
        calls.append((prompt, groups))
        return torch.tensor(len(calls))

    encoder._encode_rank0 = encode
    assert [encoder.encode(prompt).item() for prompt in ("a", "b", "a", "c", "a", "b")] == [1, 2, 1, 3, 1, 4]
    assert encoder.encode("a", [{"image_path": "image.png"}]).item() == 5
    assert encoder.encode("a").item() == 1


@pytest.mark.parametrize("resident", [False, True])
def test_warmup_presets_and_resident_shape(monkeypatch, resident):
    pytest.importorskip("triton")
    pytest.importorskip("av")
    pytest.importorskip("transformers")
    from lightx2v.models.runners.magi2.magi2_runner import Magi2Runner

    monkeypatch.setattr(Magi2Runner, "_warmup_rounds", hygon_runner._warmup_rounds)
    monkeypatch.setattr(Magi2Runner, "_warmup_shape", hygon_runner._warmup_shape)
    runner = object.__new__(Magi2Runner)
    runner.config = {
        "task": "i2av",
        "magi2_warmup_request_shape": resident,
        "request_defaults": {"seconds": 5.0, "resolution": "720p", "aspect_ratio": "9:16", "fps": 25.0, "size": [960, 544]},
    }
    runner.world_size = 1
    runner.create_input_info = lambda values: SimpleNamespace(**values)
    runner.clear_warmup_state = lambda: None
    seen = []

    def generate(info, *, override_steps):
        assert override_steps == 1 and info.image_path.size == tuple(reversed(info.size))
        seen.append((info.resolution, info.aspect_ratio, info.fps, info.seconds, info.size))

    runner._run_generation = generate
    runner.run_warmup()
    if resident:
        assert seen == [("720p", "9:16", 25.0, 5.0, [960, 544])]
        runner.config.update(task="t2av", aspect_ratio="16:9")
        request = runner._prepare_warmup_inputs(0, "t2av")
        assert request.size == [720, 1280] and request.seconds == 5.0 and request.fps == 25.0
        assert not hasattr(request, "image_path")
    else:
        assert seen == [("540p", "16:9", 12.5, 5.0, [512, 896]), ("720p", "16:9", 25.0, 2.0, [720, 1280])]
