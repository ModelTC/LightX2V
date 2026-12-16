"""CPU coverage of the reference-edit presets and windowed driver timeline."""

import json
from pathlib import Path

import av
import numpy as np
import pytest
import torch

from lightx2v.models.runners.minimax_h3.edit.reference import iter_reference_requests, plan_windows, prepare_reference_edit
from lightx2v.models.runners.registry import get_model_spec
from lightx2v.utils.input_info import build_input_info_type


def test_reference_presets_share_the_pika_swap_merge():
    root = Path(__file__).resolve().parents[1] / "configs/minimax_h3"
    swap, motion = (json.loads((root / f"minimax_h3_{name}.json").read_text()) for name in ("replace", "animate"))
    assert swap["model_cls"] == "minimax_h3_replace"
    assert motion["model_cls"] == "minimax_h3_animate"
    assert swap["dit_original_ckpt"] == motion["dit_original_ckpt"]
    assert swap["request_defaults"]["prompt"] != motion["request_defaults"]["prompt"]
    for preset in (swap, motion):
        assert get_model_spec(preset["model_cls"]).get_tasks(preset) == ("ref2av",)
        assert preset["model_variant"] == "ref2av"
        assert (preset["scheduler_type"], preset["infer_steps"], preset["lora_mode"]) == ("lcm", 6, "merge")
        assert [(Path(item["path"]).name, item["strength"]) for item in preset["premerged_loras"]] == [
            ("pika_h3_flex_ref2va_v1_bf16.safetensors", 1.0),
            ("h3_character_swap_v1.5.safetensors", 0.5),
        ]
        assert not {"num_frames", "size"}.intersection(preset["request_defaults"])


@pytest.mark.parametrize("count", [1, 22, 123, 124, 125, 141, 142, 260, 261, 364, 5809])
def test_windows_cover_each_frame_once(count):
    written = 0
    for window in plan_windows(count):
        assert window.start + window.trim == written
        assert window.trim == (5 if written else 0)
        assert 22 <= window.length <= 141 and window.length % 17 == 5
        valid = window.trim + window.keep
        assert valid == (124 if count - window.start > 141 else count - window.start)
        assert window.length >= valid
        written += window.keep
    assert written == count


@pytest.fixture(params=["minimax_h3_animate", "minimax_h3_replace"])
def edit_request(tmp_path, request):
    arguments = get_model_spec(request.param).get_input_arguments({}, "ref2av")
    request_type = build_input_info_type("ReferenceEdit", arguments)
    path = str(tmp_path / "driver.mov")
    # Lossless frame indices at 12 fps and exactly 1,000 audio samples per output frame.
    with av.open(path, mode="w") as container:
        video = container.add_stream("libx264rgb", rate=12)
        video.width, video.height, video.pix_fmt = 64, 36, "rgb24"
        video.options = {"crf": "0", "preset": "ultrafast"}
        audio = container.add_stream("pcm_s16le", rate=24000)
        audio.layout = "mono"
        for i in range(71):
            frame = av.VideoFrame.from_ndarray(np.full((36, 64, 3), i, np.uint8), format="rgb24")
            container.mux(video.encode(frame))
        container.mux(video.encode())
        samples = av.AudioFrame.from_ndarray(np.arange(142000, dtype=np.int16)[None], format="s16", layout="mono")
        samples.sample_rate = 24000
        container.mux(audio.encode(samples))
        container.mux(audio.encode())
    return request_type(video_path=[path], prompt="shared")


def test_driver_overlap_padding_and_prompts(edit_request):
    edit_request.size = [32, 64]
    edit_request.window_prompts = ["first", "second"]
    data = prepare_reference_edit(edit_request, 24000)
    first, last = iter_reference_requests(edit_request, rate=24000, **data)
    assert (first.prompt, last.prompt) == ("first", "second")
    assert (first.num_frames, last.num_frames) == (124, 39)
    assert first.return_result_tensor and last.return_result_tensor
    assert not edit_request.return_result_tensor
    a, b = first.video_path[0], last.video_path[0]
    assert b.frames.shape == (39, 32, 64, 3)
    np.testing.assert_array_equal(a.frames[-5:], b.frames[:5])
    np.testing.assert_array_equal(np.r_[a.frames[:, 0, 0, 0], b.frames[5:23, 0, 0, 0]], np.arange(71).repeat(2))
    assert (b.frames[23:] == b.frames[22]).all()
    assert a.has_audio and b.has_audio
    torch.testing.assert_close(a.waveform[:, -5000:], b.waveform[:, :5000])
    torch.testing.assert_close(b.waveform[:, :23000], data["soundtrack"][:, 119000:])
    assert not b.waveform[:, 23000:].count_nonzero()


def test_default_canvas_and_frame_limit(edit_request):
    edit_request.num_frames = 1
    data = prepare_reference_edit(edit_request, 24000)
    (window,) = iter_reference_requests(edit_request, rate=24000, **data)
    assert window.prompt == "shared"
    assert window.video_path[0].frames.shape == (22, 768, 1344, 3)
    assert data["windows"][0].keep == 1


def test_one_prompt_per_window(edit_request):
    edit_request.window_prompts = ["only one"]
    with pytest.raises(ValueError, match="prompt"):
        prepare_reference_edit(edit_request, 24000)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Native H3 scheduler requires an accelerator")
@pytest.mark.parametrize("with_audio", [False, True])
def test_history_is_aligned_with_target_without_changing_target_noise(with_audio):
    from lightx2v.models.networks.minimax_h3.packing import TEXT_TAG, patchify_video_latents
    from lightx2v.models.networks.minimax_h3.packing_ref2av import MiniMaxH3PreparedReference
    from lightx2v.models.schedulers.minimax_h3.edit.scheduler import H3ReferenceEditScheduler

    config = json.loads((Path(__file__).resolve().parents[1] / "configs/minimax_h3/minimax_h3_animate.json").read_text())
    config["patch_size"] = (1, 2, 2)
    scheduler = H3ReferenceEditScheduler(config)
    portrait = MiniMaxH3PreparedReference("image", latent_height=4, latent_width=4)
    guide = MiniMaxH3PreparedReference("video", latent_height=4, latent_width=4, num_latent_frames=7, has_audio=with_audio, num_audio_latents=37 if with_audio else 0)
    conditions = [torch.zeros(1, 24, 1, 4, 4), torch.zeros(1, 24, 7, 4, 4)]
    audio = [torch.zeros(2, 32, 37)] if with_audio else []
    args = dict(seed=42, height=64, width=64, num_frames=22, text_token_tags=torch.tensor([TEXT_TAG]), references=[portrait, guide], condition_audio_latents=audio)
    scheduler.prepare(condition_video_latents=conditions, **args)
    audio_positions = scheduler.layout_cpu.position_ids[scheduler.layout_cpu.audio_indices]
    target = scheduler.video_latents[scheduler.num_condition_video_rows :].clone()
    history = scheduler.video_tail()
    assert history.shape == (1, 24, 2, 4, 4)
    torch.testing.assert_close(patchify_video_latents(history, config["patch_size"]), target[-8:])

    scheduler.clear()
    scheduler.prepare(condition_video_latents=[*conditions, history], **args)
    layout = scheduler.layout_cpu
    start = layout.num_condition_video_rows
    assert start == portrait.num_video_rows + guide.num_video_rows + 8
    torch.testing.assert_close(layout.position_ids[layout.audio_indices], audio_positions)
    assert len(layout.audio_indices) == len(scheduler.audio_latents)
    assert len(layout.video_indices) == len(scheduler.video_latents)
    positions = layout.position_ids[layout.video_indices]
    torch.testing.assert_close(positions[start - 8 : start], positions[start : start + 8])
    torch.testing.assert_close(scheduler.video_latents[start:], target)
