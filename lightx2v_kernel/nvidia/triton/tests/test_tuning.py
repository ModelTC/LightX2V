import pytest
import torch
from lightx2v_kernel_nvidia_triton import int8_linear, int8_quantize
from lightx2v_kernel_nvidia_triton.w8a8 import dispatch
from lightx2v_kernel_nvidia_triton.w8a8.tuning import _bucket_presets, _read, _save, _save_offline, load_cache, tune_linear
from triton.runtime.errors import OutOfResources


def test_bucket_requires_held_out_shape():
    rows = [
        {"key": str(m), "bucket": "a", "holdout": m == 3, "count": 2, "linear_ms": 1.0, "candidates": [((1,), 1.0), ((2,), 2.0)]}
        for m in range(1, 4)
    ]
    assert _bucket_presets(rows[:2]) == {}
    assert _bucket_presets(rows) == {"a": (1,)}
    rows[2]["candidates"] = [((1,), 1.2)]
    assert _bucket_presets(rows) == {}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cache(tmp_path):
    x = torch.randn((128, 256), device="cuda", dtype=torch.bfloat16)
    w, s = int8_quantize(x)
    ref = int8_linear(x, w.t(), s)
    path = tmp_path / "configs.json"
    tune_linear(x, w.t(), s, path=path, rep_ms=5)
    dispatch.install(x.device, {})
    assert load_cache(path, x.device) == 2
    assert torch.equal(ref, int8_linear(x, w.t(), s))
    path.write_text("broken")
    with pytest.warns(UserWarning):
        assert load_cache(path, x.device) == 0
    assert torch.equal(ref, int8_linear(x, w.t(), s))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_tuning_skips_oversized_quantizer(monkeypatch):
    x = torch.randn((128, 256), device="cuda", dtype=torch.bfloat16)
    w, s = int8_quantize(x)
    valid = dispatch.default_quant(x.shape[1])
    oversized = (64, 32)
    launch = dispatch.launch_q
    attempted = []

    def launch_candidate(*args):
        if args[-1] == oversized:
            attempted.append(args[-1])
            raise OutOfResources(2, 1, "shared memory")
        return launch(*args)

    monkeypatch.setattr(dispatch, "quant_options", lambda k: (oversized, valid))
    monkeypatch.setattr(dispatch, "launch_q", launch_candidate)
    try:
        result = tune_linear(x, w.t(), s, rep_ms=5)
        assert attempted == [oversized]
        assert result["quant"] == valid
    finally:
        dispatch.install(x.device, {})


def test_holdout_replaces_stale_entries(tmp_path):
    path = tmp_path / "workloads.json"
    _save(path, [1], {k: (1, 4) for k in ("seen", "held", "q", "bucket", "other")})
    rows = [
        {"key": "seen", "quant_key": "q", "holdout": False, "bucket": "bucket", "quant": (2, 4), "mm": (1,) * 7},
        {"key": "held", "quant_key": "q", "holdout": True, "bucket": "bucket"},
    ]
    _save_offline(path, [1], rows, {})
    assert _read(path, [1]) == {"seen": (1,) * 7, "other": (1, 4)}
    _save_offline(path, [1], rows, {"bucket": (2,) * 7})
    assert _read(path, [1])["bucket"] == (2,) * 7
    assert _read(path, [2]) == {}
