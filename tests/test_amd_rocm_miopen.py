import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


SOURCE = Path(__file__).resolve().parents[1] / "lightx2v_platform/base/amd_rocm.py"


class _Register(dict):
    def __call__(self, name):
        return lambda target: target


def _load_amd_rocm():
    registry = SimpleNamespace(PLATFORM_DEVICE_REGISTER=_Register())
    spec = importlib.util.spec_from_file_location("amd_rocm_under_test", SOURCE)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"lightx2v_platform.registry_factory": registry}):
        spec.loader.exec_module(module)
    return module


amd_rocm = _load_amd_rocm()


def _fake_torch(enabled=True):
    cudnn = SimpleNamespace(enabled=enabled)
    calls = []

    def set_cudnn_enabled(enabled):
        calls.append(enabled)
        cudnn.enabled = enabled

    return SimpleNamespace(backends=SimpleNamespace(cudnn=cudnn), _C=SimpleNamespace(_set_cudnn_enabled=set_cudnn_enabled), setter_calls=calls)


def test_amd_rocm_disables_miopen_by_default(monkeypatch):
    fake_torch = _fake_torch()
    monkeypatch.setattr(amd_rocm, "torch", fake_torch)
    monkeypatch.setattr(amd_rocm, "_get_aiter_sgl_kernel", lambda: None)
    monkeypatch.delenv(amd_rocm.VAE_CONV3D_BACKEND_ENV, raising=False)

    amd_rocm.AmdRocmDevice.init_device_env()

    assert fake_torch.backends.cudnn.enabled is False
    assert fake_torch.setter_calls == []


def test_amd_rocm_enables_miopen_for_vae_conv3d(monkeypatch, tmp_path):
    fake_torch = _fake_torch(enabled=False)
    monkeypatch.setattr(amd_rocm, "torch", fake_torch)
    monkeypatch.setattr(amd_rocm, "_get_aiter_sgl_kernel", lambda: None)
    monkeypatch.setenv(amd_rocm.VAE_CONV3D_BACKEND_ENV, "miopen")
    monkeypatch.setenv("MIOPEN_USER_DB_PATH", str(tmp_path))

    amd_rocm.AmdRocmDevice.init_device_env()

    assert fake_torch.backends.cudnn.enabled is True
    assert fake_torch.setter_calls == [True]
