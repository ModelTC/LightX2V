"""SF3D device admission, precision guards and shared CLI contracts."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from lightx2v_platform.base.ascend_npu import NpuDevice
from lightx2v_platform.registry_factory import PLATFORM_DEVICE_REGISTER

ROOT = Path(__file__).resolve().parents[1]
PLATFORMS = [
    ("cuda", "cuda", "sf3d", "CUDA_VISIBLE_DEVICES"),
    ("metax_cuda", "cuda", "platforms/metax", "MACA_VISIBLE_DEVICES"),
    ("cambricon_mlu", "mlu", "platforms/mlu", "MLU_VISIBLE_DEVICES"),
    ("ascend_npu", "npu", "platforms/ascend_npu", "ASCEND_RT_VISIBLE_DEVICES"),
]


@pytest.mark.parametrize("platform,device,folder,visible", PLATFORMS)
def test_launcher(tmp_path, platform, device, folder, visible):
    assert PLATFORM_DEVICE_REGISTER[platform].get_device() == device
    probe = tmp_path / "python"
    probe.write_text(
        f"#!{sys.executable}\nimport json, os, sys\nprint(json.dumps([os.environ['PLATFORM'], os.environ['{visible}'], os.getenv('CUDA_VISIBLE_DEVICES'), os.environ['DTYPE'], sys.argv[1:]]))\n"
    )
    probe.chmod(0o755)
    env = dict(PATH=os.environ["PATH"], PYTHON_BIN=str(probe), MODEL_PATH="/model", INPUT_PATH="one image.png", SEED="42", SAVE_RESULT_PATH=str(tmp_path / "a b.glb"))
    env[visible] = "3"
    output = subprocess.check_output(["bash", ROOT / "scripts" / folder / "run_sf3d.sh", "--infer_steps", "1"], env=env, cwd=tmp_path, text=True)
    selected, card, cuda, dtype, args = json.loads(output.splitlines()[-1])
    assert (selected, card, dtype) == (platform, "3", "BF16")
    assert cuda == ("3" if device == "cuda" else None)
    assert args[:2] == ["-m", "lightx2v.infer"]
    for name, value in (("model_cls", "sf3d"), ("seed", "42"), ("task", "i23d"), ("image_path", env["INPUT_PATH"]), ("save_result_path", env["SAVE_RESULT_PATH"])):
        assert args[args.index("--" + name) + 1] == value
    assert args[-2:] == ["--infer_steps", "1"]


@pytest.mark.parametrize("platform,device", [(p, d) for p, d, _, _ in PLATFORMS])
def test_device_and_precision(monkeypatch, platform, device):
    pytest.importorskip("rembg")
    pytest.importorskip("jaxtyping")
    pytest.importorskip("uv_unwrapper")
    pytest.importorskip("texture_baker")
    from lightx2v.models.runners.sf3d import sf3d_runner

    runner = sf3d_runner.SF3DRunner({"model_cls": "sf3d", "task": "i23d"})
    backend = SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda: True)
    monkeypatch.setattr(sf3d_runner, "PLATFORM", platform)
    monkeypatch.setattr(sf3d_runner, "AI_DEVICE", device)
    monkeypatch.setattr(sf3d_runner, "GET_DTYPE", lambda: torch.bfloat16)
    monkeypatch.setattr(torch, device, backend, raising=False)
    with (
        patch.object(torch, "device", side_effect=lambda name: name),
        patch.object(torch, "use_deterministic_algorithms") as deterministic,
        patch.object(sf3d_runner.rembg, "new_session") as session,
        patch.object(sf3d_runner, "SF3DModel") as model,
    ):
        runner.init_modules()
        model.assert_called_once_with(runner.config, device)
        deterministic.assert_called_once_with(True)
        session.assert_called_once_with(providers=["CPUExecutionProvider"])
        if platform == "cambricon_mlu":
            del backend.is_bf16_supported
            runner.init_modules()
        backend.is_bf16_supported = lambda: False
        with pytest.raises(NotImplementedError, match="BF16"):
            runner.init_modules()
        backend.is_available = lambda: False
        with pytest.raises(RuntimeError, match="available"):
            runner.init_modules()


def test_ascend_precision_restored_after_error(monkeypatch):
    npu = SimpleNamespace(conv=SimpleNamespace(allow_hf32=True), matmul=SimpleNamespace(allow_hf32=False))
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    with pytest.raises(RuntimeError, match="aborted"), NpuDevice.native_precision():
        assert not npu.conv.allow_hf32 and not npu.matmul.allow_hf32
        raise RuntimeError("aborted")
    assert npu.conv.allow_hf32 and not npu.matmul.allow_hf32


def test_ascend_texture_padding():
    pytest.importorskip("jaxtyping")
    from lightx2v.models.networks.sf3d.infer.geometry import _fold_3x3

    columns = torch.randn(2, 27, 5 * 9, generator=torch.Generator().manual_seed(42))
    expected = torch.nn.functional.fold(columns, (7, 11), (3, 3))
    torch.testing.assert_close(_fold_3x3(columns, 7, 11), expected)


@pytest.mark.parametrize("platform", [p for p, *_ in PLATFORMS])
def test_texture_baking(monkeypatch, platform):
    pytest.importorskip("jaxtyping")
    pytest.importorskip("uv_unwrapper")
    texture_baker = pytest.importorskip("texture_baker")
    from lightx2v.models.networks.sf3d.infer import mesh

    monkeypatch.setattr(mesh, "PLATFORM", platform)
    uv = torch.tensor([[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]])
    faces = torch.tensor([[0, 1, 2]])
    vertices = torch.eye(3)
    baker = texture_baker.TextureBaker()
    raster = baker.rasterize(uv, faces, 32)
    bake = mesh.TextureBake(baker, SimpleNamespace(v_tex=uv, t_pos_idx=faces, v_pos=vertices), 32)
    assert bake.mask.any() and torch.equal(bake.mask, baker.get_mask(raster))
    for attributes in (vertices, vertices.flip(0), vertices * 0.5):
        torch.testing.assert_close(bake.interpolate(attributes), baker.interpolate(attributes, raster, faces))


@pytest.mark.parametrize("platform,device", [(p, d) for p, d, _, _ in PLATFORMS])
def test_baker_device_transfers(monkeypatch, platform, device):
    pytest.importorskip("jaxtyping")
    pytest.importorskip("uv_unwrapper")
    from lightx2v.models.networks.sf3d.infer import mesh

    monkeypatch.setattr(mesh, "PLATFORM", platform)
    baker = Mock()
    data = Mock()
    data.v_tex.device = data.v_pos.device = device
    target = device if platform == "cuda" else torch.device("cpu")
    baker.rasterize.return_value.device = target
    bake = mesh.TextureBake(baker, data, 64)
    data.v_tex.to.assert_called_once_with(target)
    data.t_pos_idx.to.assert_called_once_with(target)
    baker.get_mask.return_value.to.assert_called_once_with(device)
    bake.interpolate(data.v_pos)
    data.v_pos.to.assert_called_once_with(target)
    baker.interpolate.return_value.to.assert_called_once_with(device)


@pytest.mark.parametrize("platform", [p for p, *_ in PLATFORMS])
def test_vendor_amp_query_fallback(monkeypatch, platform):
    from lightx2v.models.networks.sf3d.weights import operators

    monkeypatch.setattr(operators, "PLATFORM", platform)
    weight = torch.eye(2, dtype=torch.bfloat16)
    linear = operators.Linear(weight)
    linear._ops[weight.dtype] = SimpleNamespace(apply=lambda x: x)
    with patch.object(torch, "is_autocast_enabled", side_effect=TypeError("unsupported device query")):
        if platform == "cuda":
            with pytest.raises(TypeError, match="unsupported device query"):
                linear(weight.float())
        else:
            assert linear(weight.float()).dtype == weight.dtype
