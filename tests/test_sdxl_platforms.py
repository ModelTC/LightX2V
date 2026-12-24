"""SDXL device admission, precision guards and shared CLI contracts."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from lightx2v.models.networks.sdxl.infer.unet import SDXLUNetInfer
from lightx2v.models.runners.sdxl import sdxl_runner
from lightx2v_platform.base.ascend_npu import NpuDevice
from lightx2v_platform.registry_factory import PLATFORM_DEVICE_REGISTER

ROOT = Path(__file__).resolve().parents[1]
PLATFORMS = [
    ("cuda", "cuda", "sdxl", "CUDA_VISIBLE_DEVICES"),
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
    env = dict(PATH=os.environ["PATH"], PYTHON_BIN=str(probe), MODEL_PATH="/model", PROMPT="two red apples", SEED="42", SAVE_RESULT_PATH="a b.png")
    env[visible] = "3"
    output = subprocess.check_output(["bash", ROOT / "scripts" / folder / "run_sdxl.sh", "--negative_prompt", "", "--size", "128", "136"], env=env, cwd=tmp_path, text=True)
    selected, card, cuda, dtype, args = json.loads(output.splitlines()[-1])
    assert (selected, card, dtype) == (platform, "3", "BF16")
    assert cuda == ("3" if device == "cuda" else None)
    assert args[:2] == ["-m", "lightx2v.infer"]
    for name, value in (("model_cls", "sdxl"), ("seed", "42"), ("prompt", env["PROMPT"]), ("save_result_path", "a b.png"), ("negative_prompt", "")):
        assert args[args.index("--" + name) + 1] == value
    assert args[-3:] == ["--size", "128", "136"]


@pytest.mark.parametrize("platform,device", [(p, d) for p, d, _, _ in PLATFORMS])
def test_device_and_precision(monkeypatch, platform, device):
    runner = sdxl_runner.SDXLRunner({"model_cls": "sdxl", "task": "t2i"})
    backend = SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda: True)
    monkeypatch.setattr(sdxl_runner, "PLATFORM", platform)
    monkeypatch.setattr(sdxl_runner, "AI_DEVICE", device)
    monkeypatch.setattr(sdxl_runner, "GET_DTYPE", lambda: torch.bfloat16)
    monkeypatch.setattr(torch, device, backend, raising=False)
    with patch.object(torch, "device", side_effect=lambda name: name), patch.object(sdxl_runner, "SDXLModel") as model:
        runner.init_modules()
        model.assert_called_once_with(runner.config, device)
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


def test_ascend_switches_leave_other_devices_unchanged(monkeypatch):
    monkeypatch.setenv("LIGHTX2V_SDXL_ASCEND_BSH_ATTN", "1")
    monkeypatch.setenv("LIGHTX2V_SDXL_ASCEND_MIXED_LN", "1")
    unet = SDXLUNetInfer({})
    w = SimpleNamespace(linear=lambda name: torch.nn.Identity(), norm=lambda name: torch.nn.Identity())
    x = torch.arange(2 * 5 * 128, dtype=torch.bfloat16).reshape(2, 5, 128) / 1024
    context = x[:, :3]
    q, k = (t.reshape(2, -1, 2, 64) for t in (x, context))
    expected = unet.attention.apply(q, k, k).reshape_as(x)
    assert torch.equal(unet.attend(w, "attn", x, context, 2), expected)
    assert unet.transformer_norm(w, "norm", x) is x


def test_ascend_bsh_attention(monkeypatch):
    monkeypatch.setenv("LIGHTX2V_SDXL_ASCEND_BSH_ATTN", "1")
    unet = SDXLUNetInfer({})
    x = SimpleNamespace(device=SimpleNamespace(type="npu"), dtype=torch.bfloat16, shape=(2, 5, 128))
    context = SimpleNamespace(dtype=torch.bfloat16, shape=(2, 3, 128))
    w = SimpleNamespace(linear=lambda name: torch.nn.Identity())
    fused = Mock(return_value=(x,))
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_fusion_attention=fused))
    assert unet.attend(w, "attn", x, context, 2) is x
    fused.assert_called_once_with(x, context, context, 2, "BSH", scale=0.125, keep_prob=1.0)


@pytest.mark.parametrize("enabled,shape,expected", [(False, (2, 1024, 1280), False), (True, (2, 1024, 1280), True), (True, (1, 1024, 1280), False)])
def test_ascend_mixed_norm_guard(monkeypatch, enabled, shape, expected):
    monkeypatch.setenv("LIGHTX2V_SDXL_ASCEND_MIXED_LN", str(int(enabled)))
    unet = SDXLUNetInfer({})
    norm = Mock()
    norm.op.eps = 1e-5
    norm.op._get_actual_weight.return_value = torch.ones(1280, dtype=torch.float32)
    norm.op._get_actual_bias.return_value = torch.zeros(1280, dtype=torch.float32)
    w = SimpleNamespace(norm=lambda name: norm)
    x = SimpleNamespace(device=SimpleNamespace(type="npu"), dtype=torch.bfloat16, shape=shape, is_contiguous=lambda: True)
    with torch.inference_mode(), patch.object(torch, "autocast"), patch.object(torch.nn.functional, "layer_norm") as mixed:
        output = unet.transformer_norm(w, "norm", x)
    assert mixed.called == expected
    assert output is (mixed.return_value if expected else norm.return_value)
