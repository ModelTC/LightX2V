"""Platform admission, scoped precision and CLI regressions without vendor GPUs."""

import ast
import json
import os
import subprocess
import tempfile
import types
import unittest
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]


def definitions(path, names, namespace):
    # Load the real definitions without importing unrelated model/GPU packages.
    tree = ast.parse((ROOT / path).read_text())
    tree.body = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    exec(compile(tree, str(ROOT / path), "exec"), namespace)
    return namespace


class PlatformAdmissionTests(unittest.TestCase):
    def runner(self, platform, available=True, bf16=True, device_override=None, config=None):
        expected = {"cuda": "cuda", "metax_cuda": "cuda", "cambricon_mlu": "mlu", "ascend_npu": "npu"}.get(platform, "cuda")
        backend = types.SimpleNamespace(is_available=lambda: available, is_bf16_supported=lambda: bf16)
        torch = types.SimpleNamespace(bfloat16="bf16", no_grad=lambda: lambda f: f, inference_mode=lambda: lambda f: f, device=lambda name: types.SimpleNamespace(type=name))
        setattr(torch, expected, backend)
        model = Mock()
        scope = dict(
            os=os,
            torch=torch,
            Path=Path,
            import_module=Mock(side_effect=ImportError),
            BaseRunner=object,
            AI_DEVICE=device_override or expected,
            GET_DTYPE=lambda: "bf16",
            HYMotionModel=model,
            RUNNER_REGISTER=lambda _: lambda cls: cls,
        )
        cls = definitions("lightx2v/models/runners/hymotion/hymotion_runner.py", {"HYMotionRunner"}, scope)["HYMotionRunner"]
        runner = cls()
        runner.config = dict(model_path="/unused/weights", **(config or {}))
        with patch.dict(os.environ, PLATFORM=platform):
            runner.init_modules()
        return runner, model

    def test_four_platforms_reach_same_model(self):
        for platform, device in [("cuda", "cuda"), ("metax_cuda", "cuda"), ("cambricon_mlu", "mlu"), ("ascend_npu", "npu")]:
            with self.subTest(platform=platform):
                _, model = self.runner(platform)
                self.assertEqual(model.call_args.args[1].type, device)

    def test_unavailable_devices_rejected(self):
        for platform in ["cuda", "metax_cuda", "cambricon_mlu", "ascend_npu"]:
            with self.subTest(platform=platform), self.assertRaises(RuntimeError):
                self.runner(platform, available=False)

    def test_device_platform_mismatch_rejected(self):
        with self.assertRaises(RuntimeError):
            self.runner("cambricon_mlu", device_override="cuda")

    def test_unsupported_platform_and_precision_rejected(self):
        with self.assertRaises(NotImplementedError):
            self.runner("unknown")
        for platform in ["cuda", "metax_cuda", "cambricon_mlu", "ascend_npu"]:
            with self.subTest(platform=platform), self.assertRaises(NotImplementedError):
                self.runner(platform, bf16=False)
        with self.assertRaises(ValueError):
            self.runner("cuda", config={"inference_dtype": "fp16"})

    def test_single_device_operator_constraints_retained(self):
        for config in [{"parallel": True}, {"cpu_offload": True}, {"attn_type": "flash_attn"}, {"feature_caching": "TeaCache"}]:
            with self.subTest(config=config), self.assertRaises(NotImplementedError):
                self.runner("cambricon_mlu", config=config)


class PrecisionTests(unittest.TestCase):
    def namespace(self, torch):
        return definitions(
            "lightx2v/models/networks/hymotion/weights/operators.py", {"native_precision", "preserve_native_precision"}, dict(os=os, torch=torch, contextmanager=contextmanager, wraps=wraps)
        )

    def test_other_platforms_never_access_npu(self):
        scope = self.namespace(types.SimpleNamespace())
        for platform in ["cuda", "metax_cuda", "cambricon_mlu"]:
            with self.subTest(platform=platform), patch.dict(os.environ, PLATFORM=platform):
                value = object()
                self.assertIs(scope["preserve_native_precision"](lambda x: x)(value), value)

    def test_npu_nested_failure_restores_flags(self):
        npu = types.SimpleNamespace(conv=types.SimpleNamespace(allow_hf32=True), matmul=types.SimpleNamespace(allow_hf32=False))
        scope = self.namespace(types.SimpleNamespace(npu=npu))

        @scope["preserve_native_precision"]
        def request():
            self.assertFalse(npu.conv.allow_hf32)
            self.assertFalse(npu.matmul.allow_hf32)
            with scope["native_precision"]():
                raise ValueError("request failed")

        with patch.dict(os.environ, PLATFORM="ascend_npu"), self.assertRaisesRegex(ValueError, "request failed"):
            request()
        self.assertTrue(npu.conv.allow_hf32)
        self.assertFalse(npu.matmul.allow_hf32)


class LauncherTests(unittest.TestCase):
    def launch(self, platform, arguments=(), entry="scripts/hymotion/run_hymotion.sh", **overrides):
        with tempfile.TemporaryDirectory() as tmp:
            executable = Path(tmp) / "python"
            captured = Path(tmp) / "request.json"
            executable.write_text(
                "#!/usr/bin/env python3\nimport json,os,sys\nfrom pathlib import Path\nPath(os.environ['CAPTURE']).write_text(json.dumps({'args':sys.argv[1:],'env':dict(os.environ)}))\n"
            )
            executable.chmod(0o755)
            env = dict(os.environ, PLATFORM=platform, PYTHON_BIN=str(executable), CAPTURE=str(captured), MODEL_PATH="/weights with spaces", OUTPUT_DIR="/outputs with spaces", PROMPT="A person walks.")
            for name in ["CUDA_VISIBLE_DEVICES", "MACA_VISIBLE_DEVICES", "MLU_VISIBLE_DEVICES", "ASCEND_RT_VISIBLE_DEVICES", "INPUT_TEXT_DIR", "SAVE_RESULT_PATH", "CONFIG_JSON", "SEED"]:
                env.pop(name, None)
            env.update(overrides)
            subprocess.run(["bash", str(ROOT / entry), *arguments], env=env, check=True, stdout=subprocess.DEVNULL)
            return json.loads(captured.read_text())

    def test_platform_entries_and_visible_device_defaults(self):
        for platform, entry, visible in [
            ("cuda", "scripts/hymotion/run_hymotion.sh", "CUDA_VISIBLE_DEVICES"),
            ("cambricon_mlu", "scripts/platforms/mlu/run_hymotion.sh", "MLU_VISIBLE_DEVICES"),
            ("metax_cuda", "scripts/platforms/metax/run_hymotion.sh", "MACA_VISIBLE_DEVICES"),
            ("ascend_npu", "scripts/platforms/ascend_npu/run_hymotion.sh", "ASCEND_RT_VISIBLE_DEVICES"),
        ]:
            with self.subTest(platform=platform):
                result = self.launch(platform, entry=entry)
                self.assertEqual(result["env"]["PLATFORM"], platform)
                self.assertEqual(result["env"][visible], "0")
                self.assertEqual(result["env"]["DTYPE"], "BF16")
                self.assertIn("/weights with spaces", result["args"])

    def test_batch_seed_and_output_arguments_are_preserved(self):
        args = ["--input_text_dir", "/inputs with spaces", "--seeds", "42", "43", "--output_dir", "/custom output", "--disable_rewrite", "--disable_duration_est"]
        result = self.launch("cambricon_mlu", args, MLU_VISIBLE_DEVICES="3", CONFIG_JSON="/config with spaces.json")
        self.assertEqual(result["args"][-len(args) :], args)
        self.assertNotIn("--prompt", result["args"])
        self.assertEqual(result["args"].count("--output_dir"), 1)
        self.assertEqual(result["env"]["MLU_VISIBLE_DEVICES"], "3")

    def test_metax_uses_requested_maca_device(self):
        result = self.launch("metax_cuda", MACA_VISIBLE_DEVICES="5")
        self.assertEqual(result["env"]["CUDA_VISIBLE_DEVICES"], "5")
        self.assertEqual(result["env"]["MACA_VISIBLE_DEVICES"], "5")


if __name__ == "__main__":
    unittest.main()
