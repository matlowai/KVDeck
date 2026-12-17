"""Pure-stdlib unit tests for `hf_space/launch.py` 1-env-var Apache-2.0 model presets."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest import mock


def _load_launch_module():
    launch_path = Path(__file__).resolve().parents[1] / "hf_space" / "launch.py"
    spec = importlib.util.spec_from_file_location("hf_space_launch", launch_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["hf_space_launch"] = mod
    spec.loader.exec_module(mod)
    return mod


class TestHFSpacePresets(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.launch = _load_launch_module()

    def test_all_five_apache2_presets_and_zero_torch_import(self) -> None:
        presets = self.launch.SPACE_MODEL_PRESETS
        expected = {
            "olmicro-2.7b-gpu": ("allenai/olmicro-2.7b-base", "olmicro_nope_gdn"),
            "olmicro-810m-cpu": ("allenai/olmicro-810m-base", "olmicro_nope_gdn"),
            "olmicro-275m-cpu": ("allenai/olmicro-275m-base", "olmicro_nope_gdn"),
            "qwen35-0.8b-cpu": ("Qwen/Qwen3.5-0.8B", "qwen35_gdn_imrope"),
            "qwen25-0.5b-cpu": ("Qwen/Qwen2.5-0.5B-Instruct", "rope_standard"),
        }
        for key, (model, arch) in expected.items():
            self.assertIn(key, presets)
            p = presets[key]
            self.assertEqual(p.model, model)
            self.assertEqual(p.arch, arch)
            self.assertEqual(p.license, "Apache-2.0")

        # Verify zero eager torch import in a clean subprocess
        launch_path = Path(__file__).resolve().parents[1] / "hf_space" / "launch.py"
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        code = (
            "import importlib.util, sys\n"
            f"spec = importlib.util.spec_from_file_location('hf_space_launch', {str(launch_path)!r})\n"
            "mod = importlib.util.module_from_spec(spec)\n"
            "sys.modules['hf_space_launch'] = mod\n"
            "spec.loader.exec_module(mod)\n"
            "argv = mod.build_server_argv(env={'KVLINK_PRESET': 'olmicro-810m-cpu'})\n"
            "assert 'allenai/olmicro-810m-base' in argv\n"
            "assert 'torch' not in sys.modules, 'torch eagerly imported!'\n"
            "print('OK_ZERO_TORCH_HF_SPACE')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}\nstdout={proc.stdout}")
        self.assertIn("OK_ZERO_TORCH_HF_SPACE", proc.stdout)

    def test_auto_preset_and_aliases_and_explicit_override(self) -> None:
        # CPU-only auto resolves to olmicro-810m-cpu
        p_cpu = self.launch.resolve_space_preset("auto", env={"CUDA_VISIBLE_DEVICES": ""})
        self.assertEqual(p_cpu.preset_id, "olmicro-810m-cpu")

        # GPU auto resolves to olmicro-2.7b-gpu
        with mock.patch.object(self.launch, "detect_gpu_available", return_value=True):
            p_gpu = self.launch.resolve_space_preset("auto", env={})
        self.assertEqual(p_gpu.preset_id, "olmicro-2.7b-gpu")

        # Aliases resolve deterministically
        self.assertEqual(self.launch.resolve_space_preset("cpu-fast").model, "allenai/olmicro-275m-base")
        self.assertEqual(self.launch.resolve_space_preset("qwen3.5-0.8b").model, "Qwen/Qwen3.5-0.8B")
        self.assertEqual(self.launch.resolve_space_preset("qwen2.5-0.5b").model, "Qwen/Qwen2.5-0.5B-Instruct")
        self.assertEqual(self.launch.resolve_space_preset("zerogpu").model, "allenai/olmicro-2.7b-base")

        # build_server_argv honors 1-env-var preset AND explicit KVLINK_MODEL override
        argv = self.launch.build_server_argv(
            env={"KVLINK_PRESET": "olmicro-275m-cpu", "PORT": "7860"},
            python_executable="/usr/bin/python3",
        )
        self.assertIn("allenai/olmicro-275m-base", argv)
        self.assertIn("olmicro_nope_gdn", argv)
        self.assertIn("cpu", argv)
        self.assertIn("--trust-remote-code", argv)

        argv_override = self.launch.build_server_argv(
            env={"KVLINK_PRESET": "olmicro-810m-cpu", "KVLINK_MODEL": "custom/org-model", "KVLINK_ARCH": "rope_standard"},
            python_executable="/usr/bin/python3",
        )
        self.assertIn("custom/org-model", argv_override)
        self.assertIn("rope_standard", argv_override)

        with self.assertRaises(ValueError):
            self.launch.resolve_space_preset("nonexistent-preset")


if __name__ == "__main__":
    unittest.main()
