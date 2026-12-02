from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from btd_rw import build_btd_rw
from btd_rw.io import read_config
from test_btd_rw import records


ROOT = Path(__file__).resolve().parents[1]


class TestDefaults(unittest.TestCase):
    def test_default_stream_is_b3t2_with_801010_split(self) -> None:
        config = read_config(ROOT / "configs/stream/b3t2.yaml")
        self.assertEqual(config["btd_rw"]["seed"], 0)
        self.assertEqual(config["btd_rw"]["block_size"], 3)
        self.assertEqual(config["btd_rw"]["transition_phases_between_blocks"], 2)
        with tempfile.TemporaryDirectory() as directory:
            metadata = build_btd_rw(records(), directory, config["btd_rw"])
            self.assertEqual(metadata["split_policy"]["ratios"], [0.8, 0.1, 0.1])
            self.assertEqual(metadata["split_counts"], {"train": 304, "validation": 38, "test": 38})
            self.assertEqual(metadata["class_design"]["phase_count"], 19)

    def test_default_sled_preset(self) -> None:
        config = read_config(ROOT / "configs/sled_lora/qwen3_4b.yaml")
        self.assertEqual(config["model"], "Qwen/Qwen3-4B")
        self.assertEqual(config["feature"]["bypass_block"], 29)
        expected = {
            "penalty_scale": 0.25, "radius_std_mult": 1.25,
            "min_new_evidence": 150, "micro_deploy_min": 150,
            "lambda_size_fixed": 0.75, "copy_enabled": True,
        }
        for key, value in expected.items():
            self.assertEqual(config["rmed"][key], value)
        training = config["training"]
        self.assertEqual(training["seed"], 0)
        self.assertEqual(training["batch_size"] * training["grad_accum"], 8)
        self.assertEqual(training["epochs"], 1.0)
        self.assertEqual(training["max_seq_len"], 1536)
        self.assertEqual(training["learning_rate"], 1e-4)
        self.assertEqual(training["lora_r"], 16)
        self.assertTrue(training["gradient_checkpointing"])

    def test_stream_module_does_not_import_model_dependencies(self) -> None:
        code = (
            "import sys; import btd_rw; import btd_rw.data; "
            "blocked = {'sled_lora', 'torch', 'transformers', 'peft', 'datasets', 'numpy'}; "
            "assert not blocked.intersection(sys.modules)"
        )
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_cli_help_without_model_dependencies(self) -> None:
        modules = [
            "btd_rw.cli", "sled_lora.cli.extract_features", "sled_lora.cli.cluster",
            "sled_lora.cli.train", "sled_lora.cli.evaluate",
        ]
        for module in modules:
            with self.subTest(module=module):
                result = subprocess.run(
                    [sys.executable, "-m", module, "--help"], capture_output=True, text=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("--config", result.stdout)

    def test_training_defaults_to_final_testing_without_model_imports(self) -> None:
        result = subprocess.run(
            [sys.executable, "-m", "sled_lora.cli.train", "--config", "unused.yaml",
             "--assignments", "unused", "--cluster", "unused", "--output", "unused"],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("default final testing requires --stream-root and --feature-root", result.stderr)
        self.assertNotIn("ModuleNotFoundError", result.stderr)


if __name__ == "__main__":
    unittest.main()
