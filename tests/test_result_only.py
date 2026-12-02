from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


HAS_MODEL_DEPS = all(importlib.util.find_spec(name) for name in ("torch", "peft", "transformers"))


@unittest.skipUnless(HAS_MODEL_DEPS, "optional model dependencies not installed")
class TestResultOnly(unittest.TestCase):
    def test_latest_states_survive_phase_changes_without_weight_files(self) -> None:
        import numpy as np
        import torch
        from transformers import GPT2Config, GPT2LMHeadModel
        from btd_rw.io import write_jsonl, read_json
        from sled_lora.training import train_adapter_bank
        from sled_lora.inference import evaluate_final_states

        class Tokenizer:
            pad_token_id = 0
            eos_token = "!"

        config = {
            "device": "cpu", "dtype": "float32", "seed": 0,
            "gradient_checkpointing": False, "lora_r": 2, "lora_alpha": 4,
            "lora_dropout": 0.0, "target_modules": ["c_attn"],
        }

        def base_model(*args, **kwargs):
            return GPT2LMHeadModel(GPT2Config(
                vocab_size=32, n_positions=16, n_embd=16, n_layer=1, n_head=2,
            ))

        calls = []

        def train_phase(model, tokenizer, rows, config, device, seed):
            expert = rows[0]["expert_id"]
            expected = 1.0 if len(calls) == 2 else 0.0
            with torch.no_grad():
                for name, parameter in model.named_parameters():
                    if "lora_B" in name:
                        self.assertTrue(torch.all(parameter == expected))
                        parameter.add_(expert + 1)
            calls.append(expert)
            return {"row_count": len(rows), "optimizer_steps": 1, "final_loss": 0.0}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            assignments, cluster, output = root / "assignments", root / "cluster", root / "results"
            write_jsonl(assignments / "phase_00.jsonl", [{"expert_id": 0}, {"expert_id": 1}])
            write_jsonl(assignments / "phase_01.jsonl", [{"expert_id": 0}])
            (cluster / "snapshots").mkdir(parents=True)
            for phase in (0, 1):
                np.savez(cluster / "snapshots" / f"phase_{phase:02d}.npz", expert_ids=[0, 1], deployable=[True, True])
            with patch("sled_lora.training.AutoModelForCausalLM.from_pretrained", side_effect=base_model), \
                 patch("sled_lora.training.AutoTokenizer.from_pretrained", return_value=Tokenizer()), \
                 patch("sled_lora.training._train_phase", side_effect=train_phase):
                states = train_adapter_bank("tiny", assignments, cluster, output, config)
            self.assertEqual(calls, [0, 1, 0])
            self.assertEqual(set(states), {0, 1})
            for state in states.values():
                self.assertTrue(all(value.device.type == "cpu" for value in state.values()))
                self.assertTrue(all(torch.all(value == 2.0) for key, value in state.items() if "lora_B" in key))
            self.assertEqual([path.name for path in output.iterdir()], ["training_summary.json"])
            self.assertEqual(read_json(output / "training_summary.json")["phase_training"][-1]["resumed_from"], "memory")

            test_stream = root / "stream"
            for phase in (0, 1):
                write_jsonl(test_stream / f"phase_{phase:02d}.jsonl", [{"phase_id": phase}])

            def route(*args, test_phase, checkpoint_phase, **kwargs):
                self.assertEqual(checkpoint_phase, 1)
                return [{"phase_id": test_phase, "primary_expert": test_phase, "class_name": f"class{test_phase}"}]

            def score(model, tokenizer, rows, *args):
                for name, parameter in model.named_parameters():
                    if "lora_B" in name:
                        self.assertTrue(torch.all(parameter == 2.0))
                return [{**row, "correct": 1} for row in rows]

            with patch("sled_lora.inference.AutoModelForCausalLM.from_pretrained", side_effect=base_model), \
                 patch("sled_lora.inference.AutoTokenizer.from_pretrained", return_value=Tokenizer()), \
                 patch("sled_lora.inference._route_test_phase", side_effect=route), \
                 patch("sled_lora.inference._score_group", side_effect=score):
                metrics = evaluate_final_states(
                    "tiny", test_stream, root / "features", cluster, states, output,
                    {}, config, {"device": "cpu", "dtype": "float32", "batch_size": 8, "max_length": 16},
                )
            self.assertEqual(metrics["count"], 2)
            self.assertEqual(metrics["accuracy"], 1.0)
            self.assertFalse(metrics["saved_weights"])
            self.assertFalse(list(root.rglob("*.safetensors")))
            self.assertFalse(list(root.rglob("*.bin")))
            self.assertFalse((output / "phase_banks").exists())


if __name__ == "__main__":
    unittest.main()
