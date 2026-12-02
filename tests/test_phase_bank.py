from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from btd_rw.io import read_json, write_json
from sled_lora.phase_bank import materialize_phase_banks, phase_adapter_paths


def _snapshot(path: Path, deployable: list[bool]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = len(deployable)
    np.savez_compressed(
        path,
        centers=np.eye(count, dtype=np.float32),
        expert_ids=np.arange(count, dtype=np.int64),
        created_phase=np.zeros(count, dtype=np.int64),
        n_train_records=np.ones(count, dtype=np.int64),
        n_primary_records=np.ones(count, dtype=np.int64),
        n_copy_records=np.zeros(count, dtype=np.int64),
        deployable=np.asarray(deployable, dtype=np.bool_),
        radius=np.ones(count, dtype=np.float32),
    )


def _checkpoint(path: Path, marker: str) -> None:
    path.mkdir(parents=True, exist_ok=False)
    write_json(path / "adapter_config.json", {"marker": marker})
    (path / "adapter_model.safetensors").write_bytes(marker.encode("ascii"))


class TestPhaseBank(unittest.TestCase):
    def test_materialization_uses_only_state_available_at_each_phase(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cluster = root / "cluster"
            history = root / "output" / "expert_history"
            _snapshot(cluster / "snapshots" / "phase_00.npz", [True, False])
            _snapshot(cluster / "snapshots" / "phase_01.npz", [True, True])
            _checkpoint(history / "expert_000" / "after_phase_00", "expert0-phase0")
            _checkpoint(history / "expert_000" / "after_phase_01", "expert0-phase1")
            _checkpoint(history / "expert_001" / "after_phase_01", "expert1-phase1")

            manifests = materialize_phase_banks(cluster, history, root / "output")
            self.assertEqual([item["phase_id"] for item in manifests], [0, 1])
            phase0 = read_json(
                root / "output" / "phase_banks" / "phase_00" / "bank_manifest.json"
            )
            phase1 = read_json(
                root / "output" / "phase_banks" / "phase_01" / "bank_manifest.json"
            )
            self.assertEqual(phase0["deployable_expert_ids"], [0])
            self.assertEqual(phase0["adapters"]["0"]["state_after_phase"], 0)
            self.assertEqual(phase1["deployable_expert_ids"], [0, 1])
            self.assertEqual(phase1["adapters"]["0"]["state_after_phase"], 1)
            phase0_adapter = phase_adapter_paths(root / "output", 0, [0])[0]
            self.assertEqual(
                (phase0_adapter / "adapter_model.safetensors").read_bytes(),
                b"expert0-phase0",
            )

    def test_future_state_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            phase_root = root / "phase_banks" / "phase_00"
            _checkpoint(phase_root / "adapters" / "expert_000", "future")
            write_json(phase_root / "bank_manifest.json", {
                "phase_id": 0,
                "deployable_expert_ids": [0],
                "adapters": {"0": {
                    "path": "adapters/expert_000",
                    "state_after_phase": 1,
                }},
            })
            with self.assertRaisesRegex(ValueError, "future adapter state"):
                phase_adapter_paths(root, 0, [0])


if __name__ == "__main__":
    unittest.main()
