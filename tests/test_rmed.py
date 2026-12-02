from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from sled_lora.rmed import State, route_frozen, run_phase, save_snapshot


PARAMS = {
    "penalty_scale": 0.25, "split_penalty_scale": 1.0, "split_max_iter": 8,
    "min_new_evidence": 4, "micro_deploy_min": 4, "radius_std_mult": 1.25,
    "cold_start_radius": 0.25, "radius_floor": 0.02, "radius_ceiling": 0.8,
    "lambda_size_fixed": 0.75, "copy_enabled": True,
    "copy_margin_factor": 0.15, "copy_margin_floor": 0.01,
    "max_copy_per_sample": None,
}


class TestRMED(unittest.TestCase):
    def test_phase_update_snapshot_and_frozen_route(self) -> None:
        rng = np.random.default_rng(7)
        left = rng.normal(loc=[1.0, 0.0], scale=0.03, size=(12, 2))
        right = rng.normal(loc=[0.0, 1.0], scale=0.03, size=(12, 2))
        values = np.concatenate([left, right]).astype(np.float32)
        rows = [{"sample_uid": f"row-{index}", "phase_id": 0, "class_name": "x"} for index in range(len(values))]
        state = State(2)
        assignments, candidates, metrics = run_phase(state, values, rows, 0, PARAMS)
        self.assertGreaterEqual(len(state.experts), 1)
        self.assertGreaterEqual(len(assignments), len(rows))
        self.assertTrue(candidates)
        self.assertEqual(metrics["sample_count"], len(rows))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "snapshot.npz"
            save_snapshot(path, state, PARAMS)
            routed = route_frozen(values, np.load(path, allow_pickle=True), PARAMS)
            self.assertEqual(len(routed), len(values))
            self.assertTrue(all("primary_expert" in row for row in routed))

    def test_frozen_router_never_selects_an_undeployable_expert(self) -> None:
        snapshot = {
            "centers": np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
            "expert_ids": np.asarray([10, 20], dtype=np.int64),
            "n_primary_records": np.asarray([100, 100], dtype=np.int64),
            "deployable": np.asarray([False, True], dtype=np.bool_),
            "radius": np.asarray([1.0, 1.0], dtype=np.float32),
        }
        routed = route_frozen(
            np.asarray([[1.0, 0.0]], dtype=np.float32), snapshot, PARAMS,
        )
        self.assertEqual(routed[0]["primary_expert"], 20)
        self.assertEqual(routed[0]["assigned_experts"], [20])

    def test_frozen_router_rejects_a_phase_without_deployable_experts(self) -> None:
        snapshot = {
            "centers": np.asarray([[1.0, 0.0]], dtype=np.float32),
            "expert_ids": np.asarray([10], dtype=np.int64),
            "n_primary_records": np.asarray([100], dtype=np.int64),
            "deployable": np.asarray([False], dtype=np.bool_),
            "radius": np.asarray([1.0], dtype=np.float32),
        }
        with self.assertRaisesRegex(ValueError, "deployable"):
            route_frozen(np.asarray([[1.0, 0.0]], dtype=np.float32), snapshot, PARAMS)


if __name__ == "__main__":
    unittest.main()
