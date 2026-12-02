from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from btd_rw import build_btd_rw
from btd_rw.io import read_config, read_json, read_jsonl
from sled_lora.rmed import cluster_stream, route_frozen
from test_btd_rw import records


ROOT = Path(__file__).resolve().parents[1]


class TestPipeline(unittest.TestCase):
    def test_stream_to_clustering_and_frozen_routing(self) -> None:
        stream_config = read_config(ROOT / "configs/stream/b3t2.yaml")["btd_rw"]
        params = read_config(ROOT / "configs/sled_lora/qwen3_4b.yaml")["rmed"]
        # Smaller evidence thresholds keep this synthetic fixture lightweight.
        params.update(min_new_evidence=4, micro_deploy_min=4)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metadata = build_btd_rw(records(), root / "data", stream_config)
            features = root / "features"
            features.mkdir()
            stream = root / "data/stream/train"
            for path in sorted(stream.glob("phase_*.jsonl")):
                rows = list(read_jsonl(path))
                vectors = np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (len(rows), 1))
                np.savez_compressed(
                    features / f"{path.stem}.npz", features=vectors,
                    sample_uid=np.array([row["sample_uid"] for row in rows]),
                )
            output = root / "cluster"
            cluster_stream(stream, features, output, params)
            self.assertEqual(len(list((output / "snapshots").glob("phase_*.npz"))), 19)
            summary = read_json(output / "summary.json")
            self.assertEqual(summary["primary_record_count"], metadata["split_counts"]["train"])
            self.assertGreaterEqual(summary["deployable_expert_count"], 1)
            with np.load(output / "final_experts.npz", allow_pickle=True) as snapshot:
                routes = route_frozen(np.array([[1.0, 0.0]], dtype=np.float32), snapshot, params)
                self.assertIn(routes[0]["primary_expert"], snapshot["expert_ids"].tolist())


if __name__ == "__main__":
    unittest.main()
