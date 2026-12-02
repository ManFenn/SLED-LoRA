from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from btd_rw import build_btd_rw, split_records_801010


def records() -> list[dict]:
    output = []
    for class_id in range(19):
        for row_id in range(20):
            output.append({
                "sample_uid": f"c{class_id:02d}-{row_id:02d}",
                "class_name": f"source::class_{class_id:02d}",
                "dataset_name": "source", "source_split": "raw",
                "question": f"question {class_id}-{row_id}",
                "options": ["one", "two", "three", "four"],
                "answer": "A", "answer_index": 0, "answer_text": "one",
                "prompt": f"question {class_id}-{row_id}\nA. one\nB. two\nC. three\nD. four\nAnswer:",
            })
    return output


CONFIG = {
    "seed": 0, "block_size": 3, "stable_phases_per_block": 1,
    "transition_phases_between_blocks": 2, "stable_classes_per_phase": 3,
    "transition_classes_per_phase": 3, "alpha_base": 0.3,
    "alpha_scale": 10.0, "capacity_temperature": 0.5,
}


class TestBTDRW(unittest.TestCase):
    def test_stratified_801010(self) -> None:
        split = split_records_801010(records(), seed=0)
        self.assertTrue(all(len(rows) == 16 for rows in split["train"].values()))
        self.assertTrue(all(len(rows) == 2 for rows in split["validation"].values()))
        self.assertTrue(all(len(rows) == 2 for rows in split["test"].values()))

    def test_complete_b3t2_stream(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            metadata = build_btd_rw(records(), directory, CONFIG)
            self.assertEqual(metadata["split_counts"], {"train": 304, "validation": 38, "test": 38})
            self.assertEqual(metadata["class_design"]["phase_count"], 19)
            for split, expected in (("train", 304), ("validation", 38), ("test", 38)):
                paths = sorted((Path(directory) / "stream" / split).glob("phase_*.jsonl"))
                self.assertEqual(len(paths), 19)
                rows = [json.loads(line) for path in paths for line in path.read_text().splitlines()]
                self.assertEqual(len(rows), expected)
                self.assertEqual(len({row["sample_uid"] for row in rows}), expected)

    def test_splits_are_disjoint_and_reproducible(self) -> None:
        source = records()
        first = split_records_801010(source, seed=0)
        second = split_records_801010(source, seed=0)
        self.assertEqual(first, second)
        identifiers = [
            {row["sample_uid"] for rows in first[split].values() for row in rows}
            for split in ("train", "validation", "test")
        ]
        for index, values in enumerate(identifiers):
            for other in identifiers[index + 1:]:
                self.assertFalse(values & other)
        self.assertEqual(set.union(*identifiers), {row["sample_uid"] for row in source})

    def test_small_class_uses_cumulative_floor_rounding(self) -> None:
        source = [dict(row, class_name="one_class") for row in records()[:13]]
        split = split_records_801010(source, seed=0)
        self.assertEqual(
            [len(split[name]["one_class"]) for name in ("train", "validation", "test")],
            [10, 1, 2],
        )


if __name__ == "__main__":
    unittest.main()
