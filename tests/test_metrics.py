from __future__ import annotations

import unittest

from sled_lora.metrics import summarize_continual_matrix


class TestContinualMetrics(unittest.TestCase):
    def test_lower_triangular_summary(self) -> None:
        rows = [
            {"checkpoint_phase": 0, "test_phase": 0, "accuracy": 0.80},
            {"checkpoint_phase": 1, "test_phase": 0, "accuracy": 0.70},
            {"checkpoint_phase": 1, "test_phase": 1, "accuracy": 0.90},
            {"checkpoint_phase": 2, "test_phase": 0, "accuracy": 0.60},
            {"checkpoint_phase": 2, "test_phase": 1, "accuracy": 0.85},
            {"checkpoint_phase": 2, "test_phase": 2, "accuracy": 0.95},
        ]
        metrics = summarize_continual_matrix(rows)
        self.assertAlmostEqual(metrics["last"], 0.80)
        self.assertAlmostEqual(metrics["last_phase_accuracy"], 0.95)
        self.assertAlmostEqual(metrics["average_seen_accuracy"], 0.80)
        self.assertAlmostEqual(metrics["backward_transfer"], -0.125)
        self.assertAlmostEqual(metrics["average_forgetting"], 0.125)

    def test_missing_lower_triangle_entry_is_rejected(self) -> None:
        rows = [
            {"checkpoint_phase": 0, "test_phase": 0, "accuracy": 0.80},
            {"checkpoint_phase": 1, "test_phase": 1, "accuracy": 0.90},
        ]
        with self.assertRaisesRegex(ValueError, "missing"):
            summarize_continual_matrix(rows)


if __name__ == "__main__":
    unittest.main()
