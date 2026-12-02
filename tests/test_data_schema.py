from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from btd_rw.data import CMMLU_GROUPS, CMMLU_TO_GROUP, MMLU_PRO_DOMAINS, load_cmmlu


class TestDataSchema(unittest.TestCase):
    def test_public_label_inventory(self) -> None:
        self.assertEqual(len(MMLU_PRO_DOMAINS), 14)
        self.assertEqual(len(CMMLU_GROUPS), 5)
        self.assertEqual(len(CMMLU_TO_GROUP), 67)
        self.assertEqual(sum(len(subjects) for subjects in CMMLU_GROUPS.values()), 67)

    def test_cmmlu_loader_is_non_interactive(self) -> None:
        row = {"Question": "Question", "A": "a", "B": "b", "C": "c", "D": "d", "Answer": "B"}
        names = Mock(return_value=["anatomy", "unsupported_subject"])
        loader = Mock(return_value={"test": [row], "dev": [row]})
        datasets = SimpleNamespace(get_dataset_config_names=names, load_dataset=loader)
        with patch.dict("sys.modules", {"datasets": datasets}):
            rows = load_cmmlu()
        names.assert_called_once_with("haonan-li/cmmlu", trust_remote_code=True)
        loader.assert_called_once_with("haonan-li/cmmlu", "anatomy", trust_remote_code=True)
        self.assertEqual([row["source_split"] for row in rows], ["test", "dev"])
        self.assertTrue(all(row["answer"] == "B" for row in rows))


if __name__ == "__main__":
    unittest.main()
