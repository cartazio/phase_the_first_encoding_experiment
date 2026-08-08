"""Regression tests for experiment-dashboard journal discovery.

Author: Carter Schonwald
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import cast

from phase_the_first.experiment_dashboard.index import RunStore


class RunStoreJournalDiscoveryTest(unittest.TestCase):
    def test_indexes_jsonl_and_ndjson_journals(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = (
                {"event": "start", "config": {"steps": 1}},
                {"event": "measurement", "step": 1, "bpb/train": 2.0},
            )
            contents = "".join(json.dumps(record) + "\n" for record in records)
            (root / "legacy.jsonl").write_text(contents, encoding="utf-8")
            (root / "current.ndjson").write_text(contents, encoding="utf-8")
            (root / "ignored.txt").write_text(contents, encoding="utf-8")

            summaries = RunStore(root).summaries()

            raw_runs = summaries["runs"]
            self.assertIsInstance(raw_runs, list)
            runs = cast(list[dict[str, object]], raw_runs)
            self.assertEqual(
                {run["id"] for run in runs},
                {"legacy", "current"},
            )
            self.assertTrue(all(run["last_step"] == 1 for run in runs))
            self.assertTrue(
                all(
                    "bpb/train" in cast(list[str], run["metrics"])
                    for run in runs
                )
            )


if __name__ == "__main__":
    unittest.main()
