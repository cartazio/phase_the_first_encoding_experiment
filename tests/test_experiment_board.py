"""Tests for atomic product-grid board state.

Author: Carter Schonwald
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import cast

from phase_the_first.experiment_board import (
    EXPERIMENT_BOARD_SCHEMA,
    ExperimentBoard,
)


class ExperimentBoardTests(unittest.TestCase):
    def test_create_update_and_reload(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "board.json"
            board = ExperimentBoard(path)
            created = board.create_row(
                "run-1",
                {
                    "treatment_id": "root257-singleton-summed-circular-logits",
                    "state": "queued",
                },
            )
            self.assertEqual(created["board_key"], "run-1")
            self.assertEqual(created["state"], "queued")

            updated = board.update_row("run-1", {"state": "running", "worker_pid": 42})
            self.assertEqual(updated["state"], "running")
            self.assertEqual(updated["worker_pid"], 42)
            self.assertEqual(ExperimentBoard(path).row("run-1")["state"], "running")

            payload = cast(
                dict[str, object], json.loads(path.read_text(encoding="utf-8"))
            )
            self.assertEqual(payload["schema"], EXPERIMENT_BOARD_SCHEMA)
            self.assertFalse(tuple(root.glob("*.tmp")))

    def test_duplicate_and_missing_rows_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            board = ExperimentBoard(Path(temporary) / "board.json")
            board.create_row("run-1", {"state": "queued"})
            with self.assertRaises(FileExistsError):
                board.create_row("run-1", {"state": "replacement"})
            with self.assertRaises(KeyError):
                board.update_row("missing", {"state": "running"})
            with self.assertRaises(KeyError):
                board.row("missing")


if __name__ == "__main__":
    unittest.main()
