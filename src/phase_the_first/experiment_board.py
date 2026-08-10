"""Atomic single-writer state for durable experiment-grid tracking.

Author: Carter Schonwald
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

EXPERIMENT_BOARD_SCHEMA = "phase_the_first.experiment_board.v1"


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


class ExperimentBoard:
    """A fail-closed atomic JSON board for one sequential experiment worker."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def _read(self) -> dict[str, object]:
        if not self.path.exists():
            return {
                "schema": EXPERIMENT_BOARD_SCHEMA,
                "updated_at_utc": utc_now(),
                "rows": {},
            }
        payload = cast(
            dict[str, object], json.loads(self.path.read_text(encoding="utf-8"))
        )
        if payload.get("schema") != EXPERIMENT_BOARD_SCHEMA:
            raise ValueError(f"experiment board schema differs: {self.path}")
        if not isinstance(payload.get("rows"), dict):
            raise TypeError(f"experiment board rows are not an object: {self.path}")
        return payload

    def _write(self, payload: dict[str, object]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload["updated_at_utc"] = utc_now()
        temporary = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
        if temporary.exists():
            raise FileExistsError(temporary)
        try:
            temporary.write_text(
                json.dumps(payload, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            os.replace(temporary, self.path)
        finally:
            if temporary.exists():
                temporary.unlink()

    @staticmethod
    def _rows(payload: dict[str, object]) -> dict[str, object]:
        return cast(dict[str, object], payload["rows"])

    def create_row(self, key: str, row: dict[str, object]) -> dict[str, object]:
        payload = self._read()
        rows = self._rows(payload)
        if key in rows:
            raise FileExistsError(f"experiment board row already exists: {key}")
        created = utc_now()
        record = {
            **row,
            "board_key": key,
            "created_at_utc": created,
            "updated_at_utc": created,
        }
        rows[key] = record
        self._write(payload)
        return record

    def update_row(self, key: str, changes: dict[str, object]) -> dict[str, object]:
        payload = self._read()
        rows = self._rows(payload)
        current = rows.get(key)
        if not isinstance(current, dict):
            raise KeyError(f"experiment board row does not exist: {key}")
        record = cast(dict[str, object], current)
        record.update(changes)
        record["updated_at_utc"] = utc_now()
        self._write(payload)
        return record

    def row(self, key: str) -> dict[str, object]:
        current = self._rows(self._read()).get(key)
        if not isinstance(current, dict):
            raise KeyError(f"experiment board row does not exist: {key}")
        return cast(dict[str, object], current)
