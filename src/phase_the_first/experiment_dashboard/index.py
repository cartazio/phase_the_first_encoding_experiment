"""Incremental, typed index over append-only experiment journals."""

from __future__ import annotations

import json
import math
import re
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

NON_METRICS = frozenset(
    {
        "event",
        "step",
        "targets_seen",
        "training_seconds",
        "experiment_seconds",
        "train_bpb",
        "validation_bpb",
        "ood_validation_bpb",
        "phase_logit_rms",
        "scalar_logit_rms",
        "gradient_norm",
        "learning_rate",
        "targets_per_training_second",
        "peak_memory_bytes",
    }
)
ACTIVE_WINDOW_NS = 30_000_000_000
JOURNAL_SUFFIXES = frozenset({".jsonl", ".ndjson"})


def _integer_list(value: object) -> list[int]:
    if not isinstance(value, list):
        return []
    return [item for item in cast(list[object], value) if isinstance(item, int)]


@dataclass
class ScalarSeries:
    steps: list[int] = field(default_factory=list[int])
    values: list[float] = field(default_factory=list[float])

    def append(self, step: int, value: float) -> None:
        self.steps.append(step)
        self.values.append(value)

    def payload(self) -> dict[str, list[int] | list[float]]:
        return {"steps": self.steps, "values": self.values}


@dataclass
class RunLog:
    path: Path
    offset: int = 0
    metadata: dict[str, object] = field(default_factory=dict[str, object])
    metrics: dict[str, ScalarSeries] = field(default_factory=dict[str, ScalarSeries])
    raw_tail: deque[str] = field(default_factory=lambda: deque[str](maxlen=30))
    last_step: int = 0
    revision: int = 0
    parse_errors: int = 0
    modified_ns: int = 0

    @property
    def run_id(self) -> str:
        return self.path.stem

    def reset(self) -> None:
        self.offset = 0
        self.metadata.clear()
        self.metrics.clear()
        self.raw_tail.clear()
        self.last_step = 0
        self.revision += 1
        self.parse_errors = 0

    def refresh(self) -> bool:
        stat = self.path.stat()
        if stat.st_size < self.offset:
            self.reset()
        if stat.st_size == self.offset:
            self.modified_ns = stat.st_mtime_ns
            return False

        with self.path.open("rb") as stream:
            stream.seek(self.offset)
            appended = stream.read()
        complete_bytes = appended.rfind(b"\n") + 1
        if complete_bytes == 0:
            return False

        changed = False
        for encoded_line in appended[:complete_bytes].splitlines():
            line = encoded_line.decode("utf-8", errors="replace")
            if not line:
                continue
            self.raw_tail.append(line)
            try:
                record = cast(dict[str, object], json.loads(line))
            except (json.JSONDecodeError, UnicodeDecodeError):
                self.parse_errors += 1
                continue
            self._accept(record)
            changed = True

        self.offset += complete_bytes
        self.modified_ns = stat.st_mtime_ns
        if changed:
            self.revision += 1
        return changed

    def _accept(self, record: dict[str, object]) -> None:
        event = record.get("event")
        if event == "start" and not self.metadata:
            self.metadata = record
            parameter_count = _finite_number(record.get("parameters"))
            if parameter_count is not None:
                self._append("model/parameters", 0, parameter_count)

        step_value = record.get("step")
        if not isinstance(step_value, int) or isinstance(step_value, bool):
            return
        self.last_step = max(self.last_step, step_value)
        for key, raw_value in record.items():
            if key in NON_METRICS:
                continue
            if "/" not in key:
                continue
            value = _finite_number(raw_value)
            if value is None:
                continue
            self._append(key, step_value, value)

    def _append(self, name: str, step: int, value: float) -> None:
        self.metrics.setdefault(name, ScalarSeries()).append(step, value)

    def config(self) -> dict[str, object]:
        raw_config = self.metadata.get("config")
        if not isinstance(raw_config, dict):
            return {}
        return cast(dict[str, object], raw_config)

    def display_name(self) -> str:
        config = self.config()
        architecture = str(self.metadata.get("architecture_key", "run"))
        layers = config.get("layers")
        encoding = config.get("token_encoding")
        readout = config.get("readout_flavor")
        if architecture.startswith("pure_phase"):
            if "sequence_harmonic_spectral" in architecture:
                harmonics = config.get("attention_score_harmonics")
                modes = _integer_list(harmonics)
                mode_name = ",".join(str(mode) for mode in modes) or "?"
                return f"SeqH m{mode_name} · compact amp+phase · L{layers or '?'}"
            encoding_name = {
                "binary_bits": "binary bits",
                "prime_binary_bits": "prime binary bits",
                "coprime_residues": "coprime residues",
            }.get(str(encoding), str(encoding or "phase"))
            if readout == "fixed_bit_coordinates":
                readout_name = (
                    "orthogonal ray"
                    if encoding == "centered_orthogonal_bits"
                    else "fixed arc"
                )
            else:
                readout_name = "learned head"
            residual_initialization = config.get("residual_output_initialization")
            scale_name = (
                "depth-scaled"
                if residual_initialization == "depth_scaled_xavier"
                else "unscaled"
            )
            return f"P{layers or '?'} · {encoding_name} · {scale_name} · {readout_name}"
        return self.run_id

    def group_name(self) -> str:
        config = self.config()
        architecture = str(self.metadata.get("architecture_key", "unclassified"))
        layers = config.get("layers")
        if architecture.startswith("pure_phase"):
            return f"pure phase · L{layers or '?'}"
        return architecture.split(".", maxsplit=1)[0].replace("_", " ")

    def state(self, now_ns: int) -> str:
        planned_steps = self.config().get("steps")
        if isinstance(planned_steps, int) and self.last_step >= planned_steps:
            return "complete"
        if now_ns - self.modified_ns < ACTIVE_WINDOW_NS:
            return "active"
        if self.last_step:
            return "interrupted"
        return "pending"

    def summary(self, now_ns: int) -> dict[str, object]:
        config = self.config()
        useful_config_keys = (
            "token_encoding",
            "layers",
            "model_width",
            "phase_hidden_dimensions",
            "scalar_hidden_dimensions",
            "seed",
            "steps",
            "batch_size",
            "sequence_length",
            "initialization",
            "residual_output_initialization",
            "readout_flavor",
        )
        return {
            "id": self.run_id,
            "name": self.display_name(),
            "group": self.group_name(),
            "state": self.state(now_ns),
            "last_step": self.last_step,
            "modified_ns": self.modified_ns,
            "revision": self.revision,
            "parse_errors": self.parse_errors,
            "metrics": sorted(self.metrics),
            "config": {key: config[key] for key in useful_config_keys if key in config},
            "architecture": self.metadata.get("architecture_key"),
            "attention": self.metadata.get("attention"),
            "git_commit": self.metadata.get("git_commit"),
            "corpus_hash": self.metadata.get("corpus_content_hash"),
        }

    def series_payload(self, pattern: re.Pattern[str] | None) -> dict[str, object]:
        series = {
            name: values.payload()
            for name, values in self.metrics.items()
            if pattern is None or pattern.search(name)
        }
        return {
            "id": self.run_id,
            "name": self.display_name(),
            "group": self.group_name(),
            "state": self.state(time.time_ns()),
            "last_step": self.last_step,
            "config": self.config(),
            "series": series,
            "raw_tail": list(self.raw_tail),
        }


class RunStore:
    """Indexes each journal byte once and exposes compact browser payloads."""

    def __init__(self, log_directory: Path) -> None:
        self.log_directory = log_directory.resolve()
        self._runs: dict[str, RunLog] = {}
        self.revision = 0

    def refresh(self) -> bool:
        changed = False
        journal_paths = (
            path
            for path in self.log_directory.iterdir()
            if path.is_file() and path.suffix.lower() in JOURNAL_SUFFIXES
        )
        for path in sorted(journal_paths):
            resolved = path.resolve()
            run = self._runs.get(resolved.stem)
            if run is None:
                run = RunLog(resolved)
                self._runs[resolved.stem] = run
                changed = True
            changed = run.refresh() or changed
        if changed:
            self.revision += 1
        return changed

    def summaries(self) -> dict[str, object]:
        self.refresh()
        now_ns = time.time_ns()
        runs = sorted(
            (run.summary(now_ns) for run in self._runs.values()),
            key=lambda summary: cast(int, summary["modified_ns"]),
            reverse=True,
        )
        return {"revision": self.revision, "runs": runs}

    def series(
        self, run_ids: list[str], metric_pattern: str | None
    ) -> dict[str, object]:
        self.refresh()
        pattern: re.Pattern[str] | None = None
        if metric_pattern:
            pattern = re.compile(metric_pattern, flags=re.IGNORECASE)
        selected = [
            self._runs[run_id].series_payload(pattern)
            for run_id in run_ids
            if run_id in self._runs
        ]
        return {"revision": self.revision, "runs": selected}


def _finite_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None
