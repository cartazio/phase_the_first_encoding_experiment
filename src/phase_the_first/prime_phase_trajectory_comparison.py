"""Admit and compare matched PrimePhase byte-input training trajectories.

The comparison is intentionally fail-closed.  The named input byte basis and
Git bookkeeping may differ; serialized experiment state, source hashes,
training exposure, optimizer schedules, decoder geometry, and terminal journal
integrity may not.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import tempfile
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from itertools import pairwise
from pathlib import Path
from typing import Any, cast
from zoneinfo import ZoneInfo

COMPARISON_SCHEMA = "prime_phase_byte_input_trajectory_comparison.v1"
AUTHOR = "Carter Schonwald"
NEW_YORK = ZoneInfo("America/New_York")

_ALLOWED_START_DIFFERENCE_PATHS: tuple[tuple[str, ...], ...] = (
    ("byte_input",),
    ("config", "byte_input"),
    ("input_byte_codebook",),
    ("git_commit",),
    ("git_worktree_clean",),
    ("dirty_worktree_fingerprint",),
)
_MATCHED_MEASUREMENT_FIELDS = (
    "data/effective_passes",
    "data/target_bytes_per_parameter",
    "data/targets_seen",
    "optimization/learning_rate",
    "optimization/matrix_learning_rate",
)
_VALIDATION_METRICS = (
    "bpb/train",
    "bpb/validation_iid",
    "bpb/validation_ood",
)


class JournalAdmissionError(ValueError):
    """A journal panel is not a causal byte-input comparison."""


@dataclass(frozen=True)
class AdmittedJournal:
    """One complete and internally consistent training journal."""

    label: str
    path: Path
    sha3_256: str
    start: dict[str, Any]
    measurements: dict[int, dict[str, Any]]
    checkpoint_path: Path
    terminal_checkpoint: dict[str, Any]
    complete: dict[str, Any]


@dataclass(frozen=True)
class ComparisonArtifacts:
    """Content-addressed comparison output and deterministic source bundle."""

    result: Path
    bundle: Path


def _sha3_file(path: Path) -> str:
    digest = hashlib.sha3_256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_object(value: object, context: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise JournalAdmissionError(f"{context} must be a JSON object")
    return cast(dict[str, Any], value)


def _required_integer(record: Mapping[str, Any], key: str, context: str) -> int:
    value = record.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise JournalAdmissionError(f"{context}.{key} must be an integer")
    return value


def _required_number(record: Mapping[str, Any], key: str, context: str) -> float:
    value = record.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise JournalAdmissionError(f"{context}.{key} must be numeric")
    number = float(value)
    if not math.isfinite(number):
        raise JournalAdmissionError(f"{context}.{key} must be finite")
    return number


def _required_string(record: Mapping[str, Any], key: str, context: str) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value:
        raise JournalAdmissionError(f"{context}.{key} must be a nonempty string")
    return value


def _read_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise JournalAdmissionError(f"journal does not exist: {path}")
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                raw_record: object = json.loads(line)
            except json.JSONDecodeError as error:
                raise JournalAdmissionError(
                    f"{path}:{line_number}: invalid JSON: {error}"
                ) from error
            records.append(_json_object(raw_record, f"{path}:{line_number}"))
    if not records:
        raise JournalAdmissionError(f"journal is empty: {path}")
    return records


def _validate_input_identity(start: Mapping[str, Any], label: str) -> None:
    byte_input = _required_string(start, "byte_input", f"{label}.start")
    config = _json_object(start.get("config"), f"{label}.start.config")
    configured_input = _required_string(config, "byte_input", f"{label}.config")
    if configured_input != byte_input:
        raise JournalAdmissionError(
            f"{label}: top-level and configured byte_input disagree"
        )
    codebook = _json_object(
        start.get("input_byte_codebook"), f"{label}.input_byte_codebook"
    )
    _required_string(codebook, "sha3_256", f"{label}.input_byte_codebook")
    shape = codebook.get("shape")
    if not isinstance(shape, list):
        raise JournalAdmissionError(f"{label}: input codebook lacks a matrix shape")
    shape_values = cast(list[object], shape)
    if len(shape_values) != 2:
        raise JournalAdmissionError(f"{label}: input codebook lacks a matrix shape")


def load_admitted_journal(label: str, path: Path) -> AdmittedJournal:
    """Load a journal and prove completeness and internal hash consistency."""

    if not label:
        raise JournalAdmissionError("journal labels must be nonempty")
    records = _read_records(path)
    if records[0].get("event") != "start":
        raise JournalAdmissionError(f"{label}: first journal event is not start")
    starts = [record for record in records if record.get("event") == "start"]
    if len(starts) != 1:
        raise JournalAdmissionError(f"{label}: expected exactly one start event")
    start = starts[0]
    _validate_input_identity(start, label)
    config = _json_object(start.get("config"), f"{label}.start.config")
    steps = _required_integer(config, "steps", f"{label}.config")
    if steps <= 0:
        raise JournalAdmissionError(f"{label}: configured steps must be positive")

    measurements: dict[int, dict[str, Any]] = {}
    for record in records:
        if record.get("event") != "measurement":
            continue
        step = _required_integer(record, "step", f"{label}.measurement")
        if step in measurements:
            raise JournalAdmissionError(f"{label}: duplicate measurement step {step}")
        _required_number(record, "bpb/train", f"{label}.measurement[{step}]")
        measurements[step] = record
    expected_steps = list(range(1, steps + 1))
    if sorted(measurements) != expected_steps:
        raise JournalAdmissionError(
            f"{label}: measurement journal is not complete for steps 1..{steps}"
        )

    completions = [record for record in records if record.get("event") == "complete"]
    if len(completions) != 1:
        raise JournalAdmissionError(f"{label}: expected exactly one complete event")
    complete = completions[0]
    if _required_integer(complete, "step", f"{label}.complete") != steps:
        raise JournalAdmissionError(f"{label}: complete event has the wrong step")
    if records[-1] is not complete:
        raise JournalAdmissionError(f"{label}: complete event is not terminal")

    checkpoints = [
        record
        for record in records
        if record.get("event") == "checkpoint" and record.get("step") == steps
    ]
    if len(checkpoints) != 1:
        raise JournalAdmissionError(
            f"{label}: expected exactly one terminal checkpoint event"
        )
    checkpoint = checkpoints[0]
    checkpoint_hash = _required_string(
        checkpoint, "sha3_256", f"{label}.checkpoint"
    )
    complete_hash = _required_string(
        complete, "checkpoint_sha3_256", f"{label}.complete"
    )
    if checkpoint_hash != complete_hash:
        raise JournalAdmissionError(
            f"{label}: complete and checkpoint event hashes disagree"
        )
    recorded_checkpoint_path = Path(
        _required_string(checkpoint, "path", f"{label}.checkpoint")
    )
    completed_checkpoint_path = Path(
        _required_string(complete, "checkpoint", f"{label}.complete")
    )
    if not recorded_checkpoint_path.is_absolute():
        recorded_checkpoint_path = path.parent / recorded_checkpoint_path
    if not completed_checkpoint_path.is_absolute():
        completed_checkpoint_path = path.parent / completed_checkpoint_path
    recorded_checkpoint_path = recorded_checkpoint_path.resolve()
    completed_checkpoint_path = completed_checkpoint_path.resolve()
    if recorded_checkpoint_path != completed_checkpoint_path:
        raise JournalAdmissionError(
            f"{label}: complete and checkpoint event paths disagree"
        )
    if not recorded_checkpoint_path.is_file():
        raise JournalAdmissionError(
            f"{label}: terminal checkpoint does not exist: {recorded_checkpoint_path}"
        )
    if _sha3_file(recorded_checkpoint_path) != checkpoint_hash:
        raise JournalAdmissionError(
            f"{label}: checkpoint bytes do not match the recorded hash"
        )

    return AdmittedJournal(
        label=label,
        path=path.resolve(),
        sha3_256=_sha3_file(path),
        start=start,
        measurements=measurements,
        checkpoint_path=recorded_checkpoint_path,
        terminal_checkpoint=checkpoint,
        complete=complete,
    )


def _remove_path(record: dict[str, Any], path: tuple[str, ...]) -> None:
    parent: dict[str, Any] = record
    for component in path[:-1]:
        child: object = parent.get(component)
        if not isinstance(child, dict):
            return
        parent = cast(dict[str, Any], child)
    parent.pop(path[-1], None)


def _invariant_start(start: Mapping[str, Any]) -> dict[str, Any]:
    invariant = copy.deepcopy(dict(start))
    for path in _ALLOWED_START_DIFFERENCE_PATHS:
        _remove_path(invariant, path)
    return invariant


def _canonical_sha3(value: object) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha3_256(encoded).hexdigest()


def _validate_matched_panel(journals: Sequence[AdmittedJournal]) -> str:
    baseline = journals[0]
    invariant = _invariant_start(baseline.start)
    for journal in journals[1:]:
        if _invariant_start(journal.start) != invariant:
            raise JournalAdmissionError(
                f"{journal.label}: serialized start-state mismatch versus "
                f"{baseline.label} outside the admitted byte-input difference"
            )

    byte_inputs = {
        _required_string(journal.start, "byte_input", f"{journal.label}.start")
        for journal in journals
    }
    if len(byte_inputs) != len(journals):
        raise JournalAdmissionError("each arm must name a distinct byte_input")

    baseline_validation_steps = {
        step
        for step, measurement in baseline.measurements.items()
        if all(metric in measurement for metric in _VALIDATION_METRICS)
    }
    for journal in journals[1:]:
        validation_steps = {
            step
            for step, measurement in journal.measurements.items()
            if all(metric in measurement for metric in _VALIDATION_METRICS)
        }
        if validation_steps != baseline_validation_steps:
            raise JournalAdmissionError(
                f"{journal.label}: validation-step schedule mismatch"
            )
        for step, baseline_measurement in baseline.measurements.items():
            measurement = journal.measurements[step]
            for field in _MATCHED_MEASUREMENT_FIELDS:
                if measurement.get(field) != baseline_measurement.get(field):
                    raise JournalAdmissionError(
                        f"{journal.label}: schedule mismatch at step {step} "
                        f"for {field}"
                    )
    if not baseline_validation_steps:
        raise JournalAdmissionError("journals contain no complete validation points")
    return _canonical_sha3(invariant)


def _arm_provenance(journal: AdmittedJournal) -> dict[str, object]:
    start = journal.start
    codebook = _json_object(
        start.get("input_byte_codebook"),
        f"{journal.label}.input_byte_codebook",
    )
    return {
        "byte_input": _required_string(
            start, "byte_input", f"{journal.label}.start"
        ),
        "checkpoint_path": str(journal.checkpoint_path),
        "checkpoint_sha3_256": _required_string(
            journal.terminal_checkpoint,
            "sha3_256",
            f"{journal.label}.checkpoint",
        ),
        "git_commit": _required_string(
            start, "git_commit", f"{journal.label}.start"
        ),
        "input_byte_codebook": copy.deepcopy(codebook),
        "journal_path": str(journal.path),
        "journal_sha3_256": journal.sha3_256,
        "model_source_sha3_256": _required_string(
            start, "model_source_sha3_256", f"{journal.label}.start"
        ),
        "runner_source_sha3_256": _required_string(
            start, "runner_source_sha3_256", f"{journal.label}.start"
        ),
    }


def _metric(measurement: Mapping[str, Any], name: str, label: str, step: int) -> float:
    return _required_number(measurement, name, f"{label}.measurement[{step}]")


def _validation_trajectory(
    journals: Sequence[AdmittedJournal], baseline_label: str
) -> list[dict[str, object]]:
    by_label = {journal.label: journal for journal in journals}
    baseline = by_label[baseline_label]
    validation_steps = sorted(
        step
        for step, measurement in baseline.measurements.items()
        if all(metric in measurement for metric in _VALIDATION_METRICS)
    )
    trajectory: list[dict[str, object]] = []
    for step in validation_steps:
        baseline_measurement = baseline.measurements[step]
        baseline_iid = _metric(
            baseline_measurement, "bpb/validation_iid", baseline_label, step
        )
        baseline_ood = _metric(
            baseline_measurement, "bpb/validation_ood", baseline_label, step
        )
        arms: dict[str, object] = {}
        for journal in journals:
            measurement = journal.measurements[step]
            iid = _metric(measurement, "bpb/validation_iid", journal.label, step)
            ood = _metric(measurement, "bpb/validation_ood", journal.label, step)
            arms[journal.label] = {
                "bpb_train": _metric(
                    measurement, "bpb/train", journal.label, step
                ),
                "bpb_validation_iid": iid,
                "bpb_validation_ood": ood,
                "delta_iid_vs_baseline": iid - baseline_iid,
                "delta_ood_vs_baseline": ood - baseline_ood,
            }
        trajectory.append({"step": step, "arms": arms})
    return trajectory


def _trapezoidal_average(points: Sequence[tuple[int, float]]) -> float:
    if len(points) == 1:
        return points[0][1]
    span = points[-1][0] - points[0][0]
    if span <= 0:
        raise JournalAdmissionError("validation steps do not span positive training time")
    integral = sum(
        (right_step - left_step) * (left_value + right_value) / 2.0
        for (left_step, left_value), (right_step, right_value) in pairwise(points)
    )
    return integral / span


def _trajectory_statistics(
    journals: Sequence[AdmittedJournal], baseline_label: str
) -> dict[str, object]:
    by_label = {journal.label: journal for journal in journals}
    baseline = by_label[baseline_label]
    validation_steps = sorted(
        step
        for step, measurement in baseline.measurements.items()
        if all(metric in measurement for metric in _VALIDATION_METRICS)
    )
    statistics: dict[str, object] = {}
    for journal in journals:
        iid_points = [
            (
                step,
                _metric(
                    journal.measurements[step],
                    "bpb/validation_iid",
                    journal.label,
                    step,
                ),
            )
            for step in validation_steps
        ]
        ood_points = [
            (
                step,
                _metric(
                    journal.measurements[step],
                    "bpb/validation_ood",
                    journal.label,
                    step,
                ),
            )
            for step in validation_steps
        ]
        terminal_step = validation_steps[-1]
        statistics[journal.label] = {
            "validation_iid_trapezoidal_mean": _trapezoidal_average(iid_points),
            "validation_ood_trapezoidal_mean": _trapezoidal_average(ood_points),
            "terminal_step": terminal_step,
            "terminal_train_bpb": _metric(
                journal.measurements[terminal_step],
                "bpb/train",
                journal.label,
                terminal_step,
            ),
            "terminal_validation_iid_bpb": iid_points[-1][1],
            "terminal_validation_ood_bpb": ood_points[-1][1],
        }
    return statistics


def compare_byte_input_journals(
    arms: Sequence[tuple[str, Path]], *, baseline_label: str
) -> dict[str, Any]:
    """Admit a matched panel and return a deterministic comparison record."""

    if len(arms) < 2:
        raise JournalAdmissionError("comparison requires at least two arms")
    labels = [label for label, _ in arms]
    if len(set(labels)) != len(labels):
        raise JournalAdmissionError("arm labels must be unique")
    if baseline_label not in labels:
        raise JournalAdmissionError("baseline label is not one of the arms")

    journals = [load_admitted_journal(label, path) for label, path in arms]
    invariant_start_sha3 = _validate_matched_panel(journals)
    return {
        "schema": COMPARISON_SCHEMA,
        "author": AUTHOR,
        "admitted": True,
        "baseline_label": baseline_label,
        "allowed_start_difference_paths": [
            ".".join(path) for path in _ALLOWED_START_DIFFERENCE_PATHS
        ],
        "invariant_start_state_sha3_256": invariant_start_sha3,
        "analyzer_source_sha3_256": _sha3_file(Path(__file__)),
        "arms": {journal.label: _arm_provenance(journal) for journal in journals},
        "trajectory_statistics": _trajectory_statistics(journals, baseline_label),
        "validation_trajectory": _validation_trajectory(journals, baseline_label),
    }


def _serialized_result(result: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")


def _artifact_timestamp(now: datetime | None) -> str:
    instant = datetime.now(NEW_YORK) if now is None else now.astimezone(NEW_YORK)
    return instant.strftime("%Y%m%dT%H%M%SNYC")


def _zip_info(name: str) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.create_system = 3
    info.external_attr = 0o100644 << 16
    return info


def write_comparison_artifacts(
    result: Mapping[str, Any],
    arms: Sequence[tuple[str, Path]],
    output_directory: Path,
    *,
    description: str = "prime_phase_byte_input_trajectory_comparison",
    version: int = 1,
    now: datetime | None = None,
) -> ComparisonArtifacts:
    """Write a content-addressed JSON result and deterministic source bundle."""

    if version <= 0:
        raise ValueError("artifact version must be positive")
    if not description or any(character.isspace() for character in description):
        raise ValueError("artifact description must be nonempty and whitespace-free")
    output_directory.mkdir(parents=True, exist_ok=True)
    timestamp = _artifact_timestamp(now)
    result_bytes = _serialized_result(result)
    result_hash = hashlib.sha3_256(result_bytes).hexdigest()
    result_path = output_directory / (
        f"{description}_v{version}_{timestamp}_{result_hash[:12]}.json"
    )
    result_path.write_bytes(result_bytes)

    bundle_description = f"{description}_bundle"
    with tempfile.NamedTemporaryFile(
        prefix=f"{bundle_description}_v{version}_{timestamp}_",
        suffix=".draft.zip",
        dir=output_directory,
        delete=False,
    ) as temporary:
        temporary_path = Path(temporary.name)
    try:
        with zipfile.ZipFile(
            temporary_path, mode="w", compression=zipfile.ZIP_DEFLATED
        ) as archive:
            archive.writestr(_zip_info(f"outputs/{result_path.name}"), result_bytes)
            for label, journal_path in sorted(arms):
                archive.writestr(
                    _zip_info(f"sources/{label}__{journal_path.name}"),
                    journal_path.read_bytes(),
                )
        bundle_hash = _sha3_file(temporary_path)
        bundle_path = output_directory / (
            f"{bundle_description}_v{version}_{timestamp}_{bundle_hash[:12]}.zip"
        )
        os.replace(temporary_path, bundle_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return ComparisonArtifacts(result=result_path, bundle=bundle_path)


def _arm_argument(raw: str) -> tuple[str, Path]:
    label, separator, raw_path = raw.partition("=")
    if not separator or not label or not raw_path:
        raise argparse.ArgumentTypeError("arms must use LABEL=PATH")
    return label, Path(raw_path)


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arm",
        action="append",
        required=True,
        type=_arm_argument,
        help="Named journal in LABEL=PATH form; repeat for each arm.",
    )
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--output-directory", type=Path)
    parser.add_argument(
        "--description",
        default="prime_phase_byte_input_trajectory_comparison",
    )
    parser.add_argument("--version", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    """Command-line entry point."""

    arguments = _arguments()
    arms = cast(list[tuple[str, Path]], arguments.arm)
    baseline = cast(str, arguments.baseline)
    result = compare_byte_input_journals(arms, baseline_label=baseline)
    output_directory = cast(Path | None, arguments.output_directory)
    if output_directory is None:
        print(_serialized_result(result).decode("utf-8"), end="")
        return
    artifacts = write_comparison_artifacts(
        result,
        arms,
        output_directory,
        description=cast(str, arguments.description),
        version=cast(int, arguments.version),
    )
    print(json.dumps({"bundle": str(artifacts.bundle), "result": str(artifacts.result)}))


if __name__ == "__main__":
    main()
