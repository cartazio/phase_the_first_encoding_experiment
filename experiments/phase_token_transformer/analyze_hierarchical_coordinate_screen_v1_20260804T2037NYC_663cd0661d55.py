# pyright: strict

"""Audit and analyze one hierarchy-aware v12 coordinate forecast screen.

The corrected screen is compared with its superseded child-local-metric replay.
Exact replay of byte losses and training trajectories establishes that the
correction changed observation, not optimization. Statistical summaries are
conditional on one deterministic training root and one fixed validation panel.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal, cast
from zoneinfo import ZoneInfo

AUTHOR = "Carter Schonwald"
ANALYZER_VERSION = 1
EQUALITY_BAND_BPB = 1e-4
MINIMUM_SCIENTIFIC_UPDATES = 1_000
FORECAST_HORIZON = 8
EXPECTED_CHECKPOINTS: tuple[int, ...] = (100, 250, 500, 1_000)
EXPECTED_CONTRACT_VERSION = 2
EXPECTED_CONTRACT_SHA3_256 = (
    "acb7a573dbcc71956d7eec1b5d4c4c458057ff44588993c95a65254f1ded9107"
)
FLOAT_RELATIVE_TOLERANCE = 1e-12
FLOAT_ABSOLUTE_TOLERANCE = 1e-12
COORDINATE_AGGREGATE_ABSOLUTE_TOLERANCE = 1e-6
T_CRITICAL_95_DF_19 = 2.093024054408263

type Mode = Literal["dormant_head", "detached_probe", "auxiliary_forecast"]
type Axis = Literal["paragraph", "line", "byte"]

MODES: tuple[Mode, ...] = (
    "dormant_head",
    "detached_probe",
    "auxiliary_forecast",
)
AXES: tuple[Axis, ...] = ("paragraph", "line", "byte")
IDENTITY_SCOPES: dict[Axis, str] = {
    "paragraph": "paragraph",
    "line": "paragraph/line",
    "byte": "paragraph/line/byte",
}


def require_mapping(value: object, context: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise TypeError(f"{context} must be an object")
    mapping = cast(dict[object, object], value)
    if any(not isinstance(key, str) for key in mapping):
        raise TypeError(f"{context} object keys must be strings")
    return cast(dict[str, object], mapping)


def require_sequence(value: object, context: str) -> list[object]:
    if not isinstance(value, list):
        raise TypeError(f"{context} must be an array")
    return cast(list[object], value)


def require_key(mapping: Mapping[str, object], key: str, context: str) -> object:
    if key not in mapping:
        raise KeyError(f"{context} is missing {key!r}")
    return mapping[key]


def require_string(value: object, context: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{context} must be a string")
    return value


def require_int(value: object, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{context} must be an integer")
    return value


def require_number(value: object, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{context} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{context} must be finite")
    return result


def require_optional_number(value: object, context: str) -> float | None:
    if value is None:
        return None
    return require_number(value, context)


def require_hex_digest(value: object, context: str) -> str:
    digest = require_string(value, context)
    if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        raise ValueError(f"{context} must be a lowercase SHA3-256 digest")
    return digest


def canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def sha3_file(path: Path) -> str:
    return hashlib.sha3_256(path.read_bytes()).hexdigest()


def require_filename_digest(path: Path, digest: str) -> None:
    if path.stem.rsplit("_", 1)[-1] != digest[:12]:
        raise ValueError(f"{path} filename digest does not match its contents")


def require_equal(left: object, right: object, context: str) -> None:
    if canonical_json(left) != canonical_json(right):
        raise ValueError(f"deterministic replay mismatch at {context}")


def recursive_difference_paths(
    left: object,
    right: object,
    path: str = "$",
) -> tuple[str, ...]:
    if isinstance(left, dict) and isinstance(right, dict):
        left_mapping = require_mapping(cast(object, left), f"{path}.left")
        right_mapping = require_mapping(cast(object, right), f"{path}.right")
        differences: list[str] = []
        for key in sorted(set(left_mapping) | set(right_mapping)):
            child_path = f"{path}.{key}"
            if key not in left_mapping or key not in right_mapping:
                differences.append(child_path)
                continue
            differences.extend(
                recursive_difference_paths(
                    left_mapping[key],
                    right_mapping[key],
                    child_path,
                )
            )
        return tuple(differences)
    if isinstance(left, list) and isinstance(right, list):
        left_sequence = cast(list[object], left)
        right_sequence = cast(list[object], right)
        differences = []
        if len(left_sequence) != len(right_sequence):
            differences.append(f"{path}.__length__")
        for index, (left_item, right_item) in enumerate(
            zip(left_sequence, right_sequence, strict=False)
        ):
            differences.extend(
                recursive_difference_paths(
                    left_item,
                    right_item,
                    f"{path}[{index}]",
                )
            )
        return tuple(differences)
    if canonical_json(cast(object, left)) != canonical_json(right):
        return (path,)
    return ()


def expected_replay_difference_family(path: str) -> str | None:
    if path == "$.source_sha3_256":
        return "transformer_source_digest"
    if path == (
        "$.coordinate_law_preflight.results."
        "nested_hierarchical_identity_masks_exact"
    ):
        return "new_hierarchy_preflight_law"
    if path.startswith("$.provenance_innovation_audits."):
        return "hierarchy_corpus_audit"
    if not path.startswith("$.results["):
        return None
    if path.endswith(
        (
            ".synchronized_training_update_seconds",
            ".synchronized_training_updates_per_second",
        )
    ):
        return "wall_clock_timing"
    coordinate_fields = (
        ".initial_coordinate_forecast",
        ".train_coordinate_forecast",
        ".validation_coordinate_forecast",
    )
    if any(field in path for field in coordinate_fields):
        return "corrected_hierarchy_coordinate_report"
    if ".validation_curve[" in path and ".coordinate_forecast" in path:
        return "corrected_hierarchy_coordinate_report"
    return None


@dataclass(frozen=True, slots=True)
class ByteEvaluation:
    nats_per_byte: float
    bits_per_byte: float
    byte_accuracy: float
    batch_nats_per_byte: tuple[float, ...]
    batch_bits_per_byte: tuple[float, ...]
    raw: dict[str, object]

    @classmethod
    def parse(cls, value: object, context: str, expected_batches: int) -> ByteEvaluation:
        raw = require_mapping(value, context)
        batch_nats = tuple(
            require_number(item, f"{context}.batch_nats_per_byte[{index}]")
            for index, item in enumerate(
                require_sequence(
                    require_key(raw, "batch_nats_per_byte", context),
                    f"{context}.batch_nats_per_byte",
                )
            )
        )
        batch_bits = tuple(
            require_number(item, f"{context}.batch_bits_per_byte[{index}]")
            for index, item in enumerate(
                require_sequence(
                    require_key(raw, "batch_bits_per_byte", context),
                    f"{context}.batch_bits_per_byte",
                )
            )
        )
        if len(batch_nats) != expected_batches or len(batch_bits) != expected_batches:
            raise ValueError(f"{context} changed the fixed validation panel size")
        nats = require_number(
            require_key(raw, "nats_per_byte", context),
            f"{context}.nats_per_byte",
        )
        bits = require_number(
            require_key(raw, "bits_per_byte", context),
            f"{context}.bits_per_byte",
        )
        accuracy = require_number(
            require_key(raw, "byte_accuracy", context),
            f"{context}.byte_accuracy",
        )
        if not 0.0 <= accuracy <= 1.0:
            raise ValueError(f"{context}.byte_accuracy must lie in [0, 1]")
        if not math.isclose(
            bits,
            nats / math.log(2.0),
            rel_tol=FLOAT_RELATIVE_TOLERANCE,
            abs_tol=FLOAT_ABSOLUTE_TOLERANCE,
        ):
            raise ValueError(f"{context} aggregate nats and bits disagree")
        if not math.isclose(
            sum(batch_nats) / expected_batches,
            nats,
            rel_tol=FLOAT_RELATIVE_TOLERANCE,
            abs_tol=FLOAT_ABSOLUTE_TOLERANCE,
        ):
            raise ValueError(f"{context} aggregate nats is not its batch mean")
        if not math.isclose(
            sum(batch_bits) / expected_batches,
            bits,
            rel_tol=FLOAT_RELATIVE_TOLERANCE,
            abs_tol=FLOAT_ABSOLUTE_TOLERANCE,
        ):
            raise ValueError(f"{context} aggregate bits is not its batch mean")
        return cls(nats, bits, accuracy, batch_nats, batch_bits, raw)


@dataclass(frozen=True, slots=True)
class AxisMetrics:
    identity_scope: str | None
    nats: float
    exact_accuracy: float
    innovation_rate: float
    no_boundary_baseline_accuracy: float
    predicted_innovation_rate: float
    innovation_exact_accuracy: float | None
    continuation_exact_accuracy: float | None
    innovation_detection_precision: float | None
    innovation_detection_recall: float | None

    @classmethod
    def parse(
        cls,
        value: object,
        context: str,
        expected_scope: str | None,
    ) -> AxisMetrics:
        raw = require_mapping(value, context)
        observed_scope: str | None = None
        if expected_scope is not None:
            observed_scope = require_string(
                require_key(raw, "identity_scope", context),
                f"{context}.identity_scope",
            )
            if observed_scope != expected_scope:
                raise ValueError(
                    f"{context} identity scope {observed_scope!r} "
                    f"does not equal {expected_scope!r}"
                )
        elif "identity_scope" in raw:
            observed_scope = require_string(
                raw["identity_scope"], f"{context}.identity_scope"
            )
        metrics = cls(
            observed_scope,
            require_number(require_key(raw, "nats", context), f"{context}.nats"),
            require_number(
                require_key(raw, "exact_accuracy", context),
                f"{context}.exact_accuracy",
            ),
            require_number(
                require_key(raw, "innovation_rate", context),
                f"{context}.innovation_rate",
            ),
            require_number(
                require_key(raw, "no_boundary_baseline_accuracy", context),
                f"{context}.no_boundary_baseline_accuracy",
            ),
            require_number(
                require_key(raw, "predicted_innovation_rate", context),
                f"{context}.predicted_innovation_rate",
            ),
            require_optional_number(
                require_key(raw, "innovation_exact_accuracy", context),
                f"{context}.innovation_exact_accuracy",
            ),
            require_optional_number(
                require_key(raw, "continuation_exact_accuracy", context),
                f"{context}.continuation_exact_accuracy",
            ),
            require_optional_number(
                require_key(raw, "innovation_detection_precision", context),
                f"{context}.innovation_detection_precision",
            ),
            require_optional_number(
                require_key(raw, "innovation_detection_recall", context),
                f"{context}.innovation_detection_recall",
            ),
        )
        bounded_values = (
            metrics.exact_accuracy,
            metrics.innovation_rate,
            metrics.no_boundary_baseline_accuracy,
            metrics.predicted_innovation_rate,
        )
        if any(not 0.0 <= item <= 1.0 for item in bounded_values):
            raise ValueError(f"{context} contains a rate outside [0, 1]")
        return metrics

    def payload(self) -> dict[str, object]:
        return {
            "identity_scope": self.identity_scope,
            "nats": self.nats,
            "exact_accuracy": self.exact_accuracy,
            "innovation_rate": self.innovation_rate,
            "no_boundary_baseline_accuracy": self.no_boundary_baseline_accuracy,
            "exact_accuracy_minus_no_boundary_baseline": (
                self.exact_accuracy - self.no_boundary_baseline_accuracy
            ),
            "predicted_innovation_rate": self.predicted_innovation_rate,
            "innovation_exact_accuracy": self.innovation_exact_accuracy,
            "continuation_exact_accuracy": self.continuation_exact_accuracy,
            "innovation_detection_precision": self.innovation_detection_precision,
            "innovation_detection_recall": self.innovation_detection_recall,
        }


@dataclass(frozen=True, slots=True)
class CoordinateMetrics:
    total_nats: float
    mean_posterior_entropy: float
    mean_emitted_lane_radius: float
    axes: dict[Axis, AxisMetrics]
    raw: dict[str, object]

    @classmethod
    def parse(
        cls,
        value: object,
        context: str,
        hierarchy_required: bool,
    ) -> CoordinateMetrics:
        raw = require_mapping(value, context)
        raw_axes = require_mapping(
            require_key(raw, "coordinate_axes", context),
            f"{context}.coordinate_axes",
        )
        axes: dict[Axis, AxisMetrics] = {}
        for axis in AXES:
            axes[axis] = AxisMetrics.parse(
                require_key(raw_axes, axis, f"{context}.coordinate_axes"),
                f"{context}.coordinate_axes.{axis}",
                IDENTITY_SCOPES[axis] if hierarchy_required else None,
            )
        total_nats = require_number(
            require_key(raw, "total_nats", context), f"{context}.total_nats"
        )
        axis_mean = sum(metric.nats for metric in axes.values()) / len(axes)
        if not math.isclose(
            total_nats,
            axis_mean,
            rel_tol=FLOAT_RELATIVE_TOLERANCE,
            abs_tol=COORDINATE_AGGREGATE_ABSOLUTE_TOLERANCE,
        ):
            raise ValueError(f"{context}.total_nats is not the three-axis mean")
        return cls(
            total_nats,
            require_number(
                require_key(raw, "mean_posterior_entropy", context),
                f"{context}.mean_posterior_entropy",
            ),
            require_number(
                require_key(raw, "mean_emitted_lane_radius", context),
                f"{context}.mean_emitted_lane_radius",
            ),
            axes,
            raw,
        )

    def distribution_projection(self) -> dict[str, object]:
        return {
            "total_nats": self.total_nats,
            "axis_nats": {axis: self.axes[axis].nats for axis in AXES},
            "mean_posterior_entropy": self.mean_posterior_entropy,
            "mean_emitted_lane_radius": self.mean_emitted_lane_radius,
        }

    def payload(self) -> dict[str, object]:
        return {
            **self.distribution_projection(),
            "axes": {axis: self.axes[axis].payload() for axis in AXES},
        }


@dataclass(frozen=True, slots=True)
class Checkpoint:
    step: int
    byte: ByteEvaluation
    coordinate: CoordinateMetrics
    raw: dict[str, object]

    @classmethod
    def parse(
        cls,
        value: object,
        context: str,
        expected_batches: int,
        hierarchy_required: bool,
    ) -> Checkpoint:
        raw = require_mapping(value, context)
        return cls(
            require_int(require_key(raw, "step", context), f"{context}.step"),
            ByteEvaluation.parse(
                require_key(raw, "evaluation", context),
                f"{context}.evaluation",
                expected_batches,
            ),
            CoordinateMetrics.parse(
                require_key(raw, "coordinate_forecast", context),
                f"{context}.coordinate_forecast",
                hierarchy_required,
            ),
            raw,
        )


@dataclass(frozen=True, slots=True)
class Candidate:
    mode: Mode
    parameters: int
    initial_byte: ByteEvaluation
    initial_coordinate: CoordinateMetrics
    train_byte: ByteEvaluation
    train_coordinate: CoordinateMetrics
    terminal_byte: ByteEvaluation
    terminal_coordinate: CoordinateMetrics
    checkpoints: tuple[Checkpoint, ...]
    raw: dict[str, object]

    @classmethod
    def parse(
        cls,
        value: object,
        context: str,
        expected_batches: int,
        hierarchy_required: bool,
    ) -> Candidate:
        raw = require_mapping(value, context)
        mode_value = require_string(
            require_key(raw, "coordinate_forecast_mode", context),
            f"{context}.coordinate_forecast_mode",
        )
        if mode_value not in MODES:
            raise ValueError(f"{context} has unknown forecast mode {mode_value!r}")
        mode = mode_value
        if (
            require_int(
                require_key(raw, "coordinate_forecast_horizon", context),
                f"{context}.coordinate_forecast_horizon",
            )
            != FORECAST_HORIZON
        ):
            raise ValueError(f"{context} changed forecast horizon")
        steps = require_int(require_key(raw, "steps", context), f"{context}.steps")
        if steps < MINIMUM_SCIENTIFIC_UPDATES:
            raise ValueError(f"{context} is below the scientific update floor")
        checkpoints = tuple(
            Checkpoint.parse(
                item,
                f"{context}.validation_curve[{index}]",
                expected_batches,
                hierarchy_required,
            )
            for index, item in enumerate(
                require_sequence(
                    require_key(raw, "validation_curve", context),
                    f"{context}.validation_curve",
                )
            )
        )
        if tuple(checkpoint.step for checkpoint in checkpoints) != EXPECTED_CHECKPOINTS:
            raise ValueError(f"{context} changed the checkpoint schedule")
        terminal_byte = ByteEvaluation.parse(
            require_key(raw, "validation", context),
            f"{context}.validation",
            expected_batches,
        )
        terminal_coordinate = CoordinateMetrics.parse(
            require_key(raw, "validation_coordinate_forecast", context),
            f"{context}.validation_coordinate_forecast",
            hierarchy_required,
        )
        require_equal(
            terminal_byte.raw,
            checkpoints[-1].byte.raw,
            f"{context}.terminal_byte",
        )
        require_equal(
            terminal_coordinate.raw,
            checkpoints[-1].coordinate.raw,
            f"{context}.terminal_coordinate",
        )
        return cls(
            mode,
            require_int(
                require_key(raw, "parameters", context), f"{context}.parameters"
            ),
            ByteEvaluation.parse(
                require_key(raw, "initial_validation", context),
                f"{context}.initial_validation",
                5,
            ),
            CoordinateMetrics.parse(
                require_key(raw, "initial_coordinate_forecast", context),
                f"{context}.initial_coordinate_forecast",
                hierarchy_required,
            ),
            ByteEvaluation.parse(
                require_key(raw, "train", context),
                f"{context}.train",
                expected_batches,
            ),
            CoordinateMetrics.parse(
                require_key(raw, "train_coordinate_forecast", context),
                f"{context}.train_coordinate_forecast",
                hierarchy_required,
            ),
            terminal_byte,
            terminal_coordinate,
            checkpoints,
            raw,
        )


@dataclass(frozen=True, slots=True)
class Screen:
    path: Path
    sha3_256: str
    source_sha3_256: str
    experiment_root: str
    evaluation_batches: int
    candidates: tuple[Candidate, ...]
    raw: dict[str, object]

    @classmethod
    def parse(cls, path: Path, hierarchy_required: bool) -> Screen:
        source = path.read_bytes()
        digest = hashlib.sha3_256(source).hexdigest()
        require_filename_digest(path, digest)
        raw = require_mapping(json.loads(source), "envelope")
        if (
            require_string(require_key(raw, "author", "envelope"), "envelope.author")
            != AUTHOR
        ):
            raise ValueError("input author changed")
        if (
            require_string(require_key(raw, "task", "envelope"), "envelope.task")
            != "prose"
        ):
            raise ValueError("input is not a prose experiment")
        if (
            require_string(
                require_key(raw, "evidence_tier", "envelope"),
                "envelope.evidence_tier",
            )
            != "scientific_screen"
        ):
            raise ValueError("input is not a scientific screen")
        study = require_mapping(require_key(raw, "study", "envelope"), "study")
        if require_string(require_key(study, "stage", "study"), "study.stage") != "screen":
            raise ValueError("input study is not a screen")
        if (
            require_int(
                require_key(study, "optimizer_updates", "study"),
                "study.optimizer_updates",
            )
            < MINIMUM_SCIENTIFIC_UPDATES
        ):
            raise ValueError("screen is below the scientific update floor")
        if (
            require_string(
                require_key(study, "test_policy", "study"), "study.test_policy"
            )
            != "omitted"
        ):
            raise ValueError("screen test policy is not omitted")
        evaluation = require_mapping(
            require_key(raw, "evaluation", "envelope"), "evaluation"
        )
        batches = require_int(
            require_key(evaluation, "batches", "evaluation"), "evaluation.batches"
        )
        if batches != 20:
            raise ValueError("screen changed the fixed validation panel size")
        if hierarchy_required:
            modes = tuple(
                require_string(item, f"coordinate_forecast_modes[{index}]")
                for index, item in enumerate(
                    require_sequence(
                        require_key(raw, "coordinate_forecast_modes", "envelope"),
                        "coordinate_forecast_modes",
                    )
                )
            )
            if modes != MODES:
                raise ValueError("corrected screen is not the locked forecast triad")
            contract = require_mapping(
                require_key(raw, "coordinate_contract", "envelope"),
                "coordinate_contract",
            )
            if (
                require_int(
                    require_key(contract, "version", "coordinate_contract"),
                    "coordinate_contract.version",
                )
                != EXPECTED_CONTRACT_VERSION
            ):
                raise ValueError("coordinate contract version changed")
            if (
                require_hex_digest(
                    require_key(contract, "sha3_256", "coordinate_contract"),
                    "coordinate_contract.sha3_256",
                )
                != EXPECTED_CONTRACT_SHA3_256
            ):
                raise ValueError("coordinate contract digest changed")
        candidates = tuple(
            Candidate.parse(
                item,
                f"results[{index}]",
                batches,
                hierarchy_required,
            )
            for index, item in enumerate(
                require_sequence(require_key(raw, "results", "envelope"), "results")
            )
        )
        if tuple(candidate.mode for candidate in candidates) != MODES:
            raise ValueError("screen result order changed")
        if len({candidate.parameters for candidate in candidates}) != 1:
            raise ValueError("screen candidates are not parameter matched")
        paired_fields = (
            "model",
            "study",
            "seeds",
            "token_embedding",
            "token_codec",
            "block_transport",
            "parameters",
            "optimizer",
            "steps",
        )
        reference = candidates[0].raw
        for candidate in candidates[1:]:
            for field in paired_fields:
                require_equal(
                    reference[field],
                    candidate.raw[field],
                    f"paired candidate field {field!r}",
                )
        return cls(
            path,
            digest,
            require_hex_digest(
                require_key(raw, "source_sha3_256", "envelope"),
                "envelope.source_sha3_256",
            ),
            require_hex_digest(
                require_key(raw, "experiment_root", "envelope"),
                "envelope.experiment_root",
            ),
            batches,
            candidates,
            raw,
        )

    def candidate(self, mode: Mode) -> Candidate:
        return next(candidate for candidate in self.candidates if candidate.mode == mode)


@dataclass(frozen=True, slots=True)
class StatusEvidence:
    path: Path
    sha3_256: str
    events: int
    observed_at: str

    @classmethod
    def parse(cls, path: Path, corrected: Screen) -> StatusEvidence:
        lines = path.read_text(encoding="utf-8").splitlines()
        if not lines:
            raise ValueError("status log is empty")
        records = tuple(
            require_mapping(json.loads(line), f"status[{index}]")
            for index, line in enumerate(lines)
        )
        terminal = records[-1]
        if (
            require_string(require_key(terminal, "event", "terminal status"), "event")
            != "run_completed"
        ):
            raise ValueError("status log lacks terminal run_completed")
        if (
            require_hex_digest(
                require_key(terminal, "experiment_root", "terminal status"),
                "terminal status.experiment_root",
            )
            != corrected.experiment_root
        ):
            raise ValueError("status log experiment root mismatch")
        if (
            require_hex_digest(
                require_key(terminal, "source_sha3_256", "terminal status"),
                "terminal status.source_sha3_256",
            )
            != corrected.source_sha3_256
        ):
            raise ValueError("status log transformer source mismatch")
        payload = require_mapping(
            require_key(terminal, "payload", "terminal status"),
            "terminal status.payload",
        )
        if (
            require_hex_digest(
                require_key(payload, "artifact_sha3_256", "terminal payload"),
                "terminal payload.artifact_sha3_256",
            )
            != corrected.sha3_256
        ):
            raise ValueError("status log artifact digest mismatch")
        if (
            Path(
                require_string(
                    require_key(payload, "artifact_path", "terminal payload"),
                    "terminal payload.artifact_path",
                )
            )
            != corrected.path
        ):
            raise ValueError("status log artifact path mismatch")
        return cls(
            path,
            sha3_file(path),
            len(records),
            require_string(
                require_key(terminal, "observed_at", "terminal status"),
                "terminal status.observed_at",
            ),
        )


def verify_contract(repo_root: Path, corrected: Screen) -> tuple[Path, str]:
    contract = require_mapping(
        require_key(corrected.raw, "coordinate_contract", "envelope"),
        "coordinate_contract",
    )
    relative_path = Path(
        require_string(
            require_key(contract, "path", "coordinate_contract"),
            "coordinate_contract.path",
        )
    )
    path = repo_root / relative_path
    digest = sha3_file(path)
    if digest != EXPECTED_CONTRACT_SHA3_256:
        raise ValueError("on-disk coordinate contract digest mismatch")
    return relative_path, digest


def verify_corrected_source(transformer_source: Path, corrected: Screen) -> str:
    digest = sha3_file(transformer_source)
    if digest != corrected.source_sha3_256:
        raise ValueError("on-disk transformer source does not match corrected artifact")
    return digest


def verify_replay(corrected: Screen, superseded: Screen) -> dict[str, object]:
    if corrected.experiment_root != superseded.experiment_root:
        raise ValueError("corrected and superseded artifacts changed experiment root")
    difference_paths = recursive_difference_paths(
        superseded.raw,
        corrected.raw,
    )
    difference_families = tuple(
        expected_replay_difference_family(path) for path in difference_paths
    )
    unexpected_differences = tuple(
        path
        for path, family in zip(
            difference_paths,
            difference_families,
            strict=True,
        )
        if family is None
    )
    if unexpected_differences:
        raise ValueError(
            "unexpected replay differences: "
            + ", ".join(unexpected_differences[:10])
        )
    family_counts = Counter(
        family for family in difference_families if family is not None
    )
    replay_fields = (
        "model",
        "study",
        "seeds",
        "token_embedding",
        "coordinate_forecast_mode",
        "coordinate_forecast_horizon",
        "coordinate_loss_weight",
        "token_codec",
        "token_codec_diagnostics",
        "block_transport",
        "block_transport_diagnostics",
        "parameters",
        "optimizer",
        "steps",
        "timing_protocol",
        "initial_validation",
        "train",
        "validation",
        "curve",
        "training_block_transport_trace",
    )
    replayed_byte_observations = 0
    replayed_training_records = 0
    replayed_coordinate_summaries = 0
    for mode in MODES:
        new = corrected.candidate(mode)
        old = superseded.candidate(mode)
        for field in replay_fields:
            require_equal(new.raw[field], old.raw[field], f"{mode}.{field}")
        replayed_byte_observations += 3
        replayed_training_records += len(
            require_sequence(require_key(new.raw, "curve", mode), f"{mode}.curve")
        )
        for new_checkpoint, old_checkpoint in zip(
            new.checkpoints, old.checkpoints, strict=True
        ):
            if new_checkpoint.step != old_checkpoint.step:
                raise ValueError(f"{mode} replay changed checkpoint step")
            require_equal(
                new_checkpoint.byte.raw,
                old_checkpoint.byte.raw,
                f"{mode}.validation_curve[{new_checkpoint.step}].evaluation",
            )
            replayed_byte_observations += 1
            require_equal(
                new_checkpoint.coordinate.distribution_projection(),
                old_checkpoint.coordinate.distribution_projection(),
                f"{mode}.validation_curve[{new_checkpoint.step}].coordinate_distribution",
            )
            replayed_coordinate_summaries += 1
        coordinate_pairs = (
            (new.initial_coordinate, old.initial_coordinate, "initial"),
            (new.train_coordinate, old.train_coordinate, "train"),
            (new.terminal_coordinate, old.terminal_coordinate, "validation"),
        )
        for new_coordinate, old_coordinate, label in coordinate_pairs:
            require_equal(
                new_coordinate.distribution_projection(),
                old_coordinate.distribution_projection(),
                f"{mode}.{label}_coordinate_distribution",
            )
            replayed_coordinate_summaries += 1
    return {
        "exact_replay": True,
        "experiment_root_equal": True,
        "byte_observations_compared": replayed_byte_observations,
        "training_records_compared": replayed_training_records,
        "coordinate_distribution_summaries_compared": (
            replayed_coordinate_summaries
        ),
        "recursive_scalar_differences": len(difference_paths),
        "expected_difference_family_counts": dict(sorted(family_counts.items())),
        "unexpected_difference_paths": unexpected_differences,
        "excluded_as_intentional_or_nondeterministic": (
            "source digest and new preflight laws; hierarchy exact/innovation metrics; "
            "corpus hierarchy-audit keys; wall-clock throughput"
        ),
        "conclusion": (
            "The superseded run completed before invalidation. Exact replay proves "
            "its optimization and byte losses remain usable; only its old child-local "
            "hierarchy metrics are superseded."
        ),
    }


def two_sided_sign_p_value(helps: int, harms: int) -> float:
    trials = helps + harms
    if trials == 0:
        return 1.0
    tail = sum(math.comb(trials, index) for index in range(min(helps, harms) + 1))
    return min(1.0, 2.0 * tail / (2.0**trials))


def primary_byte_contrast(corrected: Screen) -> dict[str, object]:
    dormant = corrected.candidate("dormant_head").terminal_byte
    detached = corrected.candidate("detached_probe").terminal_byte
    auxiliary = corrected.candidate("auxiliary_forecast").terminal_byte
    require_equal(
        dormant.raw,
        detached.raw,
        "dormant versus detached terminal byte evaluation",
    )
    deltas = tuple(
        candidate - control
        for candidate, control in zip(
            auxiliary.batch_bits_per_byte,
            dormant.batch_bits_per_byte,
            strict=True,
        )
    )
    delta = auxiliary.bits_per_byte - dormant.bits_per_byte
    mean_delta = sum(deltas) / len(deltas)
    if not math.isclose(
        delta,
        mean_delta,
        rel_tol=FLOAT_RELATIVE_TOLERANCE,
        abs_tol=FLOAT_ABSOLUTE_TOLERANCE,
    ):
        raise AssertionError("paired batch delta mean changed scalar contrast")
    helps = sum(value < -EQUALITY_BAND_BPB for value in deltas)
    harms = sum(value > EQUALITY_BAND_BPB for value in deltas)
    equals = len(deltas) - helps - harms
    sample_variance = sum((value - mean_delta) ** 2 for value in deltas) / (
        len(deltas) - 1
    )
    standard_error = math.sqrt(sample_variance / len(deltas))
    t_statistic = (
        mean_delta / standard_error if standard_error > 0.0 else math.copysign(math.inf, mean_delta)
    )
    margin = T_CRITICAL_95_DF_19 * standard_error
    return {
        "primary_step": EXPECTED_CHECKPOINTS[-1],
        "control": "dormant_head (exactly equal to detached_probe in byte loss)",
        "candidate": "auxiliary_forecast",
        "control_bpb": dormant.bits_per_byte,
        "detached_probe_bpb": detached.bits_per_byte,
        "candidate_bpb": auxiliary.bits_per_byte,
        "candidate_minus_control_bpb": delta,
        "resolution": (
            "equal_within_band"
            if abs(delta) < EQUALITY_BAND_BPB
            else "separated_at_observed_root"
        ),
        "paired_batch_deltas_bpb": deltas,
        "batch_helps_beyond_band": helps,
        "batch_harms_beyond_band": harms,
        "batch_equals_within_band": equals,
        "paired_batch_sign_test_two_sided_p": two_sided_sign_p_value(helps, harms),
        "paired_batch_standard_error_bpb": standard_error,
        "paired_t_statistic": t_statistic,
        "paired_t_95_percent_ci_bpb": (
            mean_delta - margin,
            mean_delta + margin,
        ),
        "inference_limit": (
            "Conditional on one trained root, corpus split, and fixed panel; "
            "validation batches are not optimizer-root replications."
        ),
    }


def checkpoint_table(corrected: Screen) -> tuple[dict[str, object], ...]:
    records: list[dict[str, object]] = []
    for mode in MODES:
        candidate = corrected.candidate(mode)
        initial_record: dict[str, object] = {
            "mode": mode,
            "step": 0,
            "validation_bpb": candidate.initial_byte.bits_per_byte,
            "coordinate": candidate.initial_coordinate.payload(),
        }
        records.append(initial_record)
        records.extend(
            {
                "mode": mode,
                "step": checkpoint.step,
                "validation_bpb": checkpoint.byte.bits_per_byte,
                "coordinate": checkpoint.coordinate.payload(),
            }
            for checkpoint in candidate.checkpoints
        )
    return tuple(records)


def checkpoint_byte_contrasts(corrected: Screen) -> tuple[dict[str, object], ...]:
    dormant = corrected.candidate("dormant_head")
    detached = corrected.candidate("detached_probe")
    auxiliary = corrected.candidate("auxiliary_forecast")
    records: list[dict[str, object]] = []
    for dormant_checkpoint, detached_checkpoint, auxiliary_checkpoint in zip(
        dormant.checkpoints,
        detached.checkpoints,
        auxiliary.checkpoints,
        strict=True,
    ):
        require_equal(
            dormant_checkpoint.byte.raw,
            detached_checkpoint.byte.raw,
            f"step {dormant_checkpoint.step} dormant/detached byte parity",
        )
        delta = (
            auxiliary_checkpoint.byte.bits_per_byte
            - dormant_checkpoint.byte.bits_per_byte
        )
        records.append(
            {
                "step": dormant_checkpoint.step,
                "dormant_bpb": dormant_checkpoint.byte.bits_per_byte,
                "detached_bpb": detached_checkpoint.byte.bits_per_byte,
                "auxiliary_bpb": auxiliary_checkpoint.byte.bits_per_byte,
                "auxiliary_minus_control_bpb": delta,
                "resolution": (
                    "equal_within_band"
                    if abs(delta) < EQUALITY_BAND_BPB
                    else "separated_at_observed_root"
                ),
            }
        )
    return tuple(records)


def mechanism_findings(corrected: Screen) -> dict[str, object]:
    dormant = corrected.candidate("dormant_head").terminal_coordinate
    detached = corrected.candidate("detached_probe").terminal_coordinate
    auxiliary = corrected.candidate("auxiliary_forecast").terminal_coordinate
    axis_findings: dict[str, object] = {}
    for axis in AXES:
        metric = auxiliary.axes[axis]
        axis_findings[axis] = {
            "identity_scope": IDENTITY_SCOPES[axis],
            "auxiliary_nats": metric.nats,
            "auxiliary_exact_accuracy": metric.exact_accuracy,
            "no_boundary_baseline_accuracy": metric.no_boundary_baseline_accuracy,
            "exact_accuracy_minus_baseline": (
                metric.exact_accuracy - metric.no_boundary_baseline_accuracy
            ),
            "auxiliary_below_no_boundary_baseline": (
                metric.exact_accuracy < metric.no_boundary_baseline_accuracy
            ),
            "innovation_exact_accuracy": metric.innovation_exact_accuracy,
            "continuation_exact_accuracy": metric.continuation_exact_accuracy,
        }
    return {
        "observational_isolation": (
            "dormant_head and detached_probe byte evaluations are exactly equal "
            "at every checkpoint and terminal evaluation"
        ),
        "terminal_coordinate_total_nats": {
            "dormant_head": dormant.total_nats,
            "detached_probe": detached.total_nats,
            "auxiliary_forecast": auxiliary.total_nats,
        },
        "detached_nats_reduction_vs_dormant": (
            dormant.total_nats - detached.total_nats
        ),
        "auxiliary_nats_reduction_vs_detached": (
            detached.total_nats - auxiliary.total_nats
        ),
        "auxiliary_nats_reduction_vs_dormant": (
            dormant.total_nats - auxiliary.total_nats
        ),
        "terminal_auxiliary_axes": axis_findings,
        "interpretation": (
            "The backbone contains decodable provenance and auxiliary supervision "
            "shapes it much more strongly. The current absolute-coordinate decoder "
            "still underperforms the known-source no-boundary continuation baseline "
            "on exact placement, while auxiliary supervision worsens byte bpb at "
            "this observed root."
        ),
        "claim_boundary": (
            "Mechanism screen only: one deterministic root cannot rank architectures "
            "or estimate training-root variance."
        ),
    }


def analyze(
    corrected: Screen,
    superseded: Screen,
    status: StatusEvidence,
    transformer_source_sha3_256: str,
    contract_path: Path,
    contract_sha3_256: str,
    analyzer_source_sha3_256: str,
) -> dict[str, object]:
    return {
        "author": AUTHOR,
        "analyzer_version": ANALYZER_VERSION,
        "analyzer_source_sha3_256": analyzer_source_sha3_256,
        "equality_band_bpb": EQUALITY_BAND_BPB,
        "equality_rule": "abs(candidate_minus_control_bpb) < equality_band_bpb",
        "corrected_input": {
            "path": str(corrected.path),
            "sha3_256": corrected.sha3_256,
            "transformer_source_sha3_256": corrected.source_sha3_256,
        },
        "superseded_input": {
            "path": str(superseded.path),
            "sha3_256": superseded.sha3_256,
            "transformer_source_sha3_256": superseded.source_sha3_256,
            "status": "superseded_child_local_hierarchy_metrics",
        },
        "status_log": {
            "path": str(status.path),
            "sha3_256": status.sha3_256,
            "events": status.events,
            "completed_at": status.observed_at,
        },
        "coordinate_contract": {
            "path": str(contract_path),
            "sha3_256": contract_sha3_256,
            "version": EXPECTED_CONTRACT_VERSION,
        },
        "on_disk_transformer_source_sha3_256": transformer_source_sha3_256,
        "experiment_root": corrected.experiment_root,
        "parameters": corrected.candidates[0].parameters,
        "optimizer_updates_per_candidate": MINIMUM_SCIENTIFIC_UPDATES,
        "forecast_horizon": FORECAST_HORIZON,
        "validation_batches": corrected.evaluation_batches,
        "replay_audit": verify_replay(corrected, superseded),
        "checkpoint_byte_contrasts": checkpoint_byte_contrasts(corrected),
        "primary_byte_contrast": primary_byte_contrast(corrected),
        "mechanism_findings": mechanism_findings(corrected),
        "checkpoint_metrics": checkpoint_table(corrected),
    }


def stamped_json(out_dir: Path, payload: Mapping[str, object]) -> Path:
    enriched: dict[str, object] = {"author": AUTHOR, **payload}
    data = (json.dumps(enriched, indent=2, sort_keys=True) + "\n").encode("utf-8")
    digest = hashlib.sha3_256(data).hexdigest()[:12]
    stamp = datetime.now(ZoneInfo("America/New_York")).strftime("%Y%m%dT%H%M%SNYC")
    filename = (
        f"hierarchical_coordinate_screen_analysis_v{ANALYZER_VERSION}_"
        f"{stamp}_{digest}.json"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    final_path = out_dir / filename
    draft_path = out_dir / f".{filename}.draft"
    if final_path.exists() or draft_path.exists():
        raise FileExistsError(final_path)
    draft_path.write_bytes(data)
    _ = draft_path.replace(final_path)
    return final_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("corrected_path", type=Path)
    parser.add_argument("superseded_path", type=Path)
    parser.add_argument("status_path", type=Path)
    parser.add_argument(
        "--transformer-source",
        type=Path,
        default=Path(
            "experiments/phase_token_transformer/"
            "contextual_phase_token_layouts---draft-v12.py"
        ),
    )
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results/phase_token_transformer"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    corrected_path = cast(Path, args.corrected_path)
    superseded_path = cast(Path, args.superseded_path)
    status_path = cast(Path, args.status_path)
    transformer_source = cast(Path, args.transformer_source)
    repo_root = cast(Path, args.repo_root)
    out_dir = cast(Path, args.out_dir)
    corrected = Screen.parse(corrected_path, hierarchy_required=True)
    superseded = Screen.parse(superseded_path, hierarchy_required=False)
    status = StatusEvidence.parse(status_path, corrected)
    transformer_digest = verify_corrected_source(transformer_source, corrected)
    contract_path, contract_digest = verify_contract(repo_root, corrected)
    analyzer_digest = sha3_file(Path(__file__))
    output_path = stamped_json(
        out_dir,
        analyze(
            corrected,
            superseded,
            status,
            transformer_digest,
            contract_path,
            contract_digest,
            analyzer_digest,
        ),
    )
    print(f"wrote {output_path}")


if __name__ == "__main__":
    main()
