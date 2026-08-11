"""Causal-admission tests for PrimePhase byte-input trajectories.

Author: Carter Schonwald
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
import zipfile
from datetime import UTC, datetime
from pathlib import Path

from phase_the_first.prime_phase_trajectory_comparison import (
    JournalAdmissionError,
    compare_byte_input_journals,
    write_comparison_artifacts,
)


def _start(byte_input: str) -> dict[str, object]:
    return {
        "event": "start",
        "architecture_key": "prime_phase_coordinate_lm.v0",
        "architecture_schema_version": 1,
        "byte_input": byte_input,
        "byte_output": "projective_bits",
        "chunks": [[0, 18], [18, 36], [36, 41]],
        "config": {
            "byte_input": byte_input,
            "byte_output": "projective_bits",
            "compile_model": True,
            "learning_rate": 3.0e-4,
            "matrix_optimizer_treatment": "shared_angle_step",
            "matrix_parameterization": "euclidean",
            "phase_dtype": "float32",
            "projective_readout_initialization": "uniform_logits_zero",
            "seed": 1_847_293_651,
            "steps": 2,
            "validation_interval": 1,
        },
        "corpus_content_hash": "corpus",
        "device": "NVIDIA GeForce RTX 3060",
        "dirty_worktree_fingerprint": f"dirty-{byte_input}",
        "git_commit": f"commit-{byte_input}",
        "git_worktree_clean": False,
        "input_byte_codebook": {
            "dtype": "torch.float32",
            "sha3_256": f"codebook-{byte_input}",
            "shape": [256, 8 if byte_input == "centered" else 256],
        },
        "matrix_optimizer_treatment": "shared_angle_step",
        "matrix_parameterization": "euclidean",
        "model_source_sha3_256": "model-source",
        "optimizer": {"betas": [0.9, 0.95], "name": "AdamW"},
        "output_byte_codebook": {
            "dtype": "torch.float32",
            "sha3_256": "output-codebook",
            "shape": [256, 8],
        },
        "parameters": 23_284_836,
        "precision": "float32_parameters_compute_and_loss",
        "projective_readout_initialization": "uniform_logits_zero",
        "runner_source_sha3_256": "runner-source",
        "schedule": "fixed",
        "semantic_index_content_hash": "semantic-index",
        "spans_content_hash": "spans",
    }


def _measurement(step: int, loss: float) -> dict[str, object]:
    return {
        "event": "measurement",
        "step": step,
        "bpb/train": loss,
        "bpb/validation_iid": loss + 0.1,
        "bpb/validation_ood": loss + 0.2,
        "data/effective_passes": step / 10.0,
        "data/target_bytes_per_parameter": step / 20.0,
        "data/targets_seen": step * 10_537,
        "optimization/learning_rate": 3.0e-4,
        "optimization/matrix_learning_rate": 3.0e-4,
    }


def _write_journal(
    directory: Path,
    label: str,
    byte_input: str,
    losses: tuple[float, float],
    *,
    mutate_start: tuple[str, object] | None = None,
    targets_seen_delta: int = 0,
    complete: bool = True,
    ) -> Path:
    start = _start(byte_input)
    if mutate_start is not None:
        path, value = mutate_start
        if path.startswith("config."):
            config = start["config"]
            assert isinstance(config, dict)
            config[path.removeprefix("config.")] = value
        else:
            start[path] = value
    measurements = [_measurement(step, loss) for step, loss in enumerate(losses, 1)]
    terminal_targets_seen = measurements[-1]["data/targets_seen"]
    assert isinstance(terminal_targets_seen, int)
    measurements[-1]["data/targets_seen"] = (
        terminal_targets_seen + targets_seen_delta
    )
    records: list[dict[str, object]] = [start, *measurements]
    if complete:
        checkpoint = directory / f"{label}.pt"
        checkpoint.write_bytes(f"checkpoint-bytes-{label}".encode())
        checkpoint_hash = hashlib.sha3_256(checkpoint.read_bytes()).hexdigest()
        records.extend(
            (
                {
                    "event": "checkpoint",
                    "path": str(checkpoint),
                    "sha3_256": checkpoint_hash,
                    "step": 2,
                },
                {
                    "checkpoint": str(checkpoint),
                    "checkpoint_sha3_256": checkpoint_hash,
                    "event": "complete",
                    "step": 2,
                },
            )
        )
    journal = directory / f"{label}.ndjson"
    journal.write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )
    return journal


class PrimePhaseTrajectoryComparisonTests(unittest.TestCase):
    def test_admits_only_named_byte_input_difference_and_records_deltas(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            directory = Path(raw_directory)
            centered = _write_journal(
                directory, "centered", "centered", (5.0, 4.0)
            )
            character = _write_journal(
                directory, "character", "character", (4.5, 3.5)
            )
            shuffled = _write_journal(
                directory, "shuffled", "shuffled", (4.8, 3.8)
            )

            result = compare_byte_input_journals(
                (("centered", centered), ("character", character), ("shuffled", shuffled)),
                baseline_label="centered",
            )

        self.assertTrue(result["admitted"])
        self.assertEqual(result["baseline_label"], "centered")
        trajectory = result["validation_trajectory"]
        self.assertIsInstance(trajectory, list)
        terminal = trajectory[-1]
        self.assertEqual(terminal["step"], 2)
        arms = terminal["arms"]
        self.assertAlmostEqual(arms["character"]["delta_iid_vs_baseline"], -0.5)
        self.assertAlmostEqual(arms["shuffled"]["delta_ood_vs_baseline"], -0.2)

    def test_rejects_projective_decoder_initialization_drift(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            directory = Path(raw_directory)
            centered = _write_journal(
                directory, "centered", "centered", (5.0, 4.0)
            )
            character = _write_journal(
                directory,
                "character",
                "character",
                (4.5, 3.5),
                mutate_start=(
                    "config.projective_readout_initialization",
                    "historical_xavier",
                ),
            )

            with self.assertRaisesRegex(
                JournalAdmissionError, "serialized start-state mismatch"
            ):
                compare_byte_input_journals(
                    (("centered", centered), ("character", character)),
                    baseline_label="centered",
                )

    def test_rejects_incomplete_journal(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            directory = Path(raw_directory)
            centered = _write_journal(
                directory, "centered", "centered", (5.0, 4.0)
            )
            character = _write_journal(
                directory, "character", "character", (4.5, 3.5), complete=False
            )

            with self.assertRaisesRegex(JournalAdmissionError, "complete event"):
                compare_byte_input_journals(
                    (("centered", centered), ("character", character)),
                    baseline_label="centered",
                )

    def test_rejects_training_exposure_drift(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            directory = Path(raw_directory)
            centered = _write_journal(
                directory, "centered", "centered", (5.0, 4.0)
            )
            character = _write_journal(
                directory,
                "character",
                "character",
                (4.5, 3.5),
                targets_seen_delta=1,
            )

            with self.assertRaisesRegex(JournalAdmissionError, "schedule mismatch"):
                compare_byte_input_journals(
                    (("centered", centered), ("character", character)),
                    baseline_label="centered",
                )

    def test_rejects_checkpoint_bytes_that_do_not_match_the_recorded_hash(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            directory = Path(raw_directory)
            centered = _write_journal(
                directory, "centered", "centered", (5.0, 4.0)
            )
            character = _write_journal(
                directory, "character", "character", (4.5, 3.5)
            )
            (directory / "character.pt").write_bytes(b"tampered")

            with self.assertRaisesRegex(
                JournalAdmissionError, "checkpoint bytes do not match"
            ):
                compare_byte_input_journals(
                    (("centered", centered), ("character", character)),
                    baseline_label="centered",
                )

    def test_writes_content_addressed_deterministic_source_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            directory = Path(raw_directory)
            centered = _write_journal(
                directory, "centered", "centered", (5.0, 4.0)
            )
            character = _write_journal(
                directory, "character", "character", (4.5, 3.5)
            )
            arms = (("centered", centered), ("character", character))
            result = compare_byte_input_journals(arms, baseline_label="centered")
            instant = datetime(2026, 8, 11, 14, 30, tzinfo=UTC)
            first = write_comparison_artifacts(
                result, arms, directory / "first", now=instant
            )
            second = write_comparison_artifacts(
                result, arms, directory / "second", now=instant
            )

            result_hash = hashlib.sha3_256(first.result.read_bytes()).hexdigest()
            bundle_hash = hashlib.sha3_256(first.bundle.read_bytes()).hexdigest()
            self.assertTrue(first.result.name.endswith(f"_{result_hash[:12]}.json"))
            self.assertTrue(first.bundle.name.endswith(f"_{bundle_hash[:12]}.zip"))
            self.assertIn("_20260811T103000NYC_", first.result.name)
            self.assertEqual(first.bundle.read_bytes(), second.bundle.read_bytes())
            with zipfile.ZipFile(first.bundle) as archive:
                names = sorted(archive.namelist())
            self.assertEqual(
                names,
                [
                    f"outputs/{first.result.name}",
                    f"sources/centered__{centered.name}",
                    f"sources/character__{character.name}",
                ],
            )


if __name__ == "__main__":
    unittest.main()
