"""Restricted-loader regression tests for PrimePhase checkpoints.

Author: Carter Schonwald
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from phase_the_first.compact_matrix import MatrixParameterization
from phase_the_first.prime_phase_language_model import (
    PrimePhaseByteInput,
    PrimePhaseByteOutput,
    PrimePhaseRoot257ScaleLaw,
)
from phase_the_first.prime_phase_training import (
    PrimePhaseTrainingConfig,
    checkpoint_config_record,
)


class PrimePhaseCheckpointTests(unittest.TestCase):
    def test_training_config_has_no_pickle_globals(self) -> None:
        config = PrimePhaseTrainingConfig(
            steps=1,
            matrix_parameterization=MatrixParameterization.EUCLIDEAN,
            phase_dtype="float32",
            byte_input=PrimePhaseByteInput.REPEATED_ROOT257,
            byte_output=PrimePhaseByteOutput.SUMMED_ROOT257_CIRCULAR_LOGITS,
            root257_scale_law=(PrimePhaseRoot257ScaleLaw.LEARNED_RAW_INVERSE_RESIDUAL),
        )
        config_record = checkpoint_config_record(config)

        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "checkpoint.pt"
            torch.save(
                {
                    "config": config_record,
                    "metadata": {"config": config_record},
                    "step": 1,
                },
                checkpoint,
            )

            self.assertEqual(
                torch.serialization.get_unsafe_globals_in_checkpoint(checkpoint), []
            )
            payload = torch.load(checkpoint, weights_only=True)

        self.assertEqual(payload["config"]["matrix_parameterization"], "euclidean")
        self.assertEqual(payload["config"]["byte_input"], "repeated_root257")
        self.assertEqual(
            payload["config"]["byte_output"], "summed_root257_circular_logits"
        )

    def test_positive_vote_config_has_no_pickle_globals(self) -> None:
        config = PrimePhaseTrainingConfig(
            steps=1,
            matrix_parameterization=MatrixParameterization.EUCLIDEAN,
            phase_dtype="float32",
            byte_input=PrimePhaseByteInput.REPEATED_ROOT257,
            byte_output=(
                PrimePhaseByteOutput.ACCUMULATED_POSITIVE_ROOT257_CIRCULAR_VOTES
            ),
            root257_scale_law=(PrimePhaseRoot257ScaleLaw.LEARNED_UNIT_CONCENTRATION),
        )
        config_record = checkpoint_config_record(config)

        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "positive-votes.pt"
            torch.save({"config": config_record, "step": 1}, checkpoint)
            self.assertEqual(
                torch.serialization.get_unsafe_globals_in_checkpoint(checkpoint), []
            )
            payload = torch.load(checkpoint, weights_only=True)

        self.assertEqual(
            payload["config"]["byte_output"],
            "accumulated_positive_root257_circular_votes",
        )
        self.assertEqual(
            payload["config"]["root257_scale_law"],
            "learned_unit_concentration",
        )


if __name__ == "__main__":
    unittest.main()
