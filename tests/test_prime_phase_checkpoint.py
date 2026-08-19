"""Restricted-loader regression tests for PrimePhase checkpoints.

Author: Carter Schonwald
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from phase_the_first.compact_matrix import MatrixParameterization
from phase_the_first.geometry import Phase
from phase_the_first.phase_codebooks import (
    root257_complete_character_byte_codebook,
    root257_ordered_byte_codebook,
    root257_shuffled_marginal_byte_codebook,
)
from phase_the_first.prime_phase_language_model import (
    PrimePhaseByteInput,
    PrimePhaseByteOutput,
    PrimePhaseLanguageModel,
    PrimePhaseOutputHead,
    PrimePhaseProjectiveReadoutInitialization,
    PrimePhaseRoot257ScaleParameterization,
    Root257AccumulatedPositiveCircularVoteOutputHead,
    Root257SummedCircularOutputHead,
    initialize_projective_readout_,
)
from phase_the_first.prime_phase_training import (
    PrimePhaseTrainingConfig,
    checkpoint_config_record,
    output_byte_codebook,
)
from phase_the_first.semantic_coordinates import (
    ClassRunKindPhase,
    SentenceInParagraphPhase,
    TokenInputFacts,
    WordInSentencePhase,
)


class PrimePhaseCheckpointTests(unittest.TestCase):
    def test_shuffled_root257_control_matches_marginals_not_characters(self) -> None:
        shuffled = root257_shuffled_marginal_byte_codebook()
        character_bank = root257_complete_character_byte_codebook()
        expected_marginal = root257_ordered_byte_codebook().expand(256, 256)

        self.assertEqual(tuple(shuffled.shape), (256, 256))
        torch.testing.assert_close(
            torch.sort(shuffled, dim=0).values,
            expected_marginal,
            rtol=0.0,
            atol=0.0,
        )
        self.assertFalse(torch.equal(shuffled, character_bank))

        rotors = torch.polar(torch.ones_like(shuffled), shuffled)
        gram = rotors @ rotors.conj().T
        character_gram = 257.0 * torch.eye(256, dtype=gram.dtype) - torch.ones(
            (256, 256), dtype=gram.dtype
        )
        self.assertGreater(float((gram - character_gram).abs().max()), 1.0)

        model = PrimePhaseLanguageModel(
            byte_input=PrimePhaseByteInput.SHUFFLED_ROOT257_MARGINALS
        )
        self.assertEqual(
            sum(parameter.numel() for parameter in model.parameters()),
            23_284_836,
        )

    def test_complete_root257_character_bank_is_a_regular_simplex(self) -> None:
        angles = root257_complete_character_byte_codebook()
        self.assertEqual(tuple(angles.shape), (256, 256))

        rotors = torch.polar(torch.ones_like(angles), angles)
        gram = rotors @ rotors.conj().T
        expected = 257.0 * torch.eye(256, dtype=gram.dtype) - torch.ones(
            (256, 256), dtype=gram.dtype
        )
        torch.testing.assert_close(gram, expected, rtol=2.0e-5, atol=2.0e-4)

    def test_complete_character_bank_fills_256_byte_lanes(self) -> None:
        model = PrimePhaseLanguageModel(
            byte_input=PrimePhaseByteInput.COMPLETE_ROOT257_CHARACTER_BANK
        )
        self.assertEqual(
            sum(parameter.numel() for parameter in model.parameters()),
            23_284_836,
        )
        tokens = torch.tensor([[0, 127, 255]], dtype=torch.int64)
        shape = (*tokens.shape, 1)
        facts = TokenInputFacts(
            WordInSentencePhase(Phase(torch.full(shape, 0.1))),
            SentenceInParagraphPhase(Phase(torch.full(shape, 0.2))),
            ClassRunKindPhase(Phase(torch.full(shape, 0.3))),
        )
        embedded = model.embed(tokens, facts).radians

        torch.testing.assert_close(
            embedded[..., :256],
            root257_complete_character_byte_codebook()[tokens],
            rtol=0.0,
            atol=0.0,
        )
        torch.testing.assert_close(
            embedded[..., 256:259],
            torch.tensor((0.1, 0.2, 0.3)).expand(*tokens.shape, -1),
            rtol=0.0,
            atol=0.0,
        )
        self.assertEqual(int(torch.count_nonzero(embedded[..., 259:])), 0)

    def test_projective_readout_initialization_distributions_are_distinct(self) -> None:
        zero = PrimePhaseOutputHead()
        initialize_projective_readout_(
            zero,
            PrimePhaseProjectiveReadoutInitialization.UNIFORM_LOGITS_ZERO,
        )
        self.assertEqual(int(torch.count_nonzero(zero.phase_readout.weight)), 0)
        self.assertEqual(int(torch.count_nonzero(zero.phase_readout.bias)), 0)

        torch.manual_seed(0xC0FFEE)
        historical = PrimePhaseOutputHead()
        initialize_projective_readout_(
            historical,
            PrimePhaseProjectiveReadoutInitialization.HISTORICAL_XAVIER_NORMAL_SQRT2,
        )
        self.assertGreater(int(torch.count_nonzero(historical.phase_readout.weight)), 0)
        self.assertEqual(int(torch.count_nonzero(historical.phase_readout.bias)), 0)

    def test_model_records_selected_projective_initialization(self) -> None:
        model = PrimePhaseLanguageModel(
            projective_readout_initialization=(
                PrimePhaseProjectiveReadoutInitialization.HISTORICAL_XAVIER_NORMAL_SQRT2
            )
        )
        self.assertEqual(
            model.projective_readout_initialization,
            PrimePhaseProjectiveReadoutInitialization.HISTORICAL_XAVIER_NORMAL_SQRT2,
        )
        assert isinstance(model.output, PrimePhaseOutputHead)
        self.assertGreater(
            int(torch.count_nonzero(model.output.phase_readout.weight)), 0
        )

    def test_every_output_head_exposes_exact_candidate_codebook(self) -> None:
        projective = output_byte_codebook(PrimePhaseOutputHead())
        summed = output_byte_codebook(Root257SummedCircularOutputHead())
        positive = output_byte_codebook(
            Root257AccumulatedPositiveCircularVoteOutputHead()
        )

        self.assertEqual(tuple(projective.shape), (256, 8))
        self.assertEqual(tuple(summed.shape), (256,))
        self.assertEqual(tuple(positive.shape), (256,))
        torch.testing.assert_close(summed, positive, rtol=0.0, atol=0.0)

    def test_training_config_has_no_pickle_globals(self) -> None:
        config = PrimePhaseTrainingConfig(
            steps=1,
            matrix_parameterization=MatrixParameterization.EUCLIDEAN,
            phase_dtype="float32",
            byte_input=PrimePhaseByteInput.REPEATED_ROOT257,
            byte_output=PrimePhaseByteOutput.SUMMED_ROOT257_CIRCULAR_LOGITS,
            root257_scale_parameterization=(
                PrimePhaseRoot257ScaleParameterization.LEARNED_RAW_INVERSE_RESIDUAL
            ),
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
            root257_scale_parameterization=(
                PrimePhaseRoot257ScaleParameterization.LEARNED_UNIT_CONCENTRATION
            ),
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
            payload["config"]["root257_scale_parameterization"],
            "learned_unit_concentration",
        )


if __name__ == "__main__":
    unittest.main()
