"""Stacking, geometry, and gradient laws for the complete coupled model."""

from __future__ import annotations

import math
import unittest

import torch
import torch.nn.functional as F

from phase_the_first.coupled_language_model import (
    CoupledConfig,
    CoupledPhaseScalarBlock,
    CoupledPhaseScalarByteLanguageModel,
)
from phase_the_first.geometry import HybridResidual, Phase, Scalar


class CoupledPhaseScalarBlockLaws(unittest.TestCase):
    def test_one_four_and_eight_blocks_have_finite_gradients(self) -> None:
        for depth in (1, 4, 8):
            with self.subTest(depth=depth):
                config = CoupledConfig(
                    layers=depth,
                    model_width=48,
                    heads=4,
                    phase_hidden_dimensions=48,
                    scalar_hidden_dimensions=24,
                    packing_candidate_factor=2,
                )
                blocks = torch.nn.ModuleList(
                    CoupledPhaseScalarBlock(config) for _ in range(depth)
                )
                phase = torch.randn(2, 5, 32, requires_grad=True)
                scalar = torch.zeros(2, 5, 16, requires_grad=True)
                state = HybridResidual(Phase(phase), Scalar(scalar))
                for block in blocks:
                    state, telemetry = block(state)
                    self.assertTrue(
                        bool(torch.isfinite(telemetry.phase_attention_entropy))
                    )
                loss = state.phase.radians.square().mean()
                loss = loss + state.scalar.values.square().mean()
                loss.backward()
                self.assertIsNotNone(phase.grad)
                self.assertIsNotNone(scalar.grad)
                assert phase.grad is not None
                assert scalar.grad is not None
                self.assertTrue(bool(torch.isfinite(phase.grad).all()))
                self.assertTrue(bool(torch.isfinite(scalar.grad).all()))
                self.assertTrue(bool((state.phase.radians >= -math.pi).all()))
                self.assertTrue(bool((state.phase.radians < math.pi).all()))


class CoupledLanguageModelLaws(unittest.TestCase):
    def test_fixed_input_mixed_decoder_and_all_parameter_gradients(self) -> None:
        config = CoupledConfig(
            layers=2,
            model_width=48,
            heads=4,
            phase_hidden_dimensions=48,
            scalar_hidden_dimensions=24,
            packing_candidate_factor=2,
        )
        model = CoupledPhaseScalarByteLanguageModel(config, document_count=5)
        tokens = torch.randint(256, (2, 8))
        positions = torch.arange(8).expand(2, -1)
        documents = torch.tensor((0, 1))
        embedded = model.embed(tokens, positions, documents)
        torch.testing.assert_close(
            embedded.scalar.values,
            torch.zeros_like(embedded.scalar.values),
            rtol=0,
            atol=0,
        )
        decoded = model(tokens, positions, documents)
        self.assertEqual(decoded.total.shape, (2, 8, 256))
        loss = F.cross_entropy(decoded.total.flatten(0, 1), torch.randint(256, (16,)))
        loss.backward()
        invalid = [
            name
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
            and (
                parameter.grad is None
                or not bool(torch.isfinite(parameter.grad).all())
            )
        ]
        self.assertEqual(invalid, [])

    def test_serious_configuration_has_the_discussed_shape(self) -> None:
        config = CoupledConfig()
        model = CoupledPhaseScalarByteLanguageModel(config, document_count=25)
        self.assertEqual(len(model.blocks), 16)
        self.assertEqual(model.layout.phase_dimensions, 256)
        self.assertEqual(model.layout.scalar_dimensions, 128)
        parameters = sum(parameter.numel() for parameter in model.parameters())
        self.assertGreater(parameters, 20_000_000)
        self.assertLess(parameters, 80_000_000)


if __name__ == "__main__":
    unittest.main()
