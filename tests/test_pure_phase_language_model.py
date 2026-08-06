"""Laws for the pure-phase coupled-router treatments."""

from __future__ import annotations

import math
import unittest

import torch
import torch.nn.functional as F

from phase_the_first.geometry import Phase, retract_phase
from phase_the_first.pure_phase_language_model import (
    PurePhaseAttention,
    PurePhaseBlock,
    PurePhaseByteLanguageModel,
    PurePhaseConfig,
    TokenPhaseEncoding,
    coprime_residue_byte_codebook,
)


class CoprimeResidueCodebookLaws(unittest.TestCase):
    def test_codebook_is_injective_and_has_the_selected_phase_orders(self) -> None:
        codebook = coprime_residue_byte_codebook()
        self.assertEqual(codebook.shape, (256, 8))
        lifted = torch.cat((torch.cos(codebook), torch.sin(codebook)), dim=-1)
        self.assertEqual(torch.unique(lifted.round(decimals=5), dim=0).shape[0], 256)
        moduli = (5, 7, 11, 13, 17, 19, 23, 29)
        for lane, modulus in enumerate(moduli):
            torch.testing.assert_close(codebook[0, lane], codebook[modulus, lane])


class PurePhaseLanguageModelLaws(unittest.TestCase):
    def test_attention_phase_write_is_not_interval_capped(self) -> None:
        attention = PurePhaseAttention(phase_dimensions=1, heads=1)
        with torch.no_grad():
            attention.qkv_turn.weight.zero_()
            attention.qkv_turn.bias.zero_()
            attention.oriented_real_value.weight.zero_()
            attention.oriented_real_value.weight[0, 1] = 2.0
            attention.output.weight.zero_()
            attention.output.weight[0, 0] = 1.0

        result = attention(Phase(torch.zeros(1, 1, 1)))
        torch.testing.assert_close(result.increment, torch.tensor([[[2.0]]]))
        self.assertGreater(result.increment.item(), math.pi / 8.0)

    def test_mlp_phase_write_is_not_interval_capped(self) -> None:
        config = PurePhaseConfig(
            model_width=1,
            heads=1,
            phase_hidden_dimensions=1,
        )
        block = PurePhaseBlock(config)
        with torch.no_grad():
            for parameter in block.attention.parameters():
                parameter.zero_()
            block.mlp.gate_value.weight.zero_()
            block.mlp.gate_value.bias[:] = torch.tensor((10.0, 1.0))
            block.mlp.output.weight.fill_(1.0)

        result = block(Phase(torch.zeros(1, 1, 1)))
        raw_increment = torch.nn.functional.silu(torch.tensor(10.0))
        expected = retract_phase(Phase(raw_increment.reshape(1, 1, 1)))
        torch.testing.assert_close(result.radians, expected.radians)

    def test_both_encodings_have_finite_forward_backward_without_scalar_state(self) -> None:
        for encoding in TokenPhaseEncoding:
            with self.subTest(encoding=encoding.value):
                config = PurePhaseConfig(
                    token_encoding=encoding.value,
                    layers=1,
                    phase_hidden_dimensions=96,
                    packing_candidate_factor=2,
                )
                model = PurePhaseByteLanguageModel(config, document_count=5)
                tokens = torch.randint(256, (2, 8))
                positions = torch.arange(8).expand(2, -1)
                documents = torch.tensor((0, 1))
                output = model(tokens, positions, documents)
                self.assertEqual(model.layout.scalar_dimensions, 0)
                self.assertEqual(output.total.shape, (2, 8, 256))
                torch.testing.assert_close(
                    output.scalar,
                    torch.zeros_like(output.scalar),
                    rtol=0,
                    atol=0,
                )
                loss = F.cross_entropy(
                    output.total.flatten(0, 1), torch.randint(256, (16,))
                )
                loss.backward()
                invalid = [
                    name
                    for name, parameter in model.named_parameters()
                    if parameter.numel()
                    and (
                        parameter.grad is None
                        or not bool(torch.isfinite(parameter.grad).all())
                    )
                ]
                self.assertEqual(invalid, [])

    def test_serious_configuration_is_four_layers_and_about_six_million_parameters(
        self,
    ) -> None:
        config = PurePhaseConfig(
            token_encoding=TokenPhaseEncoding.COPRIME_RESIDUES.value
        )
        model = PurePhaseByteLanguageModel(config, document_count=25)
        self.assertEqual(len(model.blocks), 4)
        parameters = sum(parameter.numel() for parameter in model.parameters())
        self.assertGreater(parameters, 5_000_000)
        self.assertLess(parameters, 8_000_000)


if __name__ == "__main__":
    unittest.main()
