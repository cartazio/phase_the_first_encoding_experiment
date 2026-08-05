"""Focused laws for the fresh amplitude-free phase/scalar experiment."""

from __future__ import annotations

import importlib.util
import math
import os
import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

SOURCE = (
    Path(__file__).resolve().parents[1]
    / "experiments"
    / "phase_token_transformer"
    / "evil_phase_scalar_hybrid_lm---draft-v1.py"
)
SPEC = importlib.util.spec_from_file_location("evil_phase_scalar_hybrid_lm", SOURCE)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class PhaseScalarHybridLaws(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.manual_seed(13)
        cls.config = MODULE.Config(
            steps=1,
            batch_size=2,
            sequence_length=8,
            layers=2,
            model_width=48,
            heads=4,
            packing_candidate_factor=2,
            compile_model=False,
            dtype="float32",
        )
        cls.model = MODULE.PhaseScalarHybridByteLanguageModel(
            cls.config, document_count=5
        )
        cls.tokens = torch.randint(256, (2, 8))
        cls.positions = torch.arange(8).expand(2, -1)
        cls.documents = torch.tensor((0, 1))

    def test_token_packing_is_deterministic_noncolliding_hemisphere_code(self) -> None:
        codebook = self.model.input_embedding.token_codebook
        alignment = torch.cos(codebook).mean(dim=-1)
        self.assertTrue(
            bool(torch.all(alignment >= self.config.packing_hemisphere_margin - 1.0e-6))
        )
        distance = MODULE.chordal_distance_matrix(codebook)
        distance.fill_diagonal_(float("inf"))
        self.assertGreater(float(distance.min()), 0.0)
        second = MODULE.gauge_hemisphere_maximin_codebook(
            256,
            self.model.layout.banks.token_identity,
            self.config.seed + 101,
            self.config.packing_candidate_factor,
            self.config.packing_hemisphere_margin,
        )
        torch.testing.assert_close(codebook, second, rtol=0, atol=0)

    def test_greedy_farthest_code_follows_known_recurrence(self) -> None:
        candidates = torch.tensor(
            ((0.0,), (0.5 * math.pi,), (math.pi,), (-0.5 * math.pi,))
        )
        chosen = MODULE._greedy_farthest_code(candidates, code_count=3, first=0)
        expected = candidates[torch.tensor((0, 2, 1))]
        torch.testing.assert_close(chosen, expected, rtol=0, atol=0)

    def test_impractical_hemisphere_margin_fails_boundedly(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "rejected too many candidates"):
            MODULE.gauge_hemisphere_maximin_codebook(
                code_count=2,
                dimensions=32,
                seed=7,
                candidate_factor=2,
                margin=0.999999,
                maximum_draw_batches=1,
            )

    def test_input_banks_are_concatenated_and_scalar_input_is_zero(self) -> None:
        banks = self.model.input_embedding.banks(
            self.tokens, self.positions, self.documents
        )
        phase = banks.concatenate().radians
        layout = self.model.layout
        self.assertEqual(phase.shape, (2, 8, layout.phase_dimensions))
        torch.testing.assert_close(
            phase[..., layout.banks.token_slice],
            banks.token_identity.phase.radians,
            rtol=0,
            atol=0,
        )
        embedded = self.model.embed(self.tokens, self.positions, self.documents)
        torch.testing.assert_close(
            embedded.scalar.values,
            torch.zeros_like(embedded.scalar.values),
            rtol=0,
            atol=0,
        )
        half_arc = 0.5 * self.config.coordinate_arc_width
        for coordinate_bank in (banks.sequence, banks.provenance, banks.flags):
            self.assertGreaterEqual(
                float(coordinate_bank.phase.radians.min()), -half_arc - 1.0e-6
            )
            self.assertLessEqual(
                float(coordinate_bank.phase.radians.max()), half_arc + 1.0e-6
            )

    def test_forward_backward_is_finite_and_phase_retracts(self) -> None:
        model = MODULE.PhaseScalarHybridByteLanguageModel(self.config, document_count=5)
        decoded = model(self.tokens, self.positions, self.documents)
        target = torch.randint(256, (2, 8))
        loss = F.cross_entropy(decoded.total.flatten(0, 1), target.flatten())
        loss.backward()
        self.assertTrue(bool(torch.isfinite(loss)))
        invalid_gradients = [
            name
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
            and (
                parameter.grad is None or not bool(torch.isfinite(parameter.grad).all())
            )
        ]
        self.assertEqual(invalid_gradients, [])
        torch.testing.assert_close(
            decoded.total,
            decoded.phase + decoded.scalar,
            rtol=0,
            atol=0,
        )
        with torch.no_grad():
            model.decoder.phase_prototypes.add_(9.0 * math.tau)
        model.retract_phase_parameters_()
        prototypes = model.decoder.phase_prototypes.detach()
        self.assertGreaterEqual(float(prototypes.min()), -math.pi)
        self.assertLess(float(prototypes.max()), math.pi)

    def test_complete_model_is_causal_and_phase_steps_are_bounded(self) -> None:
        model = MODULE.PhaseScalarHybridByteLanguageModel(self.config, document_count=5)
        changed = self.tokens.clone()
        changed[:, -1] = torch.remainder(changed[:, -1] + 1, 256)
        baseline = model(self.tokens, self.positions, self.documents).total
        counterfactual = model(changed, self.positions, self.documents).total
        torch.testing.assert_close(
            baseline[:, :-1], counterfactual[:, :-1], rtol=1.0e-6, atol=1.0e-6
        )

        state = model.embed(self.tokens, self.positions, self.documents)
        block = model.blocks[0]
        observation = MODULE.observe_phase(state.phase)
        attention = block.phase_attention(state.phase, observation)
        self.assertLessEqual(
            float(attention.increment.radians.detach().abs().max()),
            self.config.phase_attention_max_step + 1.0e-6,
        )
        normalized_scalar = MODULE.Scalar(block.scalar_mlp_norm(state.scalar.values))
        mlp_increment = block.periodic_tangent_mlp(
            normalized_scalar, observation, attention.coherence
        )
        self.assertLessEqual(
            float(mlp_increment.radians.detach().abs().max()),
            self.config.phase_mlp_max_step + 1.0e-6,
        )

    def test_optimizer_geometry_excludes_angles_biases_and_norm_gains(self) -> None:
        classified = MODULE.classify_parameters(self.model)
        by_name = {item.name: item.geometry for item in classified}
        self.assertIs(
            by_name["decoder.phase_prototypes"], MODULE.ParameterGeometry.PHASE_ANGLE
        )
        groups = MODULE.optimizer_parameter_groups(self.model, self.config.weight_decay)
        for group in groups:
            if group["geometry"] == MODULE.ParameterGeometry.EUCLIDEAN_WEIGHT.value:
                self.assertEqual(group["weight_decay"], self.config.weight_decay)
            else:
                self.assertEqual(group["weight_decay"], 0.0)

    def test_dynamo_eager_fullgraph_trace_is_viable(self) -> None:
        model = MODULE.PhaseScalarHybridByteLanguageModel(self.config, document_count=5)
        compiled = torch.compile(model, backend="eager", fullgraph=True, dynamic=False)
        decoded = compiled(self.tokens, self.positions, self.documents)
        self.assertEqual(decoded.total.shape, (2, 8, 256))

    @unittest.skipUnless(
        torch.cuda.is_available() and os.environ.get("PHASE_CUDA_TESTS") == "1",
        "set PHASE_CUDA_TESTS=1 on a CUDA host to exercise Inductor",
    )
    def test_cuda_inductor_bfloat16_backward_is_viable(self) -> None:
        model = MODULE.PhaseScalarHybridByteLanguageModel(
            self.config, document_count=5
        ).cuda()
        tokens = self.tokens.cuda()
        positions = self.positions.cuda()
        documents = self.documents.cuda()
        compiled = torch.compile(
            model, fullgraph=True, dynamic=False, mode="reduce-overhead"
        )
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            decoded = compiled(tokens, positions, documents)
            loss = F.cross_entropy(
                decoded.total.flatten(0, 1), torch.randint(256, (16,), device="cuda")
            )
        loss.backward()
        self.assertTrue(bool(torch.isfinite(loss)))
        invalid_gradients = [
            name
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
            and (
                parameter.grad is None or not bool(torch.isfinite(parameter.grad).all())
            )
        ]
        self.assertEqual(invalid_gradients, [])


if __name__ == "__main__":
    unittest.main()
