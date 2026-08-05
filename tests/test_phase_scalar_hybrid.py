"""Focused laws for the fresh amplitude-free phase/scalar experiment."""

from __future__ import annotations

import math
import os
import unittest
from dataclasses import replace
from typing import cast

import torch
import torch.nn.functional as F

from phase_the_first import geometry, packing
from phase_the_first import phase_scalar_hybrid as MODULE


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
        distance = geometry.chordal_distance_matrix(codebook)
        distance.fill_diagonal_(float("inf"))
        self.assertGreater(float(distance.min()), 0.0)
        second = packing.gauge_hemisphere_maximin_codebook(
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
        chosen = packing.greedy_farthest_code(candidates, code_count=3, first=0)
        expected = candidates[torch.tensor((0, 2, 1))]
        torch.testing.assert_close(chosen, expected, rtol=0, atol=0)

    def test_impractical_hemisphere_margin_fails_boundedly(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "rejected too many candidates"):
            packing.gauge_hemisphere_maximin_codebook(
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

    def test_layout_is_head_compatible_and_nearest_two_phase_per_scalar(self) -> None:
        smoke = geometry.derive_layout(self.config)
        default = geometry.derive_layout(MODULE.Config())
        self.assertEqual(
            (smoke.phase_dimensions, smoke.scalar_dimensions),
            (32, 16),
        )
        self.assertEqual(
            (default.phase_dimensions, default.scalar_dimensions),
            (168, 88),
        )
        for config, layout in ((self.config, smoke), (MODULE.Config(), default)):
            self.assertEqual(
                layout.phase_dimensions + layout.scalar_dimensions,
                config.model_width,
            )
            self.assertEqual(layout.phase_dimensions % config.heads, 0)
            self.assertEqual(layout.scalar_dimensions % config.heads, 0)
            phase_per_head = layout.phase_dimensions // config.heads
            scalar_per_head = layout.scalar_dimensions // config.heads
            self.assertLessEqual(abs(phase_per_head - 2 * scalar_per_head), 1)

    def test_wild_initialization_is_full_circle_fan_aware_and_finite(self) -> None:
        wild_config = replace(
            self.config,
            initialization=MODULE.InitializationFlavor.WILD.value,
        )
        torch.manual_seed(19)
        model = MODULE.PhaseScalarHybridByteLanguageModel(wild_config, document_count=5)
        prototypes = model.decoder.phase_prototypes.detach()
        resultant = torch.hypot(
            prototypes.sin().mean(),
            prototypes.cos().mean(),
        )
        self.assertLess(float(resultant), 0.05)
        self.assertLess(float(prototypes.min()), -3.0)
        self.assertGreater(float(prototypes.max()), 3.0)
        self.assertGreater(
            float(model.decoder.scalar_output.weight.detach().std()), 0.1
        )

        decoded = model(self.tokens, self.positions, self.documents)
        loss = F.cross_entropy(
            decoded.total.flatten(0, 1),
            torch.randint(256, (self.tokens.numel(),)),
        )
        loss.backward()
        self.assertTrue(bool(torch.isfinite(loss)))
        self.assertTrue(
            all(
                parameter.grad is not None
                and bool(torch.isfinite(parameter.grad).all())
                for parameter in model.parameters()
            )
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

    def test_each_block_preserves_phase_modulus_and_principal_branch(self) -> None:
        model = MODULE.PhaseScalarHybridByteLanguageModel(self.config, document_count=5)
        state = model.embed(self.tokens, self.positions, self.documents)
        for block_module in model.blocks:
            block = cast(MODULE.PhaseScalarBlock, block_module)
            state, _ = block(state)
            radians = state.phase.radians
            self.assertGreaterEqual(float(radians.detach().min()), -math.pi)
            self.assertLess(float(radians.detach().max()), math.pi)
            observation = geometry.observe_phase(state.phase)
            modulus_squared = observation.sine.square() + observation.cosine.square()
            torch.testing.assert_close(
                modulus_squared,
                torch.ones_like(modulus_squared),
                rtol=1.0e-6,
                atol=1.0e-6,
            )

    def test_phase_and_scalar_streams_have_bidirectional_gradients(self) -> None:
        model = MODULE.PhaseScalarHybridByteLanguageModel(self.config, document_count=5)
        embedded = model.embed(self.tokens, self.positions, self.documents)
        block = cast(MODULE.PhaseScalarBlock, model.blocks[0])

        phase_values = embedded.phase.radians.detach().clone().requires_grad_()
        phase_state = geometry.HybridResidual(
            geometry.Phase(phase_values),
            geometry.Scalar(torch.zeros_like(embedded.scalar.values)),
        )
        phase_output, _ = block(phase_state)
        phase_to_scalar = torch.autograd.grad(
            phase_output.scalar.values.square().mean(), phase_values
        )[0]
        self.assertTrue(bool(torch.isfinite(phase_to_scalar).all()))
        self.assertGreater(float(phase_to_scalar.abs().sum()), 0.0)

        scalar_values = torch.randn_like(embedded.scalar.values).requires_grad_()
        scalar_state = geometry.HybridResidual(
            embedded.phase,
            geometry.Scalar(scalar_values),
        )
        scalar_output, _ = block(scalar_state)
        scalar_to_phase = torch.autograd.grad(
            torch.sin(scalar_output.phase.radians).square().mean(), scalar_values
        )[0]
        self.assertTrue(bool(torch.isfinite(scalar_to_phase).all()))
        self.assertGreater(float(scalar_to_phase.abs().sum()), 0.0)

    def test_complete_model_is_causal_and_phase_steps_are_bounded(self) -> None:
        model = MODULE.PhaseScalarHybridByteLanguageModel(self.config, document_count=5)
        changed = self.tokens.clone()
        prefix_length = 4
        changed[:, prefix_length:] = torch.remainder(
            changed[:, prefix_length:] + 1, 256
        )
        baseline = model(self.tokens, self.positions, self.documents)
        counterfactual = model(changed, self.positions, self.documents)
        for baseline_logits, counterfactual_logits in zip(
            baseline,
            counterfactual,
            strict=True,
        ):
            torch.testing.assert_close(
                baseline_logits[:, :prefix_length],
                counterfactual_logits[:, :prefix_length],
                rtol=1.0e-6,
                atol=1.0e-6,
            )

        state = model.embed(self.tokens, self.positions, self.documents)
        block = cast(MODULE.PhaseScalarBlock, model.blocks[0])
        observation = geometry.observe_phase(state.phase)
        attention = block.phase_attention(state.phase, observation)
        self.assertLessEqual(
            float(attention.increment.radians.detach().abs().max()),
            self.config.phase_attention_max_step + 1.0e-6,
        )
        normalized_scalar = geometry.Scalar(block.scalar_mlp_norm(state.scalar.values))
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
        assignment: dict[int, tuple[str, float]] = {}
        for group in groups:
            geometry_name = cast(str, group["geometry"])
            weight_decay = cast(float, group["weight_decay"])
            parameters = cast(list[torch.nn.Parameter], group["params"])
            for parameter in parameters:
                self.assertNotIn(id(parameter), assignment)
                assignment[id(parameter)] = (geometry_name, weight_decay)
            if group["geometry"] == MODULE.ParameterGeometry.EUCLIDEAN_WEIGHT.value:
                self.assertEqual(group["weight_decay"], self.config.weight_decay)
            else:
                self.assertEqual(group["weight_decay"], 0.0)
        self.assertEqual(
            set(assignment),
            {id(parameter) for parameter in self.model.parameters()},
        )
        for item in classified:
            geometry_name, weight_decay = assignment[id(item.parameter)]
            self.assertEqual(geometry_name, item.geometry.value)
            expected_decay = (
                self.config.weight_decay
                if item.geometry is MODULE.ParameterGeometry.EUCLIDEAN_WEIGHT
                else 0.0
            )
            self.assertEqual(weight_decay, expected_decay)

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
