"""Laws for phase-steered real attention and its typed output mixer."""

from __future__ import annotations

import math
import os
import unittest

import torch

from phase_the_first.coupled_attention import (
    AttentionPathTreatment,
    CoupledPhaseScalarAttention,
    project_oriented_real,
)
from phase_the_first.geometry import (
    HybridResidual,
    Phase,
    Scalar,
    apply_hybrid_increment,
)


class PhaseSteeredProjectionLaws(unittest.TestCase):
    def test_projection_is_payload_times_relative_phase(self) -> None:
        payload = torch.tensor((2.0, -3.0, 0.0))
        orientation = torch.tensor((0.75, -1.0, 2.0))
        frame = torch.tensor((-0.25, 0.5, -2.0))
        projected = project_oriented_real(
            payload,
            torch.cos(orientation),
            torch.sin(orientation),
            torch.cos(frame),
            torch.sin(frame),
        )
        difference = orientation - frame
        torch.testing.assert_close(
            projected.parallel,
            payload * torch.cos(difference),
        )
        torch.testing.assert_close(
            projected.transverse,
            payload * torch.sin(difference),
        )

    def test_projection_is_invariant_under_common_phase_rotation(self) -> None:
        payload = torch.tensor((1.5, -0.25, 4.0))
        orientation = torch.tensor((-2.0, 0.3, 1.1))
        frame = torch.tensor((1.5, -0.7, 0.2))
        rotation = torch.tensor(0.91)

        baseline = project_oriented_real(
            payload,
            torch.cos(orientation),
            torch.sin(orientation),
            torch.cos(frame),
            torch.sin(frame),
        )
        rotated = project_oriented_real(
            payload,
            torch.cos(orientation + rotation),
            torch.sin(orientation + rotation),
            torch.cos(frame + rotation),
            torch.sin(frame + rotation),
        )
        torch.testing.assert_close(rotated.parallel, baseline.parallel)
        torch.testing.assert_close(rotated.transverse, baseline.transverse)

    def test_quadrature_reconstructs_the_oriented_real(self) -> None:
        payload = torch.tensor((1.0, -2.0, 3.0))
        orientation = torch.tensor((-0.2, 1.0, 2.5))
        frame = torch.tensor((0.4, -1.2, 0.1))
        projected = project_oriented_real(
            payload,
            torch.cos(orientation),
            torch.sin(orientation),
            torch.cos(frame),
            torch.sin(frame),
        )
        reconstructed_real = (
            torch.cos(frame) * projected.parallel
            - torch.sin(frame) * projected.transverse
        )
        reconstructed_imaginary = (
            torch.sin(frame) * projected.parallel
            + torch.cos(frame) * projected.transverse
        )
        torch.testing.assert_close(
            reconstructed_real,
            payload * torch.cos(orientation),
        )
        torch.testing.assert_close(
            reconstructed_imaginary,
            payload * torch.sin(orientation),
        )


class CoupledPhaseScalarAttentionLaws(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(43)
        self.phase_dimensions = 8
        self.scalar_dimensions = 4
        self.heads = 2
        self.layer = CoupledPhaseScalarAttention(
            self.phase_dimensions,
            self.scalar_dimensions,
            self.heads,
        )
        self.phase_values = torch.randn(2, 6, self.phase_dimensions)
        self.scalar_values = torch.zeros(2, 6, self.scalar_dimensions)
        self.state = HybridResidual(
            Phase(self.phase_values),
            Scalar(self.scalar_values),
        )

    def test_forward_has_typed_shapes_and_finite_telemetry(self) -> None:
        result = self.layer(self.state)
        self.assertEqual(
            result.increment.phase.radians.shape,
            self.phase_values.shape,
        )
        self.assertEqual(
            result.increment.scalar.values.shape,
            self.scalar_values.shape,
        )
        self.assertTrue(bool(torch.isfinite(result.increment.phase.radians).all()))
        self.assertTrue(bool(torch.isfinite(result.increment.scalar.values).all()))
        self.assertTrue(bool(torch.isfinite(result.telemetry.phase_attention_entropy)))
        self.assertTrue(bool(torch.isfinite(result.telemetry.real_attention_entropy)))
        self.assertGreaterEqual(
            float(result.telemetry.phase_attention_entropy.detach()), 0.0
        )
        self.assertGreaterEqual(
            float(result.telemetry.real_attention_entropy.detach()), 0.0
        )
        ledger = result.telemetry.interference_ledger
        self.assertEqual(ledger.shape, (2, 6, self.heads, 6))
        self.assertTrue(bool(torch.isfinite(ledger).all()))
        self.assertTrue(bool((ledger[..., 0] >= 0.0).all()))
        self.assertTrue(bool((ledger[..., 1] >= 0.0).all()))
        self.assertTrue(bool((ledger[..., 2] >= 0.0).all()))
        self.assertTrue(bool((ledger[..., 3] >= 0.0).all()))
        self.assertTrue(bool((ledger[..., 3] <= 1.0 + 1.0e-5).all()))
        self.assertTrue(bool((ledger[..., 4] >= 0.0).all()))

    def test_zero_scalar_input_is_bootstrapped_from_phase(self) -> None:
        result = self.layer(self.state)
        self.assertGreater(
            float(result.increment.phase.radians.detach().abs().sum()), 0.0
        )
        self.assertGreater(
            float(result.increment.scalar.values.detach().abs().sum()), 0.0
        )

    def test_all_four_output_paths_receive_gradients(self) -> None:
        phase = self.phase_values.detach().clone().requires_grad_()
        scalar = self.scalar_values.detach().clone().requires_grad_()
        result = self.layer(HybridResidual(Phase(phase), Scalar(scalar)))
        loss = (
            result.increment.phase.radians.square().mean()
            + result.increment.scalar.values.square().mean()
        )
        loss.backward()

        for output_path in (
            self.layer.phase_from_phase,
            self.layer.phase_from_real,
            self.layer.scalar_from_phase,
            self.layer.scalar_from_real,
        ):
            gradient = output_path.weight.grad
            self.assertIsNotNone(gradient)
            assert gradient is not None
            self.assertTrue(bool(torch.isfinite(gradient).all()))
            self.assertGreater(float(gradient.abs().sum()), 0.0)
        self.assertIsNotNone(phase.grad)
        self.assertIsNotNone(scalar.grad)
        assert phase.grad is not None
        assert scalar.grad is not None
        self.assertGreater(float(phase.grad.abs().sum()), 0.0)
        self.assertGreater(float(scalar.grad.abs().sum()), 0.0)

    def test_exactly_canceled_payload_has_finite_ledger_gradients(self) -> None:
        with torch.no_grad():
            self.layer.oriented_real_value.weight.zero_()
        result = self.layer(self.state)
        loss = result.increment.phase.radians.square().mean()
        loss = loss + result.increment.scalar.values.square().mean()
        loss = loss + result.telemetry.interference_ledger.square().mean()
        loss.backward()
        invalid = [
            name
            for name, parameter in self.layer.named_parameters()
            if parameter.grad is not None
            and not bool(torch.isfinite(parameter.grad).all())
        ]
        self.assertEqual(invalid, [])

    def test_output_rows_can_be_removed_independently(self) -> None:
        with torch.no_grad():
            self.layer.phase_from_phase.weight.zero_()
            self.layer.phase_from_real.weight.zero_()
        phase_row_removed = self.layer(self.state).increment
        torch.testing.assert_close(
            phase_row_removed.phase.radians,
            torch.zeros_like(phase_row_removed.phase.radians),
            rtol=0,
            atol=0,
        )
        self.assertGreater(
            float(phase_row_removed.scalar.values.detach().abs().sum()), 0.0
        )

        with torch.no_grad():
            self.layer.scalar_from_phase.weight.zero_()
            self.layer.scalar_from_real.weight.zero_()
            self.layer.phase_from_phase.reset_parameters()
            self.layer.phase_from_real.reset_parameters()
        scalar_row_removed = self.layer(self.state).increment
        torch.testing.assert_close(
            scalar_row_removed.scalar.values,
            torch.zeros_like(scalar_row_removed.scalar.values),
            rtol=0,
            atol=0,
        )
        self.assertGreater(
            float(scalar_row_removed.phase.radians.detach().abs().sum()), 0.0
        )

    def test_each_path_ablation_keeps_the_other_three_paths_trainable(self) -> None:
        output_paths = {
            AttentionPathTreatment.PHASE_TO_PHASE: "phase_from_phase",
            AttentionPathTreatment.PHASE_TO_SCALAR: "scalar_from_phase",
            AttentionPathTreatment.SCALAR_TO_PHASE: "phase_from_real",
            AttentionPathTreatment.SCALAR_TO_SCALAR: "scalar_from_real",
        }
        for treatment, disabled_path in output_paths.items():
            with self.subTest(treatment=treatment.value):
                torch.manual_seed(43)
                layer = CoupledPhaseScalarAttention(
                    self.phase_dimensions,
                    self.scalar_dimensions,
                    self.heads,
                    path_treatment=treatment,
                )
                phase = self.phase_values.detach().clone().requires_grad_()
                scalar = torch.randn_like(self.scalar_values).requires_grad_()
                result = layer(HybridResidual(Phase(phase), Scalar(scalar)))
                loss = result.increment.phase.radians.square().mean()
                loss = loss + result.increment.scalar.values.square().mean()
                loss.backward()

                gradients = {
                    name: path.weight.grad
                    for name, path in (
                        ("phase_from_phase", layer.phase_from_phase),
                        ("phase_from_real", layer.phase_from_real),
                        ("scalar_from_phase", layer.scalar_from_phase),
                        ("scalar_from_real", layer.scalar_from_real),
                    )
                }
                self.assertIsNone(gradients.pop(disabled_path))
                for path_name, gradient in gradients.items():
                    self.assertIsNotNone(gradient, msg=path_name)
                    assert gradient is not None
                    self.assertTrue(bool(torch.isfinite(gradient).all()), msg=path_name)
                    self.assertGreater(float(gradient.abs().sum()), 0.0, msg=path_name)

    def test_single_path_treatments_disconnect_the_other_three_paths(self) -> None:
        treatments = {
            AttentionPathTreatment.PHASE_TO_SCALAR_ONLY: "scalar_from_phase",
            AttentionPathTreatment.SCALAR_TO_SCALAR_ONLY: "scalar_from_real",
        }
        for treatment, enabled_path in treatments.items():
            with self.subTest(treatment=treatment.value):
                layer = CoupledPhaseScalarAttention(
                    self.phase_dimensions,
                    self.scalar_dimensions,
                    self.heads,
                    path_treatment=treatment,
                )
                phase = self.phase_values.detach().clone().requires_grad_()
                scalar = torch.randn_like(self.scalar_values).requires_grad_()
                result = layer(HybridResidual(Phase(phase), Scalar(scalar)))
                loss = result.increment.phase.radians.square().mean()
                loss = loss + result.increment.scalar.values.square().mean()
                loss.backward()

                gradients = {
                    name: path.weight.grad
                    for name, path in (
                        ("phase_from_phase", layer.phase_from_phase),
                        ("phase_from_real", layer.phase_from_real),
                        ("scalar_from_phase", layer.scalar_from_phase),
                        ("scalar_from_real", layer.scalar_from_real),
                    )
                }
                enabled_gradient = gradients.pop(enabled_path)
                self.assertIsNotNone(enabled_gradient)
                assert enabled_gradient is not None
                self.assertTrue(bool(torch.isfinite(enabled_gradient).all()))
                self.assertGreater(float(enabled_gradient.abs().sum()), 0.0)
                self.assertTrue(all(gradient is None for gradient in gradients.values()))

    def test_diagonal_only_disconnects_both_cross_paths(self) -> None:
        layer = CoupledPhaseScalarAttention(
            self.phase_dimensions,
            self.scalar_dimensions,
            self.heads,
            path_treatment=AttentionPathTreatment.DIAGONAL_ONLY,
        )
        phase = self.phase_values.detach().clone().requires_grad_()
        scalar = torch.randn_like(self.scalar_values).requires_grad_()
        result = layer(HybridResidual(Phase(phase), Scalar(scalar)))
        loss = result.increment.phase.radians.square().mean()
        loss = loss + result.increment.scalar.values.square().mean()
        loss.backward()

        self.assertIsNotNone(layer.phase_from_phase.weight.grad)
        self.assertIsNotNone(layer.scalar_from_real.weight.grad)
        self.assertIsNone(layer.phase_from_real.weight.grad)
        self.assertIsNone(layer.scalar_from_phase.weight.grad)

    def test_cross_only_disconnects_both_self_paths(self) -> None:
        layer = CoupledPhaseScalarAttention(
            self.phase_dimensions,
            self.scalar_dimensions,
            self.heads,
            path_treatment=AttentionPathTreatment.CROSS_ONLY,
        )
        phase = self.phase_values.detach().clone().requires_grad_()
        scalar = torch.randn_like(self.scalar_values).requires_grad_()
        result = layer(HybridResidual(Phase(phase), Scalar(scalar)))
        loss = result.increment.phase.radians.square().mean()
        loss = loss + result.increment.scalar.values.square().mean()
        loss.backward()

        self.assertIsNone(layer.phase_from_phase.weight.grad)
        self.assertIsNone(layer.scalar_from_real.weight.grad)
        self.assertIsNotNone(layer.phase_from_real.weight.grad)
        self.assertIsNotNone(layer.scalar_from_phase.weight.grad)

    def test_dynamo_eager_fullgraph_trace_is_viable(self) -> None:
        compiled = torch.compile(
            self.layer,
            backend="eager",
            fullgraph=True,
            dynamic=False,
        )
        result = compiled(self.state)
        self.assertEqual(result.increment.phase.radians.shape, self.phase_values.shape)
        self.assertEqual(result.increment.scalar.values.shape, self.scalar_values.shape)

    def test_causal_prefix_does_not_depend_on_suffix(self) -> None:
        changed_phase = self.phase_values.clone()
        changed_scalar = self.scalar_values.clone()
        prefix_length = 3
        changed_phase[:, prefix_length:] += math.pi / 3.0
        changed_scalar[:, prefix_length:] = torch.randn_like(
            changed_scalar[:, prefix_length:]
        )
        baseline = self.layer(self.state).increment
        counterfactual = self.layer(
            HybridResidual(Phase(changed_phase), Scalar(changed_scalar))
        ).increment
        torch.testing.assert_close(
            baseline.phase.radians[:, :prefix_length],
            counterfactual.phase.radians[:, :prefix_length],
        )
        torch.testing.assert_close(
            baseline.scalar.values[:, :prefix_length],
            counterfactual.scalar.values[:, :prefix_length],
        )

    def test_invalid_head_layout_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "phase dimensions"):
            CoupledPhaseScalarAttention(7, 4, 2)
        with self.assertRaisesRegex(ValueError, "scalar dimensions"):
            CoupledPhaseScalarAttention(8, 5, 2)

    def test_one_four_and_eight_layer_residual_stacks_remain_finite(self) -> None:
        for depth in (1, 4, 8):
            with self.subTest(depth=depth):
                torch.manual_seed(100 + depth)
                layers = torch.nn.ModuleList(
                    CoupledPhaseScalarAttention(
                        self.phase_dimensions,
                        self.scalar_dimensions,
                        self.heads,
                    )
                    for _ in range(depth)
                )
                state = self.state
                for layer in layers:
                    state = apply_hybrid_increment(state, layer(state).increment)

                self.assertTrue(bool(torch.isfinite(state.phase.radians).all()))
                self.assertTrue(bool(torch.isfinite(state.scalar.values).all()))
                self.assertTrue(bool((state.phase.radians >= -math.pi).all()))
                self.assertTrue(bool((state.phase.radians < math.pi).all()))

    def test_eight_layer_stack_backpropagates_through_every_layer(self) -> None:
        torch.manual_seed(108)
        layers = torch.nn.ModuleList(
            CoupledPhaseScalarAttention(
                self.phase_dimensions,
                self.scalar_dimensions,
                self.heads,
            )
            for _ in range(8)
        )
        phase = self.phase_values.detach().clone().requires_grad_()
        scalar = self.scalar_values.detach().clone().requires_grad_()
        state = HybridResidual(Phase(phase), Scalar(scalar))
        for layer in layers:
            state = apply_hybrid_increment(state, layer(state).increment)

        phase_probe = torch.linspace(
            -0.5,
            0.5,
            self.phase_dimensions,
            dtype=state.phase.radians.dtype,
        )
        loss = (
            (torch.sin(state.phase.radians) * phase_probe).mean()
            + state.scalar.values.square().mean()
        )
        loss.backward()

        for index, layer in enumerate(layers):
            gradients = [
                parameter.grad
                for parameter in layer.parameters()
                if parameter.requires_grad
            ]
            self.assertTrue(gradients, msg=f"layer {index} has no parameters")
            self.assertTrue(
                all(gradient is not None for gradient in gradients),
                msg=f"layer {index} has disconnected parameters",
            )
            present = [gradient for gradient in gradients if gradient is not None]
            self.assertTrue(
                all(bool(torch.isfinite(gradient).all()) for gradient in present),
                msg=f"layer {index} has non-finite gradients",
            )
            self.assertGreater(
                sum(float(gradient.detach().abs().sum()) for gradient in present),
                0.0,
                msg=f"layer {index} has only zero gradients",
            )

    @unittest.skipUnless(
        torch.cuda.is_available() and os.environ.get("PHASE_CUDA_TESTS") == "1",
        "set PHASE_CUDA_TESTS=1 on a CUDA host to exercise Inductor",
    )
    def test_cuda_inductor_bfloat16_backward_is_viable(self) -> None:
        layer = CoupledPhaseScalarAttention(
            self.phase_dimensions,
            self.scalar_dimensions,
            self.heads,
        ).cuda()
        state = HybridResidual(
            Phase(self.phase_values.cuda()),
            Scalar(self.scalar_values.cuda()),
        )
        compiled = torch.compile(
            layer,
            fullgraph=True,
            dynamic=False,
            mode="reduce-overhead",
        )
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            result = compiled(state)
            loss = (
                result.increment.phase.radians.square().mean()
                + result.increment.scalar.values.square().mean()
            )
        loss.backward()
        invalid_gradients = [
            name
            for name, parameter in layer.named_parameters()
            if parameter.grad is None or not bool(torch.isfinite(parameter.grad).all())
        ]
        self.assertEqual(invalid_gradients, [])


if __name__ == "__main__":
    unittest.main()
