from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

SOURCE = (
    Path(__file__).resolve().parents[1]
    / "experiments"
    / "language_models"
    / "polar_cone_and_angle"
    / "run.py"
)


def load_experiment():
    spec = importlib.util.spec_from_file_location("polar_cone_and_angle_lm", SOURCE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def rotate_pairs(pairs: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    cosine = angle.cos()
    sine = angle.sin()
    first, second = pairs.unbind(dim=-1)
    return torch.stack(
        (first * cosine - second * sine, first * sine + second * cosine),
        dim=-1,
    )


def test_apex_chart_roundtrip_has_identity_recovery_gradient() -> None:
    polar = load_experiment()
    pairs = torch.zeros(3, 5, 2, dtype=torch.float64, requires_grad=True)
    probe = torch.randn_like(pairs)
    state = polar.PolarConeState.from_pairs(pairs, floor=1e-6)
    recovered = state.to_pairs()
    (gradient,) = torch.autograd.grad((recovered * probe).sum(), pairs)

    torch.testing.assert_close(recovered, pairs, rtol=0, atol=0)
    torch.testing.assert_close(gradient, probe, rtol=1e-12, atol=1e-12)
    phase_pairs = state.phase.to_pairs()
    torch.testing.assert_close(phase_pairs, torch.zeros_like(phase_pairs))
    torch.testing.assert_close(state.radius(), torch.zeros_like(state.scale))


def test_chart_invariants_and_nonzero_phase_lives_on_circle() -> None:
    polar = load_experiment()
    torch.manual_seed(17)
    pairs = torch.randn(4, 7, 8, 2, dtype=torch.float64)
    state = polar.PolarConeState.from_pairs(pairs, floor=1e-8)
    phase_norm = state.phase.evidence()

    assert bool((state.scale > 0).all())
    assert bool((phase_norm <= 1.0 + 1e-12).all())
    torch.testing.assert_close(
        phase_norm, torch.ones_like(phase_norm), rtol=1e-12, atol=1e-12
    )
    torch.testing.assert_close(state.to_pairs(), pairs, rtol=1e-12, atol=1e-12)


def test_rotation_is_radius_preserving_and_composes_by_angle_addition() -> None:
    polar = load_experiment()
    torch.manual_seed(19)
    pairs = torch.randn(2, 3, 11, 2, dtype=torch.float64)
    first = torch.randn(2, 3, 11, dtype=torch.float64)
    second = torch.randn(2, 3, 11, dtype=torch.float64)
    state = polar.PolarConeState.from_pairs(pairs, floor=1e-8)

    sequential = state.rotate(polar.phase_ray(first)).rotate(polar.phase_ray(second))
    combined = state.rotate(polar.phase_ray(first + second))
    torch.testing.assert_close(
        sequential.radius(), state.radius(), rtol=1e-12, atol=1e-12
    )
    torch.testing.assert_close(
        sequential.to_pairs(), combined.to_pairs(), rtol=1e-12, atol=1e-12
    )


def test_phase_ray_obeys_group_laws() -> None:
    polar = load_experiment()
    torch.manual_seed(21)
    shape = (4, 9)
    first = polar.phase_ray(torch.randn(shape, dtype=torch.float64))
    second = polar.phase_ray(torch.randn(shape, dtype=torch.float64))
    third = polar.phase_ray(torch.randn(shape, dtype=torch.float64))
    identity = polar.PhaseRay.identity_like(first.cosine)

    torch.testing.assert_close(first.compose(identity).to_pairs(), first.to_pairs())
    torch.testing.assert_close(identity.compose(first).to_pairs(), first.to_pairs())
    torch.testing.assert_close(
        first.compose(first.inverse()).to_pairs(), identity.to_pairs()
    )
    torch.testing.assert_close(
        first.compose(second).compose(third).to_pairs(),
        first.compose(second.compose(third)).to_pairs(),
        rtol=1e-12,
        atol=1e-12,
    )
    torch.testing.assert_close(
        second.relative_to(first).to_pairs(),
        first.inverse().compose(second).to_pairs(),
    )


def test_addition_matches_head_to_tail_vector_sum() -> None:
    polar = load_experiment()
    torch.manual_seed(23)
    left_pairs = torch.randn(5, 13, 2, dtype=torch.float64)
    right_pairs = torch.randn(5, 13, 2, dtype=torch.float64)
    left = polar.PolarConeState.from_pairs(left_pairs, floor=1e-8)
    right = polar.PolarConeState.from_pairs(right_pairs, floor=1e-8)
    result = left.add(right)

    torch.testing.assert_close(
        result.to_pairs(), left_pairs + right_pairs, rtol=1e-12, atol=1e-12
    )
    source = SOURCE.read_text(encoding="utf-8")
    ray_backend = source[
        source.index("class PhaseRay") : source.index("class PhaseAngle")
    ]
    for forbidden in ("torch.atan", "torch.acos", "torch.asin", "torch.angle"):
        assert forbidden not in ray_backend


def test_complex_linear_is_globally_rotation_equivariant() -> None:
    polar = load_experiment()
    torch.manual_seed(29)
    layer = polar.PolarLinear(8, 6, bias=False, floor=1e-8).double()
    pairs = torch.randn(2, 5, 8, 2, dtype=torch.float64)
    angle = torch.tensor(0.731, dtype=torch.float64)
    rotation = polar.phase_ray(angle)

    left = layer(
        polar.PolarConeState.from_pairs(rotate_pairs(pairs, angle), floor=1e-8)
    )
    right = layer(polar.PolarConeState.from_pairs(pairs, floor=1e-8)).rotate(rotation)
    torch.testing.assert_close(
        left.to_pairs(), right.to_pairs(), rtol=1e-10, atol=1e-10
    )


def test_block_gemm_matches_explicit_complex_linear_formula() -> None:
    polar = load_experiment()
    torch.manual_seed(29)
    layer = polar.PolarLinear(7, 5, bias=True, floor=1e-8).double()
    pairs = torch.randn(2, 3, 7, 2, dtype=torch.float64, requires_grad=True)
    state = polar.PolarConeState.from_pairs(pairs, floor=1e-8)
    actual = layer(state).to_pairs()

    input_cosine, input_sine = pairs.unbind(dim=-1)
    weight_cosine, weight_sine = layer.weight.unbind(dim=-1)
    assert layer.bias is not None
    expected_cosine = torch.nn.functional.linear(
        input_cosine, weight_cosine, layer.bias[:, 0]
    ) - torch.nn.functional.linear(input_sine, weight_sine)
    expected_sine = torch.nn.functional.linear(
        input_cosine, weight_sine, layer.bias[:, 1]
    ) + torch.nn.functional.linear(input_sine, weight_cosine)
    expected = torch.stack((expected_cosine, expected_sine), dim=-1)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)

    probe = torch.randn_like(actual)
    actual_gradient = torch.autograd.grad(
        (actual * probe).sum(), pairs, retain_graph=True
    )[0]
    expected_gradient = torch.autograd.grad((expected * probe).sum(), pairs)[0]
    torch.testing.assert_close(
        actual_gradient, expected_gradient, rtol=1e-12, atol=1e-12
    )


def test_phase_evidence_is_inert_at_apex_and_recovers_by_addition() -> None:
    polar = load_experiment()
    zero_pairs = torch.zeros(3, 2, dtype=torch.float64)
    source_angle = torch.tensor((0.2, 0.4, 0.6), dtype=torch.float64)
    source_pairs = torch.stack((source_angle.cos(), source_angle.sin()), dim=-1)
    zero = polar.PolarConeState.from_pairs(zero_pairs, floor=1e-4)
    source = polar.PolarConeState.from_pairs(source_pairs, floor=1e-4)

    torch.testing.assert_close(
        zero.phase_evidence(), torch.zeros(3, dtype=torch.float64)
    )
    recovered = zero.add(source)
    assert bool((recovered.radius() > 0).all())
    assert bool((recovered.phase_evidence() > 0).all())


def test_phase_nonlinearity_couples_radius_and_phase_without_trig() -> None:
    polar = load_experiment()
    torch.manual_seed(30)
    activation = polar.PolarRadialPhaseActivation(6, floor=1e-8).double()
    pairs = (torch.randn(2, 4, 6, 2, dtype=torch.float64) + 0.3).requires_grad_()
    state = polar.PolarConeState.from_pairs(pairs, floor=1e-8)
    output = activation(state)
    objective = output.radius().sum() + output.phase.sine_evidence.sum()
    (gradient,) = torch.autograd.grad(objective, pairs)
    assert torch.isfinite(gradient).all()
    assert bool((gradient[..., 0] != 0).any())
    assert bool((gradient[..., 1] != 0).any())

    source = SOURCE.read_text(encoding="utf-8")
    activation_source = source[
        source.index("class PolarRadialPhaseActivation") : source.index(
            "class PolarMLP"
        )
    ]
    for forbidden in (".sin(", ".cos(", "atan", "acos", "asin"):
        assert forbidden not in activation_source


def test_polar_model_has_finite_forward_backward() -> None:
    polar = load_experiment()
    torch.manual_seed(31)
    config = polar.Config(
        arm="polar_native",
        steps=1,
        batch_size=2,
        sequence_length=8,
        layers=2,
        model_width=32,
        heads=4,
        mlp_ratio=2,
        compile_model=False,
        dtype="float32",
    )
    model = polar.make_language_model(config, document_count=5)
    assert isinstance(model, polar.PolarNativeByteLanguageModel)
    tokens = torch.randint(256, (2, 8))
    positions = torch.arange(8).expand(2, -1)
    documents = torch.tensor((0, 1))
    logits = model(tokens, positions, documents)
    assert logits.shape == (2, 8, 256)
    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), tokens.flatten())
    loss.backward()
    assert torch.isfinite(logits).all()
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )


def test_exported_recurrent_graph_has_no_trig_or_inverse_trig() -> None:
    polar = load_experiment()
    torch.manual_seed(37)
    config = polar.Config(
        arm="polar_native",
        sequence_length=8,
        layers=1,
        model_width=32,
        heads=4,
        mlp_ratio=2,
        compile_model=False,
        dtype="float32",
    )
    model = polar.make_language_model(config, document_count=5).eval()
    tokens = torch.randint(256, (2, 8))
    positions = torch.arange(8).expand(2, -1)
    documents = torch.tensor((0, 1))
    exported = torch.export.export(model, (tokens, positions, documents))
    targets = "\n".join(str(node.target) for node in exported.graph_module.graph.nodes)
    for forbidden in ("sin.", "cos.", "atan", "acos", "asin", "angle"):
        assert forbidden not in targets


def test_scalar_phase_angle_state_roundtrips_and_adds_vectors() -> None:
    polar = load_experiment()
    torch.manual_seed(41)
    radius = torch.rand(3, 5, 7, dtype=torch.float64)
    angle = torch.randn(3, 5, 7, dtype=torch.float64)
    state = polar.PolarAngleState(radius, polar.PhaseAngle(angle), 1e-8)
    pairs = state.to_pairs()
    recovered = polar.PolarAngleState.from_pairs(pairs, floor=1e-8)
    torch.testing.assert_close(recovered.to_pairs(), pairs, rtol=1e-12, atol=1e-12)

    other_pairs = torch.randn_like(pairs)
    other = polar.PolarAngleState.from_pairs(other_pairs, floor=1e-8)
    torch.testing.assert_close(
        state.add(other).to_pairs(),
        pairs + other_pairs,
        rtol=1e-12,
        atol=1e-12,
    )


def test_scalar_phase_angle_model_has_finite_forward_backward() -> None:
    polar = load_experiment()
    torch.manual_seed(43)
    config = polar.Config(
        arm="polar_angle",
        sequence_length=8,
        layers=2,
        model_width=32,
        heads=4,
        mlp_ratio=2,
        compile_model=False,
        dtype="float32",
    )
    model = polar.make_language_model(config, document_count=5)
    assert isinstance(model, polar.PolarAngleByteLanguageModel)
    tokens = torch.randint(256, (2, 8))
    positions = torch.arange(8).expand(2, -1)
    documents = torch.tensor((0, 1))
    logits = model(tokens, positions, documents)
    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), tokens.flatten())
    loss.backward()
    assert torch.isfinite(logits).all()
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )


if __name__ == "__main__":
    tests = [
        value for name, value in sorted(globals().items()) if name.startswith("test_")
    ]
    for test in tests:
        test()
    print(f"{len(tests)} polar-native laws passed")
