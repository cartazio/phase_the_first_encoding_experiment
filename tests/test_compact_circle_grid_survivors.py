from __future__ import annotations

import math

import torch
from torch import nn

from phase_the_first.circle_grid_optimizer import ErrorFeedbackGridAdamW
from phase_the_first.circle_grid_plan import (
    CircleGridRule,
    compile_circle_grid_plan,
)
from phase_the_first.compact_circle_linear import (
    CompactSineLinear,
    quantize_angles,
    wrap_angles,
)


def test_compact_linear_lift_preserves_effective_affine_map() -> None:
    torch.manual_seed(42)
    dense = nn.Linear(5, 3, bias=True)
    compact = CompactSineLinear.from_linear(
        dense,
        weight_bound=2.0,
        bias_bound=2.0,
    )
    features = torch.randn(7, 5)
    torch.testing.assert_close(compact(features), dense(features), rtol=0, atol=2e-7)
    torch.testing.assert_close(
        compact.effective_weight,
        dense.weight,
        rtol=0,
        atol=6e-8,
    )
    assert compact.effective_bias is not None
    torch.testing.assert_close(compact.effective_bias, dense.bias, rtol=0, atol=6e-8)


def test_angle_quantization_is_idempotent_and_on_declared_grid() -> None:
    angles = torch.tensor([-9.0, -math.pi, -0.1, 0.0, 1.7, 9.0])
    quantized = quantize_angles(angles, bits=8)
    torch.testing.assert_close(
        quantize_angles(quantized, bits=8),
        quantized,
        rtol=0,
        atol=0,
    )
    step = math.tau / 256
    grid_error = wrap_angles(quantized - torch.round(quantized / step) * step)
    assert float(grid_error.abs().max()) <= 8 * torch.finfo(torch.float32).eps * math.tau


def test_error_feedback_adam_keeps_learned_points_on_finite_torus() -> None:
    parameter = nn.Parameter(torch.tensor([0.11, -0.73, 2.41]))
    optimizer = ErrorFeedbackGridAdamW([parameter], bits=6, lr=0.03)
    for step_index in range(20):
        optimizer.zero_grad()
        parameter.grad = torch.tensor(
            [0.2 + step_index * 0.001, -0.17, 0.09],
            dtype=parameter.dtype,
        )
        optimizer.step()
        canonical = quantize_angles(parameter, bits=6)
        error = wrap_angles(parameter.detach() - canonical.detach())
        assert float(error.abs().max()) <= 8 * torch.finfo(torch.float32).eps * math.tau
    assert optimizer.last_statistics["scalar_count"] == parameter.numel()
    assert optimizer.last_statistics["bits"] == 6


def test_grid_plan_is_total_and_later_path_rule_wins() -> None:
    torch.manual_seed(3)
    model = nn.Sequential(
        CompactSineLinear.from_linear(nn.Linear(4, 4), weight_bound=2.0, bias_bound=2.0),
        CompactSineLinear.from_linear(nn.Linear(4, 2), weight_bound=2.0, bias_bound=2.0),
    )
    plan = compile_circle_grid_plan(
        model,
        default_bits=7,
        rules=(CircleGridRule.parse("1=10"),),
    )
    assert plan.scalar_count == sum(parameter.numel() for parameter in model.parameters())
    assert [assignment.bits for assignment in plan.assignments] == [7, 10]
    assert plan.average_bits_per_scalar > 7
    assert plan.summary()["equivalent_float32_compression"] > 3


def test_bound_policy_overrides_named_families() -> None:
    import torch
    from torch import nn

    from phase_the_first.compact_circle_linear import (
        compact_sine_modules,
        replace_linear_maps_with_compact_sine_,
    )

    torch.manual_seed(20260811)
    model = nn.Sequential(nn.Linear(6, 8), nn.Tanh(), nn.Linear(8, 4))

    def policy(path: str, role: str) -> float | None:
        if path == "0" and role == "linear_weight":
            return 2.5
        return None

    replace_linear_maps_with_compact_sine_(model, bound_policy=policy)
    bounds = [module.weight_bound for module in compact_sine_modules(model)]
    assert bounds == [2.5, 1.0]
