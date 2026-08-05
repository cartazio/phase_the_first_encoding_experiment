# pyright: strict

"""Executable prototype for a coherent H-step provenance forecast.

The probability space is a sum of three disjoint path families:

1. exact no-boundary continuation;
2. one or more line crossings within the current paragraph;
3. one or more paragraph crossings.

Every crossing count is bounded by H. Boundary byte offsets and target-local
line ordinals are bounded by H-1. The posterior is projected back into the
absolute tied provenance codebooks used by the input representation.

Author: Carter Schonwald

Provenance: semantic-path continuation of
``experiments/phase_token_transformer/hierarchical_residual_forecaster_v1_20260804T2108NYC_8c5ef503f0b3.py``
at Git commit ``9292bed6e8af0cbbd3ea044cf0f59d1d200e6ffe``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import cast
from zoneinfo import ZoneInfo

import torch
from torch import Tensor, nn
from torch.nn import functional as F

AUTHOR = "Carter Schonwald"
PROTOTYPE_VERSION = 1
DEFAULT_HORIZON = 8
PARAGRAPH_MODULI: tuple[int, int] = (97, 101)
LINE_MODULUS = 127
BYTE_MODULUS = 127

CONTINUATION_BRANCH = 0
LINE_BOUNDARY_BRANCH = 1
PARAGRAPH_BOUNDARY_BRANCH = 2
BRANCHES = 3


def seed_torch(seed: int) -> None:
    """Narrow an imprecisely typed PyTorch API at the effect boundary."""
    manual_seed = cast(Callable[[int], torch.Generator], torch.manual_seed)  # pyright: ignore[reportUnknownMemberType]
    _ = manual_seed(seed)


def unit_ball_contraction(value: Tensor) -> Tensor:
    """Preserve complex phase while mapping every finite radius below one."""
    squared_radius = value.abs().square().sum(dim=-1, keepdim=True)
    return value / (1.0 + squared_radius).sqrt()


def paired_real_to_complex(value: Tensor) -> Tensor:
    if value.shape[-1] % 2 != 0:
        raise ValueError("paired-real width must be even")
    return torch.view_as_complex(value.reshape(*value.shape[:-1], -1, 2).contiguous())


def cyclic_codebook(
    classes: int,
    complex_lanes: int,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    if classes <= 1:
        raise ValueError("cyclic codebook requires at least two classes")
    if complex_lanes <= 0:
        raise ValueError("cyclic codebook requires at least one complex lane")
    values = torch.arange(classes, device=device, dtype=dtype)[:, None]
    harmonics = torch.arange(
        1,
        complex_lanes + 1,
        device=device,
        dtype=dtype,
    )[None, :]
    angles = 2.0 * math.pi * values * harmonics / classes
    return torch.polar(torch.ones_like(angles), angles) / math.sqrt(complex_lanes)


@dataclass(frozen=True, slots=True)
class SourceProvenance:
    values: Tensor

    def __post_init__(self) -> None:
        if self.values.shape[-1] != 3:
            raise ValueError("source provenance requires paragraph/line/byte")
        if self.values.dtype != torch.long:
            raise TypeError("prototype provenance values must be torch.long")
        if bool(self.values.lt(0).any()):
            raise ValueError("source provenance values must be nonnegative")

    @property
    def paragraph(self) -> Tensor:
        return self.values[..., 0]

    @property
    def line_within_paragraph(self) -> Tensor:
        return self.values[..., 1]

    @property
    def byte_within_line(self) -> Tensor:
        return self.values[..., 2]


@dataclass(frozen=True, slots=True)
class ResidualTransitionTarget:
    branch: Tensor
    line_crossing_index: Tensor
    paragraph_crossing_index: Tensor
    paragraph_target_line: Tensor
    boundary_target_byte: Tensor

    def __post_init__(self) -> None:
        shape = self.branch.shape
        tensors = (
            self.line_crossing_index,
            self.paragraph_crossing_index,
            self.paragraph_target_line,
            self.boundary_target_byte,
        )
        if any(value.shape != shape for value in tensors):
            raise ValueError("residual transition target shape mismatch")
        if any(value.dtype != torch.long for value in (self.branch, *tensors)):
            raise TypeError("residual transition targets must be torch.long")
        if bool(self.branch.lt(0).logical_or(self.branch.ge(BRANCHES)).any()):
            raise ValueError("residual transition branch is outside the sum type")
        line_branch = self.branch.eq(LINE_BOUNDARY_BRANCH)
        paragraph_branch = self.branch.eq(PARAGRAPH_BOUNDARY_BRANCH)
        boundary_branch = line_branch | paragraph_branch
        inactive_values = (
            (~line_branch, self.line_crossing_index),
            (~paragraph_branch, self.paragraph_crossing_index),
            (~paragraph_branch, self.paragraph_target_line),
            (~boundary_branch, self.boundary_target_byte),
        )
        if any(
            bool(mask.logical_and(value.ne(0)).any()) for mask, value in inactive_values
        ):
            raise ValueError("inactive residual transition fields must be zero")

    def validate(self, horizon: int) -> None:
        if horizon <= 0:
            raise ValueError("forecast horizon must be positive")
        for value in (
            self.line_crossing_index,
            self.paragraph_crossing_index,
            self.paragraph_target_line,
            self.boundary_target_byte,
        ):
            if bool(value.lt(0).logical_or(value.ge(horizon)).any()):
                raise ValueError("residual transition index is outside [0, H)")


def encode_residual_transition(
    source: SourceProvenance,
    target: SourceProvenance,
    horizon: int,
) -> ResidualTransitionTarget:
    if horizon <= 0:
        raise ValueError("forecast horizon must be positive")
    if source.values.shape != target.values.shape:
        raise ValueError("source/target provenance shape mismatch")
    paragraph_delta = target.paragraph - source.paragraph
    same_paragraph = paragraph_delta.eq(0)
    line_delta = target.line_within_paragraph - source.line_within_paragraph
    same_line = same_paragraph & line_delta.eq(0)
    continuation = same_line & target.byte_within_line.eq(
        source.byte_within_line + horizon
    )
    line_boundary = same_paragraph & line_delta.gt(0)
    paragraph_boundary = paragraph_delta.gt(0)
    covered = continuation | line_boundary | paragraph_boundary
    if not bool(covered.all()):
        raise ValueError("target is not a forward H-step provenance transition")
    if bool(line_boundary.logical_and(line_delta.gt(horizon)).any()):
        raise ValueError("same-paragraph line crossing exceeds horizon")
    if bool(paragraph_boundary.logical_and(paragraph_delta.gt(horizon)).any()):
        raise ValueError("paragraph crossing exceeds horizon")
    boundary = line_boundary | paragraph_boundary
    if bool(boundary.logical_and(target.byte_within_line.ge(horizon)).any()):
        raise ValueError("boundary target byte is outside [0, H)")
    if bool(
        paragraph_boundary.logical_and(target.line_within_paragraph.ge(horizon)).any()
    ):
        raise ValueError("paragraph target line is outside [0, H)")
    branch = torch.full_like(source.paragraph, CONTINUATION_BRANCH)
    branch = torch.where(
        line_boundary,
        torch.full_like(branch, LINE_BOUNDARY_BRANCH),
        branch,
    )
    branch = torch.where(
        paragraph_boundary,
        torch.full_like(branch, PARAGRAPH_BOUNDARY_BRANCH),
        branch,
    )
    zero = torch.zeros_like(branch)
    return ResidualTransitionTarget(
        branch,
        torch.where(line_boundary, line_delta - 1, zero),
        torch.where(paragraph_boundary, paragraph_delta - 1, zero),
        torch.where(
            paragraph_boundary,
            target.line_within_paragraph,
            zero,
        ),
        torch.where(boundary, target.byte_within_line, zero),
    )


@dataclass(frozen=True, slots=True)
class HierarchicalResidualForecast:
    branch_logits: Tensor
    line_crossing_logits: Tensor
    paragraph_crossing_logits: Tensor
    paragraph_target_line_logits: Tensor
    line_target_byte_logits: Tensor
    paragraph_target_byte_logits: Tensor

    def tensors(self) -> tuple[Tensor, ...]:
        return (
            self.branch_logits,
            self.line_crossing_logits,
            self.paragraph_crossing_logits,
            self.paragraph_target_line_logits,
            self.line_target_byte_logits,
            self.paragraph_target_byte_logits,
        )

    def validate(self, horizon: int) -> None:
        prefix = self.branch_logits.shape[:-1]
        if self.branch_logits.shape[-1] != BRANCHES:
            raise ValueError("forecast branch arity changed")
        for name, value in (
            ("line crossing", self.line_crossing_logits),
            ("paragraph crossing", self.paragraph_crossing_logits),
            ("paragraph target line", self.paragraph_target_line_logits),
            ("line target byte", self.line_target_byte_logits),
            ("paragraph target byte", self.paragraph_target_byte_logits),
        ):
            if value.shape != (*prefix, horizon):
                raise ValueError(f"{name} logits have the wrong shape")


@dataclass(frozen=True, slots=True)
class ResidualForecastLoss:
    joint_nats: Tensor
    branch_nats: Tensor
    line_branch_nats: Tensor
    paragraph_branch_nats: Tensor


def categorical_nats(logits: Tensor, target: Tensor) -> Tensor:
    return F.cross_entropy(
        logits.flatten(0, -2),
        target.flatten(),
        reduction="none",
    ).reshape(target.shape)


def residual_forecast_loss(
    forecast: HierarchicalResidualForecast,
    target: ResidualTransitionTarget,
    horizon: int,
) -> ResidualForecastLoss:
    forecast.validate(horizon)
    target.validate(horizon)
    if target.branch.shape != forecast.branch_logits.shape[:-1]:
        raise ValueError("forecast/target shape mismatch")
    branch_nats_per_token = categorical_nats(
        forecast.branch_logits,
        target.branch,
    )
    line_mask = target.branch.eq(LINE_BOUNDARY_BRANCH)
    paragraph_mask = target.branch.eq(PARAGRAPH_BOUNDARY_BRANCH)
    line_nats_per_token = categorical_nats(
        forecast.line_crossing_logits,
        target.line_crossing_index,
    ) + categorical_nats(
        forecast.line_target_byte_logits,
        target.boundary_target_byte,
    )
    paragraph_nats_per_token = (
        categorical_nats(
            forecast.paragraph_crossing_logits,
            target.paragraph_crossing_index,
        )
        + categorical_nats(
            forecast.paragraph_target_line_logits,
            target.paragraph_target_line,
        )
        + categorical_nats(
            forecast.paragraph_target_byte_logits,
            target.boundary_target_byte,
        )
    )
    joint = (
        branch_nats_per_token
        + line_mask.to(branch_nats_per_token.dtype) * line_nats_per_token
        + paragraph_mask.to(branch_nats_per_token.dtype) * paragraph_nats_per_token
    )

    def masked_mean(values: Tensor, mask: Tensor) -> Tensor:
        count = mask.sum()
        if int(count) == 0:
            return values.new_zeros(())
        return values.masked_select(mask).mean()

    return ResidualForecastLoss(
        joint.mean(),
        branch_nats_per_token.mean(),
        masked_mean(line_nats_per_token, line_mask),
        masked_mean(paragraph_nats_per_token, paragraph_mask),
    )


@dataclass(frozen=True, slots=True)
class AbsoluteProvenanceMarginals:
    paragraph_97: Tensor
    paragraph_101: Tensor
    line: Tensor
    byte: Tensor

    def tensors(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        return (
            self.paragraph_97,
            self.paragraph_101,
            self.line,
            self.byte,
        )


@dataclass(frozen=True, slots=True)
class AbsoluteProvenanceMoments:
    paragraph_97: Tensor
    paragraph_101: Tensor
    line: Tensor
    byte: Tensor

    def tensors(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        return (
            self.paragraph_97,
            self.paragraph_101,
            self.line,
            self.byte,
        )


def scatter_probabilities(
    indices: Tensor,
    probabilities: Tensor,
    classes: int,
) -> Tensor:
    if indices.shape != probabilities.shape:
        raise ValueError("scatter index/probability shape mismatch")
    result = probabilities.new_zeros(*probabilities.shape[:-1], classes)
    return result.scatter_add(-1, indices, probabilities)


def absolute_provenance_marginals(
    forecast: HierarchicalResidualForecast,
    source: SourceProvenance,
    horizon: int,
) -> AbsoluteProvenanceMarginals:
    forecast.validate(horizon)
    prefix = forecast.branch_logits.shape[:-1]
    if source.values.shape[:-1] != prefix:
        raise ValueError("forecast/source shape mismatch")
    branch = forecast.branch_logits.softmax(dim=-1)
    line_crossing = forecast.line_crossing_logits.softmax(dim=-1)
    paragraph_crossing = forecast.paragraph_crossing_logits.softmax(dim=-1)
    paragraph_target_line = forecast.paragraph_target_line_logits.softmax(dim=-1)
    line_target_byte = forecast.line_target_byte_logits.softmax(dim=-1)
    paragraph_target_byte = forecast.paragraph_target_byte_logits.softmax(dim=-1)
    residual_values = torch.arange(
        1,
        horizon + 1,
        device=branch.device,
        dtype=torch.long,
    )
    local_values = torch.arange(
        horizon,
        device=branch.device,
        dtype=torch.long,
    )
    keep_paragraph_probability = (
        branch[..., CONTINUATION_BRANCH] + branch[..., LINE_BOUNDARY_BRANCH]
    )[..., None]
    paragraph_branch_probability = branch[..., PARAGRAPH_BOUNDARY_BRANCH][..., None]

    def paragraph_marginal(modulus: int) -> Tensor:
        keep = scatter_probabilities(
            source.paragraph.remainder(modulus)[..., None],
            keep_paragraph_probability,
            modulus,
        )
        changed_indices = (source.paragraph[..., None] + residual_values).remainder(
            modulus
        )
        changed = scatter_probabilities(
            changed_indices,
            paragraph_branch_probability * paragraph_crossing,
            modulus,
        )
        return keep + changed

    continuation_line = scatter_probabilities(
        source.line_within_paragraph.remainder(LINE_MODULUS)[..., None],
        branch[..., CONTINUATION_BRANCH, None],
        LINE_MODULUS,
    )
    line_branch_indices = (
        source.line_within_paragraph[..., None] + residual_values
    ).remainder(LINE_MODULUS)
    line_branch = scatter_probabilities(
        line_branch_indices,
        branch[..., LINE_BOUNDARY_BRANCH, None] * line_crossing,
        LINE_MODULUS,
    )
    paragraph_line = scatter_probabilities(
        local_values.expand(*prefix, horizon),
        paragraph_branch_probability * paragraph_target_line,
        LINE_MODULUS,
    )

    continuation_byte = scatter_probabilities(
        (source.byte_within_line + horizon).remainder(BYTE_MODULUS)[..., None],
        branch[..., CONTINUATION_BRANCH, None],
        BYTE_MODULUS,
    )
    line_byte = scatter_probabilities(
        local_values.expand(*prefix, horizon),
        branch[..., LINE_BOUNDARY_BRANCH, None] * line_target_byte,
        BYTE_MODULUS,
    )
    paragraph_byte = scatter_probabilities(
        local_values.expand(*prefix, horizon),
        paragraph_branch_probability * paragraph_target_byte,
        BYTE_MODULUS,
    )
    return AbsoluteProvenanceMarginals(
        paragraph_marginal(PARAGRAPH_MODULI[0]),
        paragraph_marginal(PARAGRAPH_MODULI[1]),
        continuation_line + line_branch + paragraph_line,
        continuation_byte + line_byte + paragraph_byte,
    )


def absolute_provenance_moments(
    marginals: AbsoluteProvenanceMarginals,
    codebooks: tuple[Tensor, Tensor, Tensor, Tensor],
) -> AbsoluteProvenanceMoments:
    values: list[Tensor] = []
    for probabilities, codebook in zip(
        marginals.tensors(),
        codebooks,
        strict=True,
    ):
        if probabilities.shape[-1] != codebook.shape[0]:
            raise ValueError("absolute marginal/codebook class mismatch")
        values.append(probabilities.to(codebook.dtype) @ codebook)
    return AbsoluteProvenanceMoments(*values)


def most_likely_transition(
    forecast: HierarchicalResidualForecast,
    horizon: int,
) -> ResidualTransitionTarget:
    forecast.validate(horizon)
    branch_log_probabilities = forecast.branch_logits.log_softmax(dim=-1)
    line_crossing_log_probabilities = forecast.line_crossing_logits.log_softmax(dim=-1)
    paragraph_crossing_log_probabilities = (
        forecast.paragraph_crossing_logits.log_softmax(dim=-1)
    )
    paragraph_target_line_log_probabilities = (
        forecast.paragraph_target_line_logits.log_softmax(dim=-1)
    )
    line_target_byte_log_probabilities = forecast.line_target_byte_logits.log_softmax(
        dim=-1
    )
    paragraph_target_byte_log_probabilities = (
        forecast.paragraph_target_byte_logits.log_softmax(dim=-1)
    )
    line_crossing_value, line_crossing_index = line_crossing_log_probabilities.max(
        dim=-1
    )
    paragraph_crossing_value, paragraph_crossing_index = (
        paragraph_crossing_log_probabilities.max(dim=-1)
    )
    paragraph_target_line_value, paragraph_target_line = (
        paragraph_target_line_log_probabilities.max(dim=-1)
    )
    line_target_byte_value, line_target_byte = line_target_byte_log_probabilities.max(
        dim=-1
    )
    paragraph_target_byte_value, paragraph_target_byte = (
        paragraph_target_byte_log_probabilities.max(dim=-1)
    )
    path_log_probabilities = torch.stack(
        (
            branch_log_probabilities[..., CONTINUATION_BRANCH],
            branch_log_probabilities[..., LINE_BOUNDARY_BRANCH]
            + line_crossing_value
            + line_target_byte_value,
            branch_log_probabilities[..., PARAGRAPH_BOUNDARY_BRANCH]
            + paragraph_crossing_value
            + paragraph_target_line_value
            + paragraph_target_byte_value,
        ),
        dim=-1,
    )
    branch = path_log_probabilities.argmax(dim=-1)
    zero = torch.zeros_like(branch)
    return ResidualTransitionTarget(
        branch,
        torch.where(branch.eq(LINE_BOUNDARY_BRANCH), line_crossing_index, zero),
        torch.where(
            branch.eq(PARAGRAPH_BOUNDARY_BRANCH),
            paragraph_crossing_index,
            zero,
        ),
        torch.where(
            branch.eq(PARAGRAPH_BOUNDARY_BRANCH),
            paragraph_target_line,
            zero,
        ),
        torch.where(
            branch.eq(LINE_BOUNDARY_BRANCH),
            line_target_byte,
            torch.where(
                branch.eq(PARAGRAPH_BOUNDARY_BRANCH),
                paragraph_target_byte,
                zero,
            ),
        ),
    )


def decode_residual_transition(
    source: SourceProvenance,
    transition: ResidualTransitionTarget,
    horizon: int,
) -> SourceProvenance:
    transition.validate(horizon)
    if source.paragraph.shape != transition.branch.shape:
        raise ValueError("source/transition shape mismatch")
    line_boundary = transition.branch.eq(LINE_BOUNDARY_BRANCH)
    paragraph_boundary = transition.branch.eq(PARAGRAPH_BOUNDARY_BRANCH)
    paragraph = torch.where(
        paragraph_boundary,
        source.paragraph + transition.paragraph_crossing_index + 1,
        source.paragraph,
    )
    line = torch.where(
        paragraph_boundary,
        transition.paragraph_target_line,
        torch.where(
            line_boundary,
            source.line_within_paragraph + transition.line_crossing_index + 1,
            source.line_within_paragraph,
        ),
    )
    byte = torch.where(
        line_boundary | paragraph_boundary,
        transition.boundary_target_byte,
        source.byte_within_line + horizon,
    )
    return SourceProvenance(torch.stack((paragraph, line, byte), dim=-1))


class HierarchicalResidualForecaster(nn.Module):
    """Exactly parameter-matched replacement for the 3,108-parameter v12 head."""

    branch_codebook: Tensor
    crossing_codebook: Tensor
    target_line_codebook: Tensor
    target_byte_codebook: Tensor

    def __init__(self, d_model: int, horizon: int = DEFAULT_HORIZON) -> None:
        super().__init__()
        if d_model <= 0:
            raise ValueError("model width must be positive")
        if horizon <= 1:
            raise ValueError("residual forecast horizon must exceed one")
        self.d_model = d_model
        self.horizon = horizon
        self.query = nn.Linear(d_model, 32, bias=True)
        self.log_temperatures = nn.Parameter(torch.zeros(4))
        self.register_buffer(
            "branch_codebook",
            cyclic_codebook(BRANCHES, 2),
            persistent=False,
        )
        self.register_buffer(
            "crossing_codebook",
            cyclic_codebook(horizon, 2),
            persistent=False,
        )
        self.register_buffer(
            "target_line_codebook",
            cyclic_codebook(horizon, 2),
            persistent=False,
        )
        self.register_buffer(
            "target_byte_codebook",
            cyclic_codebook(horizon, 4),
            persistent=False,
        )
        nn.init.normal_(self.query.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.query.bias)

    def _bank(
        self,
        query: Tensor,
        codebook: Tensor,
        temperature: Tensor,
    ) -> Tensor:
        contracted = unit_ball_contraction(query)
        return (
            temperature.exp().clamp(max=100.0)
            * torch.einsum("...k,mk->...m", contracted, codebook.conj()).real
        )

    def forward(self, hidden: Tensor) -> HierarchicalResidualForecast:
        if hidden.shape[-1] != self.d_model:
            raise ValueError("forecaster hidden width mismatch")
        complex_query = paired_real_to_complex(self.query(hidden))
        (
            branch_query,
            line_crossing_query,
            paragraph_crossing_query,
            paragraph_target_line_query,
            line_target_byte_query,
            paragraph_target_byte_query,
        ) = torch.split(complex_query, [2, 2, 2, 2, 4, 4], dim=-1)
        branch_logits = self._bank(
            branch_query,
            self.branch_codebook,
            self.log_temperatures[0],
        )
        line_crossing_logits = self._bank(
            line_crossing_query,
            self.crossing_codebook,
            self.log_temperatures[1],
        )
        paragraph_crossing_logits = self._bank(
            paragraph_crossing_query,
            self.crossing_codebook,
            self.log_temperatures[1],
        )
        paragraph_target_line_logits = self._bank(
            paragraph_target_line_query,
            self.target_line_codebook,
            self.log_temperatures[2],
        )
        line_target_byte_logits = self._bank(
            line_target_byte_query,
            self.target_byte_codebook,
            self.log_temperatures[3],
        )
        paragraph_target_byte_logits = self._bank(
            paragraph_target_byte_query,
            self.target_byte_codebook,
            self.log_temperatures[3],
        )
        result = HierarchicalResidualForecast(
            branch_logits,
            line_crossing_logits,
            paragraph_crossing_logits,
            paragraph_target_line_logits,
            line_target_byte_logits,
            paragraph_target_byte_logits,
        )
        result.validate(self.horizon)
        return result


def trainable_parameter_count(module: nn.Module) -> int:
    return sum(
        parameter.numel()
        for parameter in module.parameters()
        if parameter.requires_grad
    )


def joint_probability_sum(
    forecast: HierarchicalResidualForecast,
) -> Tensor:
    branch = forecast.branch_logits.softmax(dim=-1)
    line_crossing = forecast.line_crossing_logits.softmax(dim=-1)
    paragraph_crossing = forecast.paragraph_crossing_logits.softmax(dim=-1)
    paragraph_target_line = forecast.paragraph_target_line_logits.softmax(dim=-1)
    line_target_byte = forecast.line_target_byte_logits.softmax(dim=-1)
    paragraph_target_byte = forecast.paragraph_target_byte_logits.softmax(dim=-1)
    return (
        branch[..., CONTINUATION_BRANCH]
        + branch[..., LINE_BOUNDARY_BRANCH]
        * line_crossing.sum(dim=-1)
        * line_target_byte.sum(dim=-1)
        + branch[..., PARAGRAPH_BOUNDARY_BRANCH]
        * paragraph_crossing.sum(dim=-1)
        * paragraph_target_line.sum(dim=-1)
        * paragraph_target_byte.sum(dim=-1)
    )


def self_test() -> dict[str, object]:
    seed_torch(0)
    horizon = DEFAULT_HORIZON
    rotation = torch.polar(torch.tensor(1.0), torch.tensor(0.37))
    polar_probe = torch.tensor(
        ((1.0 + 2.0j, -0.5 + 0.75j),),
        dtype=torch.complex64,
    )
    contraction_rotation_error = float(
        (
            unit_ball_contraction(rotation * polar_probe)
            - rotation * unit_ball_contraction(polar_probe)
        )
        .abs()
        .max()
    )
    if contraction_rotation_error > 1.0e-6:
        raise AssertionError("radial contraction does not commute with rotation")
    contracted_radius = float(
        unit_ball_contraction(polar_probe).abs().square().sum().sqrt()
    )
    if not 0.0 < contracted_radius < 1.0:
        raise AssertionError("radial contraction escaped the open unit ball")
    forecaster = HierarchicalResidualForecaster(96, horizon)
    parameters = trainable_parameter_count(forecaster)
    if parameters != 3_108:
        raise AssertionError(f"parameter match changed: {parameters}")
    hidden = torch.zeros(2, 3, 96, requires_grad=True)
    forecast = forecaster(hidden)
    probability_error = float(
        (joint_probability_sum(forecast) - 1.0).abs().max().detach()
    )
    if probability_error > 2e-6:
        raise AssertionError("residual path probabilities do not normalize")
    source = SourceProvenance(
        torch.tensor(
            (
                ((3, 5, 10), (3, 5, 10), (3, 5, 10)),
                ((7, 0, 2), (7, 0, 2), (7, 0, 2)),
            ),
            dtype=torch.long,
        )
    )
    target = SourceProvenance(
        torch.tensor(
            (
                ((3, 5, 18), (3, 7, 4), (7, 1, 7)),
                ((7, 0, 10), (7, 1, 0), (11, 0, 6)),
            ),
            dtype=torch.long,
        )
    )
    transition = encode_residual_transition(source, target, horizon)
    decoded = decode_residual_transition(source, transition, horizon)
    if not torch.equal(decoded.values, target.values):
        raise AssertionError("residual transition roundtrip changed provenance")
    expected_branches = torch.tensor(
        (
            (CONTINUATION_BRANCH, LINE_BOUNDARY_BRANCH, PARAGRAPH_BOUNDARY_BRANCH),
            (CONTINUATION_BRANCH, LINE_BOUNDARY_BRANCH, PARAGRAPH_BOUNDARY_BRANCH),
        ),
        dtype=torch.long,
    )
    if not torch.equal(transition.branch, expected_branches):
        raise AssertionError("residual transition chose the wrong path family")
    exhaustive_targets: list[tuple[int, int, int]] = [(3, 5, 18)]
    exhaustive_targets.extend(
        (3, 5 + crossings, byte)
        for crossings in range(1, horizon + 1)
        for byte in range(horizon)
    )
    exhaustive_targets.extend(
        (3 + crossings, line, byte)
        for crossings in range(1, horizon + 1)
        for line in range(horizon)
        for byte in range(horizon)
    )
    exhaustive_source = SourceProvenance(
        torch.tensor(((3, 5, 10),) * len(exhaustive_targets), dtype=torch.long)
    )
    exhaustive_target = SourceProvenance(
        torch.tensor(exhaustive_targets, dtype=torch.long)
    )
    exhaustive_transition = encode_residual_transition(
        exhaustive_source,
        exhaustive_target,
        horizon,
    )
    exhaustive_decoded = decode_residual_transition(
        exhaustive_source,
        exhaustive_transition,
        horizon,
    )
    if not torch.equal(exhaustive_decoded.values, exhaustive_target.values):
        raise AssertionError("an admissible residual path failed exact recovery")
    exhaustive_branch_counts = tuple(
        int(exhaustive_transition.branch.eq(branch).sum()) for branch in range(BRANCHES)
    )
    expected_branch_counts = (1, horizon * horizon, horizon**3)
    if exhaustive_branch_counts != expected_branch_counts:
        raise AssertionError("residual sum-type support changed")
    loss = residual_forecast_loss(forecast, transition, horizon)
    loss.joint_nats.backward()  # pyright: ignore[reportUnknownMemberType]
    if hidden.grad is None:
        raise AssertionError("zero hidden state lacks a recovery gradient")
    if not bool(torch.isfinite(hidden.grad).all()):
        raise AssertionError("zero hidden recovery gradient is non-finite")
    zero_hidden_gradient_l1 = float(hidden.grad.abs().sum())
    if zero_hidden_gradient_l1 <= 0.0:
        raise AssertionError("zero hidden state cannot recover through the head")
    if zero_hidden_gradient_l1 >= 1.0e4:
        raise AssertionError("zero hidden recovery gradient is numerically singular")
    query_bias = forecaster.query.bias
    if query_bias.grad is None:
        raise AssertionError("additive query path lacks a recovery gradient")
    zero_bias_gradient_l1 = float(query_bias.grad.abs().sum())
    if not math.isfinite(zero_bias_gradient_l1) or zero_bias_gradient_l1 <= 0.0:
        raise AssertionError("additive query path cannot launch from zero")
    marginals = absolute_provenance_marginals(forecast, source, horizon)
    marginal_errors = tuple(
        float((probabilities.sum(dim=-1) - 1.0).abs().max().detach())
        for probabilities in marginals.tensors()
    )
    if max(marginal_errors) > 2e-6:
        raise AssertionError("absolute provenance marginal does not normalize")
    absolute_codebooks = (
        cyclic_codebook(PARAGRAPH_MODULI[0], 2),
        cyclic_codebook(PARAGRAPH_MODULI[1], 2),
        cyclic_codebook(LINE_MODULUS, 4),
        cyclic_codebook(BYTE_MODULUS, 8),
    )
    moments = absolute_provenance_moments(marginals, absolute_codebooks)
    expected_moment_widths = (2, 2, 4, 8)
    if tuple(value.shape[-1] for value in moments.tensors()) != expected_moment_widths:
        raise AssertionError("absolute tied moment widths changed")

    def peaked_logits(indices: tuple[int, ...], classes: int) -> Tensor:
        selected = F.one_hot(torch.tensor(indices), classes).to(torch.float32)
        return selected * 60.0 - 30.0

    deterministic = HierarchicalResidualForecast(
        peaked_logits((0, 1, 2), BRANCHES),
        peaked_logits((0, 2, 0), horizon),
        peaked_logits((0, 0, 3), horizon),
        peaked_logits((0, 0, 1), horizon),
        peaked_logits((0, 4, 0), horizon),
        peaked_logits((0, 0, 7), horizon),
    )
    deterministic_source = SourceProvenance(
        torch.tensor(((3, 5, 10),) * BRANCHES, dtype=torch.long)
    )
    deterministic_transition = most_likely_transition(deterministic, horizon)
    deterministic_target = decode_residual_transition(
        deterministic_source,
        deterministic_transition,
        horizon,
    )
    deterministic_marginals = absolute_provenance_marginals(
        deterministic,
        deterministic_source,
        horizon,
    )
    marginal_modes = torch.stack(
        tuple(value.argmax(dim=-1) for value in deterministic_marginals.tensors()),
        dim=-1,
    )
    expected_modes = torch.stack(
        (
            deterministic_target.paragraph.remainder(PARAGRAPH_MODULI[0]),
            deterministic_target.paragraph.remainder(PARAGRAPH_MODULI[1]),
            deterministic_target.line_within_paragraph.remainder(LINE_MODULUS),
            deterministic_target.byte_within_line.remainder(BYTE_MODULUS),
        ),
        dim=-1,
    )
    if not torch.equal(marginal_modes, expected_modes):
        raise AssertionError("residual posterior projected to the wrong absolute state")

    crafted = HierarchicalResidualForecast(
        torch.tensor(((-0.1, 0.0, -5.0),)),
        torch.zeros(1, horizon),
        torch.zeros(1, horizon),
        torch.zeros(1, horizon),
        torch.zeros(1, horizon),
        torch.zeros(1, horizon),
    )
    crafted_map = most_likely_transition(crafted, horizon)
    if int(crafted_map.branch.item()) != CONTINUATION_BRANCH:
        raise AssertionError("MAP selected branch mass instead of joint path mass")
    invalid_target = SourceProvenance(torch.tensor((((3, 5, 17),),), dtype=torch.long))
    invalid_source = SourceProvenance(torch.tensor((((3, 5, 10),),), dtype=torch.long))
    try:
        _ = encode_residual_transition(invalid_source, invalid_target, horizon)
    except ValueError:
        pass
    else:
        raise AssertionError("same-line nontranslation was accepted")
    try:
        _ = ResidualTransitionTarget(
            branch=torch.tensor((LINE_BOUNDARY_BRANCH,)),
            line_crossing_index=torch.tensor((0,)),
            paragraph_crossing_index=torch.tensor((1,)),
            paragraph_target_line=torch.tensor((0,)),
            boundary_target_byte=torch.tensor((0,)),
        )
    except ValueError:
        pass
    else:
        raise AssertionError("cross-branch hybrid state was representable")
    oversized_transition = ResidualTransitionTarget(
        branch=torch.tensor((LINE_BOUNDARY_BRANCH,)),
        line_crossing_index=torch.tensor((horizon,)),
        paragraph_crossing_index=torch.tensor((0,)),
        paragraph_target_line=torch.tensor((0,)),
        boundary_target_byte=torch.tensor((0,)),
    )
    try:
        oversized_transition.validate(horizon)
    except ValueError:
        pass
    else:
        raise AssertionError("out-of-support residual index was accepted")
    with torch.no_grad():
        query_bias.zero_()
        query_bias[0] = 0.25
    launched = forecaster(torch.zeros(1, 96))
    zero_launch_logit_span = float(
        (launched.branch_logits.max() - launched.branch_logits.min()).detach()
    )
    if zero_launch_logit_span <= 0.0:
        raise AssertionError("learned additive state did not launch from zero")
    return {
        "author": AUTHOR,
        "prototype_version": PROTOTYPE_VERSION,
        "self_test": "passed",
        "horizon": horizon,
        "parameters": parameters,
        "parameter_match_target": 3_108,
        "joint_probability_normalization_max_error": probability_error,
        "absolute_marginal_normalization_max_errors": marginal_errors,
        "zero_hidden_recovery_gradient_l1": zero_hidden_gradient_l1,
        "zero_bias_recovery_gradient_l1": zero_bias_gradient_l1,
        "zero_launch_logit_span": zero_launch_logit_span,
        "contraction_rotation_equivariance_max_error": (contraction_rotation_error),
        "contracted_probe_radius": contracted_radius,
        "transition_roundtrip_exact": True,
        "exhaustive_transition_paths": len(exhaustive_targets),
        "exhaustive_branch_counts": exhaustive_branch_counts,
        "cross_branch_hybrid_rejected": True,
        "out_of_support_index_rejected": True,
        "joint_map_not_branch_map": True,
        "same_line_nontranslation_rejected": True,
        "absolute_tied_moment_widths": expected_moment_widths,
        "deterministic_absolute_projection_exact": True,
        "loss_scaling_status": (
            "raw proper joint NLL defined; auxiliary-weight calibration intentionally "
            "not chosen in the prototype"
        ),
    }


def stamped_json(out_dir: Path, payload: Mapping[str, object]) -> Path:
    data = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    digest = hashlib.sha3_256(data).hexdigest()[:12]
    stamp = datetime.now(ZoneInfo("America/New_York")).strftime("%Y%m%dT%H%MNYC")
    filename = (
        "hierarchical_residual_forecaster_verification_"
        f"v{PROTOTYPE_VERSION}_{stamp}_{digest}.json"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    final = out_dir / filename
    draft = out_dir / f".{filename}.draft"
    if final.exists() or draft.exists():
        raise FileExistsError(final)
    draft.write_bytes(data)
    _ = draft.replace(final)
    return final


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path)
    return parser.parse_args()


def main() -> None:
    payload = self_test()
    args = parse_args()
    raw_out_dir = cast(Path | None, args.out_dir)
    if raw_out_dir is None:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(f"wrote {stamped_json(raw_out_dir, payload)}")


if __name__ == "__main__":
    main()
