"""Compile compact circle parameters onto heterogeneous roots-of-unity grids.

The plan is deliberately a tiny declarative language rather than optimizer
policy hidden in module-specific conditionals. A default precision may be
refined by parameter kind and then by ordered module-path globs. Later rules
win. The compiler proves total coverage before an optimizer is constructed and
reports the actual stored bit budget.

Author: Carter Schonwald + OpenAI GPT-5.6 Pro research helper
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import Literal

from torch import nn

from .compact_circle_linear import (
    CompactSineEmbedding,
    CompactSineLinear,
    CompactSineRMSNorm,
)

CompactKind = Literal["linear", "embedding", "rms_norm"]
def validate_grid_bits(bits: int) -> None:
    if bits < 1 or bits > 30:
        raise ValueError(f"phase-grid bits must be in [1, 30], got {bits}")


def compact_module_kind(module: nn.Module) -> CompactKind:
    if isinstance(module, CompactSineLinear):
        return "linear"
    if isinstance(module, CompactSineEmbedding):
        return "embedding"
    if isinstance(module, CompactSineRMSNorm):
        return "rms_norm"
    raise TypeError(f"unrecognized compact parameter module: {type(module)!r}")


@dataclass(frozen=True)
class CircleGridRule:
    """One ordered ``module.path.glob=bits`` precision override."""

    pattern: str
    bits: int

    def __post_init__(self) -> None:
        if not self.pattern:
            raise ValueError("circle-grid rule pattern must be nonempty")
        validate_grid_bits(self.bits)

    @classmethod
    def parse(cls, text: str) -> CircleGridRule:
        pattern, separator, raw_bits = text.rpartition("=")
        if not separator or not pattern or not raw_bits:
            raise ValueError(
                "circle-grid rule must have the form module.path.glob=bits"
            )
        try:
            bits = int(raw_bits)
        except ValueError as error:
            raise ValueError(f"invalid circle-grid precision in rule {text!r}") from error
        return cls(pattern=pattern, bits=bits)

    def render(self) -> str:
        return f"{self.pattern}={self.bits}"


@dataclass(frozen=True)
class CircleGridAssignment:
    module_path: str
    kind: CompactKind
    bits: int
    scalar_count: int
    parameters: tuple[nn.Parameter, ...]

    @property
    def stored_bits(self) -> int:
        return self.bits * self.scalar_count


@dataclass(frozen=True)
class CompiledCircleGridPlan:
    """Total, checked finite-support assignment for all compact parameters."""

    default_bits: int | None
    bits_by_kind: Mapping[CompactKind, int]
    rules: tuple[CircleGridRule, ...]
    assignments: tuple[CircleGridAssignment, ...]

    def bits_for_parameter(self, parameter: nn.Parameter) -> int:
        parameter_id = id(parameter)
        matches = [
            assignment.bits
            for assignment in self.assignments
            if any(id(candidate) == parameter_id for candidate in assignment.parameters)
        ]
        if len(matches) != 1:
            raise KeyError(
                "compact parameter must occur in exactly one compiled grid assignment"
            )
        return matches[0]

    @property
    def scalar_count(self) -> int:
        return sum(assignment.scalar_count for assignment in self.assignments)

    @property
    def stored_bits(self) -> int:
        return sum(assignment.stored_bits for assignment in self.assignments)

    @property
    def average_bits_per_scalar(self) -> float:
        return self.stored_bits / self.scalar_count

    def summary(self) -> dict[str, object]:
        scalar_count_by_bits: dict[int, int] = {}
        for assignment in self.assignments:
            scalar_count_by_bits[assignment.bits] = (
                scalar_count_by_bits.get(assignment.bits, 0)
                + assignment.scalar_count
            )
        return {
            "default_bits": self.default_bits,
            "bits_by_kind": dict(self.bits_by_kind),
            "rules": [rule.render() for rule in self.rules],
            "scalar_count": self.scalar_count,
            "stored_bits": self.stored_bits,
            "average_bits_per_scalar": self.average_bits_per_scalar,
            "equivalent_float32_compression": 32.0 / self.average_bits_per_scalar,
            "scalar_count_by_bits": dict(sorted(scalar_count_by_bits.items())),
            "assignments": [
                {
                    "module_path": assignment.module_path,
                    "kind": assignment.kind,
                    "bits": assignment.bits,
                    "roots": 1 << assignment.bits,
                    "grid_step": math.tau / (1 << assignment.bits),
                    "scalar_count": assignment.scalar_count,
                    "stored_bits": assignment.stored_bits,
                }
                for assignment in self.assignments
            ],
        }


def compile_circle_grid_plan(
    module: nn.Module,
    *,
    default_bits: int | None,
    bits_by_kind: Mapping[CompactKind, int] | None = None,
    rules: Sequence[CircleGridRule] = (),
) -> CompiledCircleGridPlan:
    """Resolve ordered finite-grid policy and reject uncovered parameters."""
    if default_bits is not None:
        validate_grid_bits(default_bits)
    kind_overrides = dict(bits_by_kind or {})
    for kind, bits in kind_overrides.items():
        if kind not in ("linear", "embedding", "rms_norm"):
            raise ValueError(f"unknown compact parameter kind {kind!r}")
        validate_grid_bits(bits)

    assignments: list[CircleGridAssignment] = []
    uncovered: list[str] = []
    seen_parameters: set[int] = set()
    for path, child in module.named_modules():
        if not isinstance(
            child,
            (CompactSineLinear, CompactSineEmbedding, CompactSineRMSNorm),
        ):
            continue
        kind = compact_module_kind(child)
        resolved = kind_overrides.get(kind, default_bits)
        for rule in rules:
            if fnmatchcase(path, rule.pattern):
                resolved = rule.bits
        if resolved is None:
            uncovered.append(path)
            continue
        parameters = child.compact_parameters()
        for parameter in parameters:
            if id(parameter) in seen_parameters:
                raise ValueError(
                    f"compact parameter is multiply owned while compiling {path!r}"
                )
            seen_parameters.add(id(parameter))
        assignments.append(
            CircleGridAssignment(
                module_path=path,
                kind=kind,
                bits=resolved,
                scalar_count=sum(parameter.numel() for parameter in parameters),
                parameters=parameters,
            )
        )
    if uncovered:
        raise ValueError(
            "finite-grid policy does not cover compact modules: "
            + ", ".join(uncovered)
        )
    if not assignments:
        raise ValueError("finite-grid policy found no compact parameter modules")
    return CompiledCircleGridPlan(
        default_bits=default_bits,
        bits_by_kind=kind_overrides,
        rules=tuple(rules),
        assignments=tuple(assignments),
    )
