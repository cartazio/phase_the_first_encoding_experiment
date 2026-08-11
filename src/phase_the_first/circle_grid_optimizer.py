"""Error-feedback AdamW whose learned circle points stay on roots of unity.

A conventional projected optimizer loses every update smaller than half a grid
cell. This wrapper lets an ordinary AdamW compute its continuous proposal,
accumulates the unapplied angular displacement in a sigma-delta residual, and
commits only integer modular grid jumps. The model parameters therefore remain
on the finite torus after every step while sub-grid optimizer motion is not
silently discarded.

The Adam moments and error-feedback residual remain real-valued in this first
mechanism probe. The learned point update itself is an integer vector modulo
the configured roots-of-unity grids.

Author: Carter Schonwald + OpenAI GPT-5.6 Pro research helper
"""

from __future__ import annotations

import copy
import math
from collections.abc import Iterable, Mapping
from typing import Any, Literal

import torch
from torch import Tensor, nn

from .compact_circle_linear import quantize_angles, wrap_angles


GridOffsetStrategy = Literal["zero", "harmonic_mean"]


class ErrorFeedbackGridAdamW:
    """AdamW proposal plus sigma-delta projection to a uniform circle grid."""

    def __init__(
        self,
        parameters: Iterable[nn.Parameter] | Iterable[dict[str, object]],
        *,
        bits: int | None = None,
        lr: float,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1.0e-8,
        weight_decay: float = 0.0,
        offset_strategy: GridOffsetStrategy = "zero",
    ) -> None:
        if bits is not None:
            self._validate_bits(bits)
        if offset_strategy not in ("zero", "harmonic_mean"):
            raise ValueError(f"unknown phase-grid offset strategy {offset_strategy!r}")
        self.offset_strategy: GridOffsetStrategy = offset_strategy
        if weight_decay != 0.0:
            raise ValueError(
                "angle-space weight decay breaks circle-translation symmetry; "
                "ErrorFeedbackGridAdamW currently requires weight_decay=0"
            )
        self.inner = torch.optim.AdamW(
            parameters,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=0.0,
        )
        self.param_groups = self.inner.param_groups
        self._parameters = self._unique_parameters()
        if not self._parameters:
            raise ValueError("grid optimizer received no parameters")
        self._bits_by_parameter = self._resolve_parameter_bits(default_bits=bits)
        distinct_bits = sorted(set(self._bits_by_parameter.values()))
        self.bits: int | None = distinct_bits[0] if len(distinct_bits) == 1 else None
        self.levels: int | None = None if self.bits is None else 1 << self.bits
        self.grid_step: float | None = (
            None if self.levels is None else math.tau / self.levels
        )
        self._grid_step_by_parameter = {
            parameter_id: math.tau / (1 << parameter_bits)
            for parameter_id, parameter_bits in self._bits_by_parameter.items()
        }
        self._grid_offsets = {
            id(parameter): self._initial_grid_offset(parameter)
            for parameter in self._parameters
        }
        self._residuals = {
            id(parameter): torch.zeros_like(
                parameter,
                dtype=(torch.float64 if parameter.dtype == torch.float64 else torch.float32),
                memory_format=torch.preserve_format,
            )
            for parameter in self._parameters
        }
        self.last_statistics: dict[str, object] = {}
        with torch.no_grad():
            for parameter in self._parameters:
                working = (
                    parameter
                    if parameter.dtype == torch.float64
                    else parameter.float()
                )
                parameter_bits = self._bits_by_parameter[id(parameter)]
                quantized = self._quantize_on_grid(
                    working,
                    bits=parameter_bits,
                    offset=self._grid_offsets[id(parameter)],
                )
                residual = self._residuals[id(parameter)]
                residual.copy_(
                    wrap_angles(working - quantized).to(dtype=residual.dtype)
                )
                parameter.copy_(quantized.to(dtype=parameter.dtype))
        self._record_grid_assertion()

    @staticmethod
    def _validate_bits(bits: int) -> None:
        if bits < 1 or bits > 30:
            raise ValueError(f"phase-grid bits must be in [1, 30], got {bits}")

    def _resolve_parameter_bits(self, *, default_bits: int | None) -> dict[int, int]:
        result: dict[int, int] = {}
        for group in self.inner.param_groups:
            raw_group_bits = group.get("grid_bits", default_bits)
            if raw_group_bits is None:
                raise ValueError(
                    "every grid optimizer parameter group needs grid_bits when "
                    "no default bits value is supplied"
                )
            group_bits = int(raw_group_bits)
            self._validate_bits(group_bits)
            group["grid_bits"] = group_bits
            for parameter in group["params"]:
                if not isinstance(parameter, nn.Parameter):
                    raise TypeError("optimizer parameter groups must contain Parameters")
                existing = result.get(id(parameter))
                if existing is not None and existing != group_bits:
                    raise ValueError(
                        "one parameter cannot belong to two different phase grids"
                    )
                result[id(parameter)] = group_bits
        return result

    def _initial_grid_offset(self, parameter: nn.Parameter) -> Tensor:
        detached = parameter.detach()
        working = detached if parameter.dtype == torch.float64 else detached.float()
        if self.offset_strategy == "zero":
            return torch.zeros((), dtype=working.dtype, device=working.device)
        parameter_bits = self._bits_by_parameter[id(parameter)]
        levels = 1 << parameter_bits
        harmonic = working * levels
        mean_sine = harmonic.sin().mean()
        mean_cosine = harmonic.cos().mean()
        if float(torch.hypot(mean_sine, mean_cosine)) <= 16.0 * torch.finfo(
            working.dtype
        ).eps:
            return torch.zeros((), dtype=working.dtype, device=working.device)
        return torch.atan2(mean_sine, mean_cosine) / levels

    @staticmethod
    def _quantize_on_grid(angle: Tensor, *, bits: int, offset: Tensor) -> Tensor:
        return wrap_angles(quantize_angles(angle - offset, bits=bits) + offset)

    def _unique_parameters(self) -> tuple[nn.Parameter, ...]:
        seen: set[int] = set()
        result: list[nn.Parameter] = []
        for group in self.inner.param_groups:
            for parameter in group["params"]:
                if not isinstance(parameter, nn.Parameter):
                    raise TypeError("optimizer parameter groups must contain Parameters")
                if id(parameter) in seen:
                    continue
                seen.add(id(parameter))
                result.append(parameter)
        return tuple(result)

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.inner.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure: Any = None) -> Tensor | None:
        if closure is not None:
            raise ValueError("ErrorFeedbackGridAdamW does not support closures")
        old = [parameter.detach().clone() for parameter in self._parameters]
        result = self.inner.step()

        moved = 0
        scalar_count = 0
        absolute_jumps = 0.0
        maximum_jump = 0
        residual_max = 0.0
        for parameter, previous in zip(self._parameters, old, strict=True):
            working_dtype = (
                torch.float64 if parameter.dtype == torch.float64 else torch.float32
            )
            proposed = parameter.to(working_dtype) - previous.to(working_dtype)
            residual = self._residuals[id(parameter)]
            residual.add_(proposed)
            parameter_bits = self._bits_by_parameter[id(parameter)]
            grid_step = self._grid_step_by_parameter[id(parameter)]
            jumps = torch.round(residual / grid_step)
            applied = jumps * grid_step
            residual.sub_(applied)
            next_angle = previous.to(working_dtype) + applied
            parameter.copy_(
                self._quantize_on_grid(
                    next_angle,
                    bits=parameter_bits,
                    offset=self._grid_offsets[id(parameter)],
                )
            )

            nonzero = jumps.ne(0)
            moved += int(nonzero.sum())
            scalar_count += jumps.numel()
            absolute_jumps += float(jumps.abs().sum())
            maximum_jump = max(maximum_jump, int(jumps.abs().max()))
            residual_max = max(residual_max, float(residual.abs().max()))

        bits_histogram: dict[int, int] = {}
        for parameter in self._parameters:
            parameter_bits = self._bits_by_parameter[id(parameter)]
            bits_histogram[parameter_bits] = (
                bits_histogram.get(parameter_bits, 0) + parameter.numel()
            )
        grid_steps = tuple(self._grid_step_by_parameter.values())
        self.last_statistics = {
            "bits": self.bits,
            "bits_min": min(bits_histogram),
            "bits_max": max(bits_histogram),
            "scalar_count_by_bits": dict(sorted(bits_histogram.items())),
            "roots": self.levels,
            "grid_step": self.grid_step,
            "minimum_grid_step": min(grid_steps),
            "maximum_grid_step": max(grid_steps),
            "moved_scalars": moved,
            "scalar_count": scalar_count,
            "moved_fraction": moved / scalar_count,
            "mean_absolute_integer_jump": absolute_jumps / scalar_count,
            "maximum_absolute_integer_jump": maximum_jump,
            "maximum_error_feedback_residual": residual_max,
            "grid_offset_strategy": self.offset_strategy,
            "grid_offset_count": len(self._grid_offsets),
        }
        self._record_grid_assertion()
        return result

    @torch.no_grad()
    def _record_grid_assertion(self) -> None:
        maximum_error = 0.0
        maximum_tolerance = 0.0
        for parameter in self._parameters:
            working = parameter if parameter.dtype == torch.float64 else parameter.float()
            parameter_bits = self._bits_by_parameter[id(parameter)]
            canonical = self._quantize_on_grid(
                working,
                bits=parameter_bits,
                offset=self._grid_offsets[id(parameter)],
            )
            circular_error = wrap_angles(working - canonical).abs()
            maximum_error = max(maximum_error, float(circular_error.max()))
            maximum_tolerance = max(
                maximum_tolerance,
                8.0 * torch.finfo(working.dtype).eps * math.tau,
            )
        if maximum_error > maximum_tolerance:
            raise AssertionError(
                "grid optimizer parameter escaped roots-of-unity support: "
                f"maximum angular error {maximum_error:.8g}"
            )

    def state_dict(self) -> dict[str, object]:
        """Return optimizer state plus ordered sigma-delta residual tensors."""
        return {
            "bits": self.bits,
            "parameter_bits": [
                self._bits_by_parameter[id(parameter)]
                for parameter in self._parameters
            ],
            "offset_strategy": self.offset_strategy,
            "grid_offsets": [
                self._grid_offsets[id(parameter)].detach().clone()
                for parameter in self._parameters
            ],
            "inner": copy.deepcopy(self.inner.state_dict()),
            "residuals": [
                self._residuals[id(parameter)].detach().clone()
                for parameter in self._parameters
            ],
            "last_statistics": dict(self.last_statistics),
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        raw_parameter_bits = state.get("parameter_bits")
        if raw_parameter_bits is None:
            raw_bits = state.get("bits")
            if raw_bits is None:
                raise ValueError("grid optimizer state does not declare its grid")
            parameter_bits = [int(raw_bits)] * len(self._parameters)
        elif isinstance(raw_parameter_bits, list):
            parameter_bits = [int(value) for value in raw_parameter_bits]
        else:
            raise TypeError("parameter_bits must be a list")
        expected_bits = [
            self._bits_by_parameter[id(parameter)] for parameter in self._parameters
        ]
        if parameter_bits != expected_bits:
            raise ValueError(
                "grid optimizer state parameter grids do not match this instance"
            )
        raw_strategy = state.get("offset_strategy", "zero")
        if raw_strategy != self.offset_strategy:
            raise ValueError(
                "grid optimizer state offset strategy does not match this instance"
            )
        raw_offsets = state.get("grid_offsets")
        if raw_offsets is None:
            if self.offset_strategy != "zero":
                raise ValueError("nonzero grid-offset state is missing its offsets")
        elif not isinstance(raw_offsets, list) or len(raw_offsets) != len(
            self._parameters
        ):
            raise ValueError("grid optimizer offset topology does not match")
        else:
            for parameter, raw_offset in zip(
                self._parameters, raw_offsets, strict=True
            ):
                if not isinstance(raw_offset, Tensor) or raw_offset.numel() != 1:
                    raise TypeError("grid optimizer offset must be a scalar tensor")
                offset = self._grid_offsets[id(parameter)]
                offset.copy_(
                    raw_offset.to(device=offset.device, dtype=offset.dtype)
                )
        inner = state["inner"]
        if not isinstance(inner, dict):
            raise TypeError("inner optimizer state must be a dictionary")
        self.inner.load_state_dict(copy.deepcopy(inner))
        raw_residuals = state["residuals"]
        if not isinstance(raw_residuals, list) or len(raw_residuals) != len(
            self._parameters
        ):
            raise ValueError("grid optimizer residual topology does not match")
        for parameter, raw in zip(self._parameters, raw_residuals, strict=True):
            if not isinstance(raw, Tensor):
                raise TypeError("grid optimizer residual must be a tensor")
            residual = self._residuals[id(parameter)]
            residual.copy_(raw.to(device=residual.device, dtype=residual.dtype))
        statistics = state.get("last_statistics", {})
        if not isinstance(statistics, dict):
            raise TypeError("last_statistics must be a dictionary")
        self.last_statistics = dict(statistics)
        self._record_grid_assertion()
