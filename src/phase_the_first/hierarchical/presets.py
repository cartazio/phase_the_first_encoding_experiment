"""Typed semantic presets for the cumulative hierarchical experiment suite.

Author: Carter Schonwald
Provenance: factored from the effective CLI defaults and comparison grids in
``hierarchical.suite``. Presets select existing mechanics; they do not implement
models, codecs, training, or evaluation.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

from .suite import (
    CONTEXT_FACTOR_ARMS,
    COORDINATE_FORECAST_MODES,
    DEFAULT_FORECAST_HORIZON,
    MINIMUM_SCIENTIFIC_UPDATES,
    MODEL_KINDS,
    PROSE_MODEL_KINDS,
    BlockMagnitudeTransportKind,
    CliArgs,
    CoordinateForecastMode,
    ModelKind,
    PhaseLaneLayoutKind,
    parse_args,
    run,
)

type PresetIdentity = Literal[
    "synthetic_coordinate_retrieval",
    "context_phase_factors",
    "nested_provenance_phase_forecast",
    "projective_phase_readout",
    "complex_polar_transport",
]


def _base_cli_defaults() -> CliArgs:
    """Obtain non-semantic defaults from the suite's single CLI definition."""
    return parse_args(())


def _prose_cli_defaults() -> CliArgs:
    """Make the suite's effective default prose screen explicit."""
    return replace(
        _base_cli_defaults(),
        task="prose",
        study_stage="screen",
        steps=MINIMUM_SCIENTIFIC_UPDATES,
        batch_size=24,
        eval_batches=None,
    )


@dataclass(frozen=True, slots=True)
class SyntheticCoordinateRetrieval:
    """Seven-arm synthetic coordinate-retrieval comparison."""

    models: tuple[ModelKind, ...] = MODEL_KINDS

    @property
    def identity(self) -> Literal["synthetic_coordinate_retrieval"]:
        return "synthetic_coordinate_retrieval"

    @property
    def default_candidate_count(self) -> int:
        return len(self.models)

    def cli_defaults(self) -> CliArgs:
        return replace(
            _base_cli_defaults(),
            task="retrieval",
            study_stage=None,
            models=self.models,
            steps=400,
            batch_size=128,
            eval_batches=20,
            coordinate_forecast_modes=None,
        )

    def payload(self) -> dict[str, object]:
        return {
            "identity": self.identity,
            "models": self.models,
            "default_candidate_count": self.default_candidate_count,
        }


@dataclass(frozen=True, slots=True)
class ContextPhaseFactors:
    """Full 2^4 ETF/context factor screen with fixed unit radii."""

    models: tuple[ModelKind, ...] = PROSE_MODEL_KINDS
    arm_ids: tuple[str, ...] = tuple(arm.arm_id for arm in CONTEXT_FACTOR_ARMS)

    @property
    def identity(self) -> Literal["context_phase_factors"]:
        return "context_phase_factors"

    @property
    def default_candidate_count(self) -> int:
        return len(self.models) * len(self.arm_ids)

    def cli_defaults(self) -> CliArgs:
        return replace(
            _prose_cli_defaults(),
            models=self.models,
            token_embedding="etf16_context32",
            context_arm_ids=self.arm_ids,
            context_radial_gain_l2=None,
            coordinate_forecast_modes=None,
            phase_lane_layouts=("semantic_only",),
            block_magnitude_transports=("tensor",),
        )

    def payload(self) -> dict[str, object]:
        return {
            "identity": self.identity,
            "models": self.models,
            "token_embedding": "etf16_context32",
            "context_arm_ids": self.arm_ids,
            "context_radial_gains": "fixed_unit",
            "block_magnitude_transports": ("tensor",),
            "default_candidate_count": self.default_candidate_count,
        }


@dataclass(frozen=True, slots=True)
class NestedProvenancePhaseForecast:
    """Locked H=8 graph-connectivity triad over nested provenance phases."""

    models: tuple[ModelKind, ...] = ("phase_coupled_rotate",)
    modes: tuple[CoordinateForecastMode, ...] = COORDINATE_FORECAST_MODES
    horizon: int = DEFAULT_FORECAST_HORIZON
    coordinate_loss_weight: float = 0.25

    @property
    def identity(self) -> Literal["nested_provenance_phase_forecast"]:
        return "nested_provenance_phase_forecast"

    @property
    def default_candidate_count(self) -> int:
        return len(self.models) * len(self.modes)

    def cli_defaults(self) -> CliArgs:
        return replace(
            _prose_cli_defaults(),
            models=self.models,
            token_embedding="etf16_nested_context",
            context_arm_ids=None,
            context_radial_gain_l2=None,
            coordinate_forecast_modes=self.modes,
            forecast_horizon=self.horizon,
            coordinate_loss_weight=self.coordinate_loss_weight,
            phase_lane_layouts=("semantic_only",),
            block_magnitude_transports=("tensor",),
        )

    def payload(self) -> dict[str, object]:
        return {
            "identity": self.identity,
            "models": self.models,
            "token_embedding": "etf16_nested_context",
            "coordinate_forecast_modes": self.modes,
            "forecast_horizon": self.horizon,
            "coordinate_loss_weight": self.coordinate_loss_weight,
            "block_magnitude_transports": ("tensor",),
            "default_candidate_count": self.default_candidate_count,
        }


@dataclass(frozen=True, slots=True)
class ProjectivePhaseReadout:
    """Fubini--Study token readout with learned magnitude exponent."""

    models: tuple[ModelKind, ...] = PROSE_MODEL_KINDS
    phase_lane_layouts: tuple[PhaseLaneLayoutKind, ...] = ("semantic_only",)
    initial_affinity_scale: float = 48.0
    initial_magnitude_power: float = 0.0

    @property
    def identity(self) -> Literal["projective_phase_readout"]:
        return "projective_phase_readout"

    @property
    def default_candidate_count(self) -> int:
        return len(self.models) * len(self.phase_lane_layouts)

    def cli_defaults(self) -> CliArgs:
        return replace(
            _prose_cli_defaults(),
            models=self.models,
            token_embedding="projective_phase_moments",
            context_arm_ids=None,
            context_radial_gain_l2=None,
            coordinate_forecast_modes=None,
            phase_lane_layouts=self.phase_lane_layouts,
            projective_initial_affinity_scale=self.initial_affinity_scale,
            projective_magnitude_power_mode="learned",
            projective_magnitude_power=self.initial_magnitude_power,
            block_magnitude_transports=("tensor",),
        )

    def payload(self) -> dict[str, object]:
        return {
            "identity": self.identity,
            "models": self.models,
            "token_embedding": "projective_phase_moments",
            "phase_lane_layouts": self.phase_lane_layouts,
            "projective_initial_affinity_scale": self.initial_affinity_scale,
            "projective_magnitude_power_mode": "learned",
            "projective_magnitude_power": self.initial_magnitude_power,
            "block_magnitude_transports": ("tensor",),
            "default_candidate_count": self.default_candidate_count,
        }


@dataclass(frozen=True, slots=True)
class ComplexPolarTransport:
    """Paired-real control plus native and parameter-matched polar blocks."""

    models: tuple[ModelKind, ...] = PROSE_MODEL_KINDS
    transports: tuple[BlockMagnitudeTransportKind, ...] = (
        "tensor",
        "native_polar",
        "native_polar_matched",
    )

    @property
    def identity(self) -> Literal["complex_polar_transport"]:
        return "complex_polar_transport"

    @property
    def default_candidate_count(self) -> int:
        return len(self.models) * len(self.transports)

    def cli_defaults(self) -> CliArgs:
        return replace(
            _prose_cli_defaults(),
            models=self.models,
            token_embedding="real",
            context_arm_ids=None,
            context_radial_gain_l2=None,
            coordinate_forecast_modes=None,
            phase_lane_layouts=("semantic_only",),
            block_magnitude_transports=self.transports,
        )

    def payload(self) -> dict[str, object]:
        return {
            "identity": self.identity,
            "models": self.models,
            "token_embedding": "real",
            "block_magnitude_transports": self.transports,
            "excluded_magnitude_controls": ("zero_signal", "observed"),
            "default_candidate_count": self.default_candidate_count,
        }


type SemanticExperimentPreset = (
    SyntheticCoordinateRetrieval
    | ContextPhaseFactors
    | NestedProvenancePhaseForecast
    | ProjectivePhaseReadout
    | ComplexPolarTransport
)

SYNTHETIC_COORDINATE_RETRIEVAL = SyntheticCoordinateRetrieval()
CONTEXT_PHASE_FACTORS = ContextPhaseFactors()
NESTED_PROVENANCE_PHASE_FORECAST = NestedProvenancePhaseForecast()
PROJECTIVE_PHASE_READOUT = ProjectivePhaseReadout()
COMPLEX_POLAR_TRANSPORT = ComplexPolarTransport()


def run_preset(
    preset: SemanticExperimentPreset,
    argv: Sequence[str] | None = None,
) -> None:
    """Apply explicit CLI overrides to one typed preset, then run the suite."""
    run(
        parse_args(argv, defaults=preset.cli_defaults()),
        experiment_preset=preset.payload(),
    )
