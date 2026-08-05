"""Typed comparison-panel contracts for hierarchical experiment runners.

Author: Carter Schonwald
"""

from __future__ import annotations

from collections.abc import Mapping

import pytest

from phase_the_first.hierarchical import presets
from phase_the_first.hierarchical.presets import (
    COMPLEX_POLAR_TRANSPORT,
    CONTEXT_PHASE_FACTORS,
    NESTED_PROVENANCE_PHASE_FORECAST,
    PROJECTIVE_PHASE_READOUT,
    SYNTHETIC_COORDINATE_RETRIEVAL,
)
from phase_the_first.hierarchical.suite import CliArgs, parse_args


def test_semantic_presets_have_expected_ordered_panel_sizes() -> None:
    presets = (
        SYNTHETIC_COORDINATE_RETRIEVAL,
        CONTEXT_PHASE_FACTORS,
        NESTED_PROVENANCE_PHASE_FORECAST,
        PROJECTIVE_PHASE_READOUT,
        COMPLEX_POLAR_TRANSPORT,
    )
    assert tuple(preset.identity for preset in presets) == (
        "synthetic_coordinate_retrieval",
        "context_phase_factors",
        "nested_provenance_phase_forecast",
        "projective_phase_readout",
        "complex_polar_transport",
    )
    assert tuple(preset.default_candidate_count for preset in presets) == (
        7,
        80,
        3,
        5,
        15,
    )


def test_preset_cli_defaults_are_explicit_and_overridable() -> None:
    defaults = CONTEXT_PHASE_FACTORS.cli_defaults()
    assert defaults.task == "prose"
    assert defaults.study_stage == "screen"
    assert defaults.steps == 1_000
    assert defaults.batch_size == 24
    assert defaults.token_embedding == "etf16_context32"
    assert len(defaults.context_arm_ids or ()) == 16

    overridden = parse_args(
        ("--study-stage", "smoke", "--steps", "7", "--models", "phase_score"),
        defaults=defaults,
    )
    assert overridden.study_stage == "smoke"
    assert overridden.steps == 7
    assert overridden.models == ("phase_score",)
    assert overridden.token_embedding == "etf16_context32"


def test_nested_and_polar_presets_exclude_invalid_cross_products() -> None:
    nested = NESTED_PROVENANCE_PHASE_FORECAST.cli_defaults()
    assert nested.models == ("phase_coupled_rotate",)
    assert nested.coordinate_forecast_modes == (
        "dormant_head",
        "detached_probe",
        "auxiliary_forecast",
    )
    assert nested.block_magnitude_transports == ("tensor",)

    polar = COMPLEX_POLAR_TRANSPORT.cli_defaults()
    assert polar.coordinate_forecast_modes is None
    assert polar.block_magnitude_transports == (
        "tensor",
        "native_polar",
        "native_polar_matched",
    )


def test_runner_binds_preset_identity_into_the_experiment_artifact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: list[tuple[CliArgs, Mapping[str, object] | None]] = []

    def capture_run(
        args: CliArgs,
        *,
        experiment_preset: Mapping[str, object] | None = None,
    ) -> None:
        observed.append((args, experiment_preset))

    monkeypatch.setattr(presets, "run", capture_run)
    presets.run_preset(SYNTHETIC_COORDINATE_RETRIEVAL, ("--steps", "7"))

    assert len(observed) == 1
    args, payload = observed[0]
    assert args.steps == 7
    assert payload is not None
    assert payload["identity"] == "synthetic_coordinate_retrieval"
    assert payload["default_candidate_count"] == 7
