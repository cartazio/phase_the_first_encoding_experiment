"""Experiment definitions and checks for learned radix-2 Fourier recurrence.

The transform mechanisms live in ``fourier_recurrence``. This module owns the
declared treatment configuration, deterministic panels, training objectives,
resource accounting, and evaluation metrics.

Author: Carter Schonwald
"""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import torch
from torch import Tensor

from phase_the_first.fourier_recurrence import (
    ComplexButterflyCore,
    StagewiseComplexButterflyBank,
    direct_circular_convolution,
    direct_dft,
    exact_butterfly_coefficients,
    radix2_fft_exact_trace,
    radix2_fft_shared,
    radix2_fft_stagewise,
    radix2_ifft_exact,
    radix2_ifft_shared,
    radix2_ifft_stagewise,
    radix2_stage_count,
    transport_shared_core,
)
from phase_the_first.randomness import (
    SEED_PROVENANCE,
    fresh_named_seed_roots,
    validate_seed_root_hex,
)

ROOT_NAMES = (
    "model_initialization",
    "training_panels",
    "evaluation_panels",
)
MODEL_NAMES = (
    "exact_analytic",
    "shared_learned",
    "prefix_stagewise",
    "balanced_seen_stagewise",
    "transported_shared",
)
LEARNED_MODEL_NAMES = MODEL_NAMES[1:]
TRAINED_MODEL_NAMES = MODEL_NAMES[1:4]

type LearnedFourierModel = ComplexButterflyCore | StagewiseComplexButterflyBank


@dataclass(frozen=True)
class FourierRecurrenceConfig:
    initialization_root_seed_hex: str
    training_root_seed_hex: str
    evaluation_root_seed_hex: str
    steps: int = 2_000
    learning_rate: float = 0.01
    training_lengths: tuple[int, ...] = (2, 4, 8, 16)
    evaluation_lengths: tuple[int, ...] = (2, 4, 8, 16, 32, 64, 128, 256)
    training_examples_per_length: int = 64
    evaluation_examples_per_length: int = 32

    def __post_init__(self) -> None:
        for root in (
            self.initialization_root_seed_hex,
            self.training_root_seed_hex,
            self.evaluation_root_seed_hex,
        ):
            validate_seed_root_hex(root)
        if self.steps < 1 or self.learning_rate <= 0:
            raise ValueError("training steps and learning rate must be positive")
        if (
            self.training_examples_per_length < 1
            or self.evaluation_examples_per_length < 1
        ):
            raise ValueError("Fourier panel sizes must be positive")
        if not self.training_lengths or tuple(sorted(self.training_lengths)) != (
            self.training_lengths
        ):
            raise ValueError("training lengths must be nonempty and sorted")
        if not self.evaluation_lengths or tuple(sorted(self.evaluation_lengths)) != (
            self.evaluation_lengths
        ):
            raise ValueError("evaluation lengths must be nonempty and sorted")
        for length in (*self.training_lengths, *self.evaluation_lengths):
            radix2_stage_count(length)
        if not set(self.training_lengths).issubset(self.evaluation_lengths):
            raise ValueError("evaluation lengths must include every training length")
        if max(self.training_lengths) >= max(self.evaluation_lengths):
            raise ValueError("evaluation must include a held-out transform length")
        expected_training = tuple(
            1 << stage for stage in range(1, self.trained_stage_count + 1)
        )
        if self.training_lengths != expected_training:
            raise ValueError("training lengths must cover a contiguous stage prefix")

    @property
    def trained_stage_count(self) -> int:
        return radix2_stage_count(max(self.training_lengths))

    @property
    def maximum_stage_count(self) -> int:
        return radix2_stage_count(max(self.evaluation_lengths))

    @property
    def shared_initialization_seed(self) -> int:
        return derive_seed(self.initialization_root_seed_hex, "shared-core")

    @property
    def stagewise_initialization_seed(self) -> int:
        return derive_seed(self.initialization_root_seed_hex, "stagewise-bank")


@dataclass
class FourierTrainingOutcome:
    shared: ComplexButterflyCore
    prefix: StagewiseComplexButterflyBank
    balanced: StagewiseComplexButterflyBank
    transported: StagewiseComplexButterflyBank
    final_shared: ComplexButterflyCore
    final_prefix: StagewiseComplexButterflyBank
    final_balanced: StagewiseComplexButterflyBank
    final_transported: StagewiseComplexButterflyBank
    losses: dict[str, tuple[float, ...]]
    best_preupdate_losses: dict[str, float]
    best_preupdate_steps: dict[str, int]

    def models(self) -> dict[str, LearnedFourierModel | None]:
        return {
            "exact_analytic": None,
            "shared_learned": self.shared,
            "prefix_stagewise": self.prefix,
            "balanced_seen_stagewise": self.balanced,
            "transported_shared": self.transported,
        }

    def final_models(self) -> dict[str, LearnedFourierModel | None]:
        return {
            "exact_analytic": None,
            "shared_learned": self.final_shared,
            "prefix_stagewise": self.final_prefix,
            "balanced_seen_stagewise": self.final_balanced,
            "transported_shared": self.final_transported,
        }


def config_from_json_value(value: object) -> FourierRecurrenceConfig:
    if not isinstance(value, dict):
        raise TypeError("Fourier experiment_config must be a JSON object")
    raw = cast(dict[str, object], value)
    roots: dict[str, str] = {}
    for name in (
        "initialization_root_seed_hex",
        "training_root_seed_hex",
        "evaluation_root_seed_hex",
    ):
        item = raw.get(name)
        if not isinstance(item, str):
            raise TypeError(f"Fourier experiment_config.{name} must be a string")
        roots[name] = item
    integers: dict[str, int] = {}
    for name in (
        "steps",
        "training_examples_per_length",
        "evaluation_examples_per_length",
    ):
        item = raw.get(name)
        if not isinstance(item, int):
            raise TypeError(f"Fourier experiment_config.{name} must be an integer")
        integers[name] = item
    learning_rate = raw.get("learning_rate")
    if not isinstance(learning_rate, int | float):
        raise TypeError("Fourier experiment_config.learning_rate must be numeric")
    lengths: dict[str, tuple[int, ...]] = {}
    for name in ("training_lengths", "evaluation_lengths"):
        item = raw.get(name)
        if not isinstance(item, list):
            raise TypeError(f"Fourier experiment_config.{name} must be a list")
        elements = cast(list[object], item)
        if any(not isinstance(element, int) for element in elements):
            raise TypeError(f"Fourier experiment_config.{name} must contain integers")
        lengths[name] = tuple(cast(list[int], elements))
    return FourierRecurrenceConfig(
        initialization_root_seed_hex=roots["initialization_root_seed_hex"],
        training_root_seed_hex=roots["training_root_seed_hex"],
        evaluation_root_seed_hex=roots["evaluation_root_seed_hex"],
        steps=integers["steps"],
        learning_rate=float(learning_rate),
        training_lengths=lengths["training_lengths"],
        evaluation_lengths=lengths["evaluation_lengths"],
        training_examples_per_length=integers["training_examples_per_length"],
        evaluation_examples_per_length=integers["evaluation_examples_per_length"],
    )


def derive_seed(root_hex: str, domain: str) -> int:
    validate_seed_root_hex(root_hex)
    digest = hashlib.sha3_256(
        b"factored-complex-fourier-recurrence/v1\0"
        + domain.encode("utf-8")
        + b"\0"
        + bytes.fromhex(root_hex)
    ).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


def load_or_elect_roots(replay_path: Path | None) -> tuple[dict[str, str], str]:
    if replay_path is None:
        return fresh_named_seed_roots(ROOT_NAMES), SEED_PROVENANCE
    raw = cast(object, json.loads(replay_path.read_text(encoding="utf-8")))
    if not isinstance(raw, dict):
        raise TypeError("Fourier replay record must be a JSON object")
    record = cast(dict[str, object], raw)
    roots_value = record.get("seed_roots")
    if not isinstance(roots_value, dict):
        raise TypeError("Fourier replay record is missing seed_roots")
    raw_roots = cast(dict[object, object], roots_value)
    if set(raw_roots) != set(ROOT_NAMES):
        raise ValueError("Fourier replay roots use an unknown schema")
    roots: dict[str, str] = {}
    for name in ROOT_NAMES:
        value = raw_roots[name]
        if not isinstance(value, str):
            raise TypeError(f"Fourier replay root {name} must be a string")
        validate_seed_root_hex(value)
        roots[name] = value
    return roots, f"explicit replay from {replay_path.resolve()}"


def complex_panel(
    root_hex: str,
    *,
    domain: str,
    examples: int,
    length: int,
    dtype: torch.dtype = torch.complex64,
) -> Tensor:
    if examples < 1:
        raise ValueError("complex panel must contain an example")
    if dtype not in (torch.complex64, torch.complex128):
        raise TypeError("complex panel requires a complex dtype")
    radix2_stage_count(length)
    real_dtype = torch.float32 if dtype == torch.complex64 else torch.float64
    generator = torch.Generator(device="cpu").manual_seed(
        derive_seed(root_hex, f"{domain}/length-{length}")
    )
    scale = 2.0**-0.5
    return torch.complex(
        torch.randn(examples, length, generator=generator, dtype=real_dtype) * scale,
        torch.randn(examples, length, generator=generator, dtype=real_dtype) * scale,
    )


def panels(
    root_hex: str,
    *,
    domain: str,
    examples: int,
    lengths: tuple[int, ...],
) -> dict[int, Tensor]:
    return {
        length: complex_panel(
            root_hex,
            domain=domain,
            examples=examples,
            length=length,
        )
        for length in lengths
    }


def normalized_transform_loss(predicted: Tensor, target: Tensor) -> Tensor:
    if predicted.shape != target.shape:
        raise ValueError("Fourier prediction and target shapes must match")
    return torch.mean(torch.abs(predicted - target).square()) / predicted.shape[-1]


def cyclic_stage_mappings(
    stage_count: int, *, physical_stages: int
) -> tuple[tuple[int, ...], ...]:
    if not 1 <= stage_count <= physical_stages:
        raise ValueError("logical stages must fit inside cyclic physical stages")
    return tuple(
        tuple((stage + offset) % physical_stages for stage in range(stage_count))
        for offset in range(physical_stages)
    )


def _shared_objective(
    core: ComplexButterflyCore,
    training_panels: dict[int, Tensor],
    targets: dict[int, Tensor],
) -> Tensor:
    losses = tuple(
        normalized_transform_loss(radix2_fft_shared(core, values)[0], targets[length])
        for length, values in training_panels.items()
    )
    return torch.stack(losses).mean()


def _prefix_objective(
    bank: StagewiseComplexButterflyBank,
    training_panels: dict[int, Tensor],
    targets: dict[int, Tensor],
) -> Tensor:
    losses = tuple(
        normalized_transform_loss(
            radix2_fft_stagewise(bank, values)[0],
            targets[length],
        )
        for length, values in training_panels.items()
    )
    return torch.stack(losses).mean()


def _balanced_objective(
    bank: StagewiseComplexButterflyBank,
    training_panels: dict[int, Tensor],
    targets: dict[int, Tensor],
    *,
    trained_stage_count: int,
) -> Tensor:
    losses: list[Tensor] = []
    for length, values in training_panels.items():
        for mapping in cyclic_stage_mappings(
            radix2_stage_count(length),
            physical_stages=trained_stage_count,
        ):
            losses.append(
                normalized_transform_loss(
                    radix2_fft_stagewise(
                        bank,
                        values,
                        physical_stage_mapping=mapping,
                    )[0],
                    targets[length],
                )
            )
    return torch.stack(losses).sum() / len(training_panels)


def _optimizer_step(
    optimizer: torch.optim.Optimizer,
    objective: Tensor,
) -> None:
    optimizer.zero_grad(set_to_none=True)
    objective.backward()
    optimizer.step()


def _clone_model_state(model: LearnedFourierModel) -> dict[str, Tensor]:
    return {name: value.detach().clone() for name, value in model.state_dict().items()}


def _record_objective_and_step(
    *,
    name: str,
    model: LearnedFourierModel,
    objective: Tensor,
    optimizer: torch.optim.Optimizer,
    step: int,
    loss_lists: dict[str, list[float]],
    best_losses: dict[str, float],
    best_steps: dict[str, int],
    best_states: dict[str, dict[str, Tensor]],
) -> None:
    loss = float(objective.detach())
    loss_lists[name].append(loss)
    if loss < best_losses[name]:
        best_losses[name] = loss
        best_steps[name] = step
        best_states[name] = _clone_model_state(model)
    _optimizer_step(optimizer, objective)


def train_fourier_recurrence(
    config: FourierRecurrenceConfig,
) -> FourierTrainingOutcome:
    training_panels = panels(
        config.training_root_seed_hex,
        domain="training-input",
        examples=config.training_examples_per_length,
        lengths=config.training_lengths,
    )
    targets = {
        length: direct_dft(values, output_dtype=torch.complex128).to(values.dtype)
        for length, values in training_panels.items()
    }
    shared = ComplexButterflyCore(seed=config.shared_initialization_seed)
    prefix = StagewiseComplexButterflyBank(
        config.maximum_stage_count,
        seed=config.stagewise_initialization_seed,
    )
    balanced = StagewiseComplexButterflyBank(
        config.maximum_stage_count,
        seed=config.stagewise_initialization_seed,
    )
    optimizers = {
        "shared_learned": torch.optim.Adam(
            shared.parameters(), lr=config.learning_rate
        ),
        "prefix_stagewise": torch.optim.Adam(
            prefix.parameters(), lr=config.learning_rate
        ),
        "balanced_seen_stagewise": torch.optim.Adam(
            balanced.parameters(), lr=config.learning_rate
        ),
    }
    loss_lists: dict[str, list[float]] = {name: [] for name in optimizers}
    best_losses = {name: float("inf") for name in TRAINED_MODEL_NAMES}
    best_steps = {name: -1 for name in TRAINED_MODEL_NAMES}
    best_states: dict[str, dict[str, Tensor]] = {}
    for step in range(config.steps):
        _record_objective_and_step(
            name="shared_learned",
            model=shared,
            objective=_shared_objective(shared, training_panels, targets),
            optimizer=optimizers["shared_learned"],
            step=step,
            loss_lists=loss_lists,
            best_losses=best_losses,
            best_steps=best_steps,
            best_states=best_states,
        )
        _record_objective_and_step(
            name="prefix_stagewise",
            model=prefix,
            objective=_prefix_objective(prefix, training_panels, targets),
            optimizer=optimizers["prefix_stagewise"],
            step=step,
            loss_lists=loss_lists,
            best_losses=best_losses,
            best_steps=best_steps,
            best_states=best_states,
        )
        _record_objective_and_step(
            name="balanced_seen_stagewise",
            model=balanced,
            objective=_balanced_objective(
                balanced,
                training_panels,
                targets,
                trained_stage_count=config.trained_stage_count,
            ),
            optimizer=optimizers["balanced_seen_stagewise"],
            step=step,
            loss_lists=loss_lists,
            best_losses=best_losses,
            best_steps=best_steps,
            best_states=best_states,
        )
    selected_shared = deepcopy(shared)
    selected_shared.load_state_dict(best_states["shared_learned"])
    selected_prefix = deepcopy(prefix)
    selected_prefix.load_state_dict(best_states["prefix_stagewise"])
    selected_balanced = deepcopy(balanced)
    selected_balanced.load_state_dict(best_states["balanced_seen_stagewise"])
    selected_transported = transport_shared_core(
        selected_shared,
        maximum_stages=config.maximum_stage_count,
    )
    final_transported = transport_shared_core(
        shared,
        maximum_stages=config.maximum_stage_count,
    )
    return FourierTrainingOutcome(
        shared=selected_shared,
        prefix=selected_prefix,
        balanced=selected_balanced,
        transported=selected_transported,
        final_shared=shared,
        final_prefix=prefix,
        final_balanced=balanced,
        final_transported=final_transported,
        losses={name: tuple(values) for name, values in loss_lists.items()},
        best_preupdate_losses=best_losses,
        best_preupdate_steps=best_steps,
    )


@torch.no_grad()
def evaluate_training_objectives(
    models: dict[str, LearnedFourierModel],
    config: FourierRecurrenceConfig,
) -> dict[str, float]:
    if set(models) != set(TRAINED_MODEL_NAMES):
        raise ValueError("training-objective model set differs")
    training_panels = panels(
        config.training_root_seed_hex,
        domain="training-input",
        examples=config.training_examples_per_length,
        lengths=config.training_lengths,
    )
    targets = {
        length: direct_dft(values, output_dtype=torch.complex128).to(values.dtype)
        for length, values in training_panels.items()
    }
    shared = models["shared_learned"]
    prefix = models["prefix_stagewise"]
    balanced = models["balanced_seen_stagewise"]
    if not isinstance(shared, ComplexButterflyCore):
        raise TypeError("shared training-objective model has the wrong type")
    if not isinstance(prefix, StagewiseComplexButterflyBank) or not isinstance(
        balanced, StagewiseComplexButterflyBank
    ):
        raise TypeError("stagewise training-objective model has the wrong type")
    return {
        "shared_learned": float(
            _shared_objective(shared, training_panels, targets).detach()
        ),
        "prefix_stagewise": float(
            _prefix_objective(prefix, training_panels, targets).detach()
        ),
        "balanced_seen_stagewise": float(
            _balanced_objective(
                balanced,
                training_panels,
                targets,
                trained_stage_count=config.trained_stage_count,
            ).detach()
        ),
    }


def _forward_trace(
    model: LearnedFourierModel | None,
    values: Tensor,
) -> tuple[Tensor, tuple[Tensor, ...]]:
    if model is None:
        return radix2_fft_exact_trace(values)
    if isinstance(model, ComplexButterflyCore):
        return radix2_fft_shared(model, values)
    return radix2_fft_stagewise(model, values)


def _inverse(
    model: LearnedFourierModel | None,
    values: Tensor,
) -> Tensor:
    if model is None:
        return radix2_ifft_exact(values)
    if isinstance(model, ComplexButterflyCore):
        return radix2_ifft_shared(model, values)
    return radix2_ifft_stagewise(model, values)


def _error_metrics(predicted: Tensor, target: Tensor) -> dict[str, float]:
    error = predicted - target
    target_energy = torch.sum(torch.abs(target).square())
    return {
        "mse": float(torch.mean(torch.abs(error).square())),
        "maximum_absolute_error": float(torch.max(torch.abs(error))),
        "relative_l2": float(
            torch.sqrt(torch.sum(torch.abs(error).square()) / target_energy)
        ),
    }


@torch.no_grad()
def evaluate_fourier_model(
    model: LearnedFourierModel | None,
    left: Tensor,
    right: Tensor,
) -> dict[str, object]:
    target, target_trace = radix2_fft_exact_trace(left)
    external_target = direct_dft(left, output_dtype=torch.complex128)
    predicted, predicted_trace = _forward_trace(model, left)
    inverse_from_oracle = _inverse(model, external_target.to(left.dtype))
    roundtrip = _inverse(model, predicted)
    predicted_convolution = _inverse(
        model,
        _forward_trace(model, left)[0] * _forward_trace(model, right)[0],
    )
    direct_convolution = direct_circular_convolution(left, right)
    input_energy = torch.sum(torch.abs(left).square(), dim=-1)
    transformed_energy = torch.sum(torch.abs(predicted).square(), dim=-1)
    parseval_relative = torch.abs(
        transformed_energy - left.shape[-1] * input_energy
    ) / (left.shape[-1] * input_energy)
    return {
        "forward_vs_factored_oracle": _error_metrics(predicted, target),
        "forward_vs_external_dft": _error_metrics(predicted, external_target),
        "factored_oracle_vs_external_dft": _error_metrics(target, external_target),
        "inverse_from_external_dft": _error_metrics(inverse_from_oracle, left),
        "forward_inverse_roundtrip": _error_metrics(roundtrip, left),
        "parseval": {
            "mean_relative_error": float(torch.mean(parseval_relative)),
            "maximum_relative_error": float(torch.max(parseval_relative)),
        },
        "circular_convolution": _error_metrics(
            predicted_convolution,
            direct_convolution,
        ),
        "stagewise_forward_error": [
            _error_metrics(predicted_stage, target_stage)
            for predicted_stage, target_stage in zip(
                predicted_trace,
                target_trace,
                strict=True,
            )
        ],
    }


@torch.no_grad()
def coefficient_metrics(
    model: LearnedFourierModel | None,
    *,
    trained_stage_count: int,
) -> dict[str, object]:
    exact = exact_butterfly_coefficients()
    if model is None:
        return {"maximum_absolute_error": 0.0, "mutable_real_scalars": 0}
    if isinstance(model, ComplexButterflyCore):
        return {
            "maximum_absolute_error": float(
                torch.max(torch.abs(model.coefficients - exact))
            ),
            "mutable_real_scalars": 2 * model.coefficients.numel(),
        }
    per_stage = torch.amax(
        torch.abs(model.coefficients - exact[None, ...]),
        dim=(-2, -1),
    )
    return {
        "maximum_absolute_error_by_stage": per_stage.tolist(),
        "seen_stage_maximum_absolute_error": float(
            torch.max(per_stage[:trained_stage_count])
        ),
        "held_out_stage_maximum_absolute_error": float(
            torch.max(per_stage[trained_stage_count:])
        ),
        "mutable_real_scalars": 2 * model.coefficients.numel(),
    }


def evaluate_fourier_recurrence(
    outcome: FourierTrainingOutcome,
    config: FourierRecurrenceConfig,
) -> dict[str, object]:
    models = outcome.models()
    learned = {name: model for name, model in models.items() if model is not None}
    return evaluate_fourier_models(learned, config)


def evaluate_final_fourier_recurrence(
    outcome: FourierTrainingOutcome,
    config: FourierRecurrenceConfig,
) -> dict[str, object]:
    models = outcome.final_models()
    learned = {name: model for name, model in models.items() if model is not None}
    return evaluate_fourier_models(learned, config)


def restore_fourier_models(
    states_value: object,
    *,
    maximum_stage_count: int,
) -> dict[str, LearnedFourierModel]:
    if not isinstance(states_value, dict):
        raise TypeError("Fourier checkpoint model states must be a mapping")
    states = cast(dict[object, object], states_value)
    if set(states) != set(LEARNED_MODEL_NAMES):
        raise ValueError("Fourier checkpoint model set differs")
    models: dict[str, LearnedFourierModel] = {}
    for name in LEARNED_MODEL_NAMES:
        raw_state = states[name]
        if not isinstance(raw_state, dict):
            raise TypeError(f"Fourier checkpoint state for {name} is not a mapping")
        state = cast(dict[str, Tensor], raw_state)
        model: LearnedFourierModel = (
            ComplexButterflyCore(seed=0)
            if name == "shared_learned"
            else StagewiseComplexButterflyBank(maximum_stage_count, seed=0)
        )
        model.load_state_dict(state)
        models[name] = model
    return models


def evaluate_fourier_models(
    models: dict[str, LearnedFourierModel],
    config: FourierRecurrenceConfig,
) -> dict[str, object]:
    if set(models) != set(LEARNED_MODEL_NAMES):
        raise ValueError("Fourier evaluation model set differs")
    left_panels = panels(
        config.evaluation_root_seed_hex,
        domain="evaluation-left",
        examples=config.evaluation_examples_per_length,
        lengths=config.evaluation_lengths,
    )
    right_panels = panels(
        config.evaluation_root_seed_hex,
        domain="evaluation-right",
        examples=config.evaluation_examples_per_length,
        lengths=config.evaluation_lengths,
    )
    complete: dict[str, LearnedFourierModel | None] = {
        "exact_analytic": None,
        **models,
    }
    return {
        name: {
            "coefficients": coefficient_metrics(
                model,
                trained_stage_count=config.trained_stage_count,
            ),
            "lengths": {
                str(length): evaluate_fourier_model(
                    model,
                    left_panels[length],
                    right_panels[length],
                )
                for length in config.evaluation_lengths
            },
        }
        for name, model in complete.items()
    }


def butterfly_applications_per_vector(length: int) -> int:
    return length * radix2_stage_count(length) // 2


def resource_accounting(config: FourierRecurrenceConfig) -> dict[str, object]:
    vectors_per_step = config.training_examples_per_length * len(
        config.training_lengths
    )
    applications_per_step = config.training_examples_per_length * sum(
        butterfly_applications_per_vector(length) for length in config.training_lengths
    )
    return {
        "whole_transform_targets_per_step": {
            "shared_learned": vectors_per_step,
            "prefix_stagewise": vectors_per_step,
            "balanced_seen_stagewise": (vectors_per_step * config.trained_stage_count),
        },
        "butterfly_applications_per_step": {
            "shared_learned": applications_per_step,
            "prefix_stagewise": applications_per_step,
            "balanced_seen_stagewise": (
                applications_per_step * config.trained_stage_count
            ),
        },
        "logical_stage_exposure_per_balanced_physical_stage": {
            str(logical_stage): len(config.training_lengths) - logical_stage
            for logical_stage in range(config.trained_stage_count)
        },
        "held_out_physical_stage_training_applications": [
            0
            for _stage in range(
                config.trained_stage_count,
                config.maximum_stage_count,
            )
        ],
    }
