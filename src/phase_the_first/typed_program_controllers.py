"""Sparse controller policies for typed recurrent program recovery.

The typed controller carries six live atom blocks and uses exact deletion plus
zero-gate birth probes. The random control has the same live allocation and
probation mechanics but replaces the evidence-guided proposal with a uniform
one. Dense and scalar-coordinate controls are separate model classes.

Author: Carter Schonwald
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import cast

import torch
from torch import Tensor

from phase_the_first.typed_program_models import (
    DenseTypedWord,
    HardTypedWord,
    MatchedRecurrentMLP,
    ScalarCoordinateKey,
    ScalarCoordinateWord,
)
from phase_the_first.typed_program_recovery import (
    RecoveryDataset,
    TypedProgramDictionary,
    apply_transition_depths,
    derive_seed,
    program_slots_matrix,
)


@dataclass(frozen=True)
class SparseFitConfig:
    initial_steps: int = 200
    probation_steps: int = 100
    final_steps: int = 200
    event_count: int = 12
    learning_rate: float = 2.0e-2
    minimum_improvement: float = 0.0
    exhaustive_swap_diagnostics: bool = False

    def __post_init__(self) -> None:
        if min(
            self.initial_steps,
            self.probation_steps,
            self.final_steps,
            self.event_count,
        ) < 0:
            raise ValueError("sparse fit step and event counts cannot be negative")
        if self.learning_rate <= 0.0:
            raise ValueError("sparse fit learning rate must be positive")
        if self.minimum_improvement < 0.0:
            raise ValueError("minimum improvement cannot be negative")


@dataclass(frozen=True)
class ControllerEvent:
    event_index: int
    retired_atom_id: int
    proposed_atom_id: int
    birth_score: float | None
    deletion_loss_delta: float | None
    selector_probes: int
    validation_loss_before: float
    incumbent_validation_loss_after: float
    validation_loss_after: float
    paired_improvement: float
    diagnostic_candidate_trials: int
    selected_candidate_rank: int | None
    oracle_retired_atom_id: int | None
    oracle_proposed_atom_id: int | None
    oracle_paired_improvement: float | None
    accepted: bool


@dataclass(frozen=True)
class TypedControllerResult:
    policy: str
    model: HardTypedWord
    initial_support: tuple[int, ...]
    events: tuple[ControllerEvent, ...]
    optimizer_steps: int
    selector_probes: int
    attempted_optimizer_steps: int
    branch_optimizer_steps: int
    candidate_branch_trials: int
    birth_vjp_evaluations: int
    deletion_interventions: int
    probe_target_queries: int
    admission_target_queries: int
    training_target_exposures: int
    retained_training_target_exposures: int

    @property
    def accepted_events(self) -> int:
        return sum(event.accepted for event in self.events)


@dataclass(frozen=True)
class ContinuousFitConfig:
    steps: int = 1_000
    learning_rate: float = 2.0e-2
    group_shrinkage: float = 0.0

    def __post_init__(self) -> None:
        if self.steps < 0:
            raise ValueError("continuous fit steps cannot be negative")
        if self.learning_rate <= 0.0:
            raise ValueError("continuous fit learning rate must be positive")
        if self.group_shrinkage < 0.0:
            raise ValueError("group shrinkage cannot be negative")


@dataclass(frozen=True)
class ScalarCMLConfig:
    initial_steps: int = 200
    collection_steps: int = 50
    final_steps: int = 200
    event_count: int = 24
    candidate_probe_count: int = 16
    learning_rate: float = 2.0e-2
    protection_events: int = 2
    keep_epsilon: float = 1.0e-4

    def __post_init__(self) -> None:
        if min(
            self.initial_steps,
            self.collection_steps,
            self.final_steps,
            self.event_count,
            self.candidate_probe_count,
            self.protection_events,
        ) < 0:
            raise ValueError("scalar CML counts cannot be negative")
        if self.candidate_probe_count < 1:
            raise ValueError("scalar CML must probe at least one candidate")
        if self.learning_rate <= 0.0 or self.keep_epsilon <= 0.0:
            raise ValueError("scalar CML learning and keep scales must be positive")


@dataclass(frozen=True)
class ScalarControllerEvent:
    event_index: int
    retired_coordinate: ScalarCoordinateKey
    proposed_coordinate: ScalarCoordinateKey
    keep_score: float
    birth_score: float
    selector_probes: int
    proposed_illegal_signature: bool


@dataclass(frozen=True)
class ScalarControllerResult:
    model: ScalarCoordinateWord
    initial_support: tuple[ScalarCoordinateKey, ...]
    events: tuple[ScalarControllerEvent, ...]
    optimizer_steps: int
    selector_probes: int


def initial_typed_support(
    dictionary: TypedProgramDictionary,
    *,
    support_root_seed_hex: str,
) -> tuple[int, ...]:
    """Select one replayable random legal atom in each family."""
    generator = torch.Generator(device="cpu").manual_seed(
        derive_seed(support_root_seed_hex, "initial-typed-support")
    )
    support: list[int] = []
    for family in dictionary.family_names:
        atoms = dictionary.legal_atoms_in_family(family)
        index = int(torch.randint(len(atoms), (), generator=generator))
        support.append(atoms[index].atom_id)
    return tuple(support)


def _fit_steps(
    model: HardTypedWord,
    dataset: RecoveryDataset,
    optimizer: torch.optim.Adam,
    *,
    steps: int,
) -> None:
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = model.loss(dataset)
        loss.backward()
        optimizer.step()


def fit_dense_typed(
    model: DenseTypedWord,
    dataset: RecoveryDataset,
    *,
    config: ContinuousFitConfig,
) -> None:
    """Fit dense Adam, optionally applying radial block shrinkage each step."""
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    for _ in range(config.steps):
        optimizer.zero_grad(set_to_none=True)
        model.loss(dataset).backward()
        optimizer.step()
        if config.group_shrinkage > 0.0:
            threshold = config.learning_rate * config.group_shrinkage
            with torch.no_grad():
                norms = torch.sqrt(
                    torch.sum(model.atom_parameters.square(), dim=-1, keepdim=True)
                )
                scale = torch.clamp(1.0 - threshold / norms.clamp_min(1.0e-30), min=0.0)
                model.atom_parameters.mul_(scale)


def fit_matched_mlp(
    model: MatchedRecurrentMLP,
    dataset: RecoveryDataset,
    *,
    config: ContinuousFitConfig,
) -> None:
    if config.group_shrinkage != 0.0:
        raise ValueError("group shrinkage is defined only for typed atom blocks")
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    for _ in range(config.steps):
        optimizer.zero_grad(set_to_none=True)
        model.loss(dataset).backward()
        optimizer.step()


@torch.no_grad()
def _loss_value(model: HardTypedWord, dataset: RecoveryDataset) -> float:
    return float(model.loss(dataset))


def _reset_optimizer_row(optimizer: torch.optim.Adam, row: int) -> None:
    for state in optimizer.state.values():
        if not isinstance(state, dict):
            continue
        typed_state = cast(dict[str, object], state)
        for name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            value = typed_state.get(name)
            if isinstance(value, Tensor) and value.ndim == 2:
                value[row].zero_()


def _replace_atom(
    model: HardTypedWord,
    optimizer: torch.optim.Adam,
    *,
    family_index: int,
    atom_id: int,
) -> None:
    support = list(model.support)
    support[family_index] = atom_id
    model.support = tuple(support)
    with torch.no_grad():
        model.atom_parameters[family_index].zero_()
    _reset_optimizer_row(optimizer, family_index)


def _slots_with_candidate(
    model: HardTypedWord,
    *,
    family_index: int,
    candidate_atom_id: int,
    candidate_block: Tensor,
) -> tuple[tuple[tuple[int, Tensor], ...], ...]:
    slots: list[tuple[tuple[int, Tensor], ...]] = []
    for index, atom_id in enumerate(model.support):
        active = (atom_id, model.atom_parameters[index].detach())
        if index == family_index:
            slots.append(((candidate_atom_id, candidate_block),))
        else:
            slots.append((active,))
    return tuple(slots)


def zero_gate_birth_score(
    model: HardTypedWord,
    dataset: RecoveryDataset,
    *,
    family_index: int,
    candidate_atom_id: int,
) -> float:
    """RMS candidate-block gradient in the actual one-for-one swap context."""
    squared_norms: list[Tensor] = []
    for sample_index in range(dataset.initial.shape[0]):
        candidate_block = torch.zeros(2, dtype=torch.float64, requires_grad=True)
        transition = program_slots_matrix(
            model.dictionary,
            _slots_with_candidate(
                model,
                family_index=family_index,
                candidate_atom_id=candidate_atom_id,
                candidate_block=candidate_block,
            ),
        )
        initial = dataset.initial[sample_index : sample_index + 1]
        depth = dataset.depths[sample_index : sample_index + 1]
        target = dataset.targets[sample_index : sample_index + 1]
        loss = torch.mean((apply_transition_depths(initial, transition, depth) - target) ** 2)
        gradient = torch.autograd.grad(loss, candidate_block)[0]
        squared_norms.append(torch.sum(gradient.square()))
    return math.sqrt(float(torch.stack(squared_norms).mean()))


@torch.no_grad()
def deletion_loss_delta(
    model: HardTypedWord,
    dataset: RecoveryDataset,
    *,
    family_index: int,
) -> float:
    """Signed loss change from the actual identity-replacement intervention."""
    slots = tuple(
        ()
        if index == family_index
        else ((atom_id, model.atom_parameters[index]),)
        for index, atom_id in enumerate(model.support)
    )
    deleted_transition = program_slots_matrix(model.dictionary, slots)
    deleted = apply_transition_depths(dataset.initial, deleted_transition, dataset.depths)
    deleted_loss = torch.mean((deleted - dataset.targets) ** 2)
    return float(deleted_loss) - _loss_value(model, dataset)


def deletion_loss_increase(
    model: HardTypedWord,
    dataset: RecoveryDataset,
    *,
    family_index: int,
) -> float:
    """Nonnegative compatibility view of the signed deletion intervention."""
    return max(
        0.0,
        deletion_loss_delta(model, dataset, family_index=family_index),
    )


def _evidence_proposal(
    model: HardTypedWord,
    probe_dataset: RecoveryDataset,
    rejected: set[tuple[int, int]],
) -> tuple[int, int, float, float, int]:
    deletion_deltas = tuple(
        deletion_loss_delta(model, probe_dataset, family_index=index)
        for index in range(len(model.support))
    )
    family_order = sorted(
        range(len(model.support)), key=lambda index: deletion_deltas[index]
    )
    for family_index in family_order:
        family = model.dictionary.family_names[family_index]
        active_atom_id = model.support[family_index]
        scored: list[tuple[float, int]] = []
        probes = 0
        for atom in model.dictionary.legal_atoms_in_family(family):
            key = (active_atom_id, atom.atom_id)
            if atom.atom_id == active_atom_id or key in rejected:
                continue
            birth = zero_gate_birth_score(
                model,
                probe_dataset,
                family_index=family_index,
                candidate_atom_id=atom.atom_id,
            )
            probes += 1
            scored.append((birth, atom.atom_id))
        if scored:
            birth_score, atom_id = max(scored)
            return (
                family_index,
                atom_id,
                birth_score,
                deletion_deltas[family_index],
                probes,
            )
    raise RuntimeError("typed controller exhausted all legal replacement proposals")


def _random_proposal(
    model: HardTypedWord,
    generator: torch.Generator,
    rejected: set[tuple[int, int]],
) -> tuple[int, int]:
    candidates = tuple(
        (family_index, atom.atom_id)
        for family_index, family in enumerate(model.dictionary.family_names)
        for atom in model.dictionary.legal_atoms_in_family(family)
        if atom.atom_id != model.support[family_index]
        and (model.support[family_index], atom.atom_id) not in rejected
    )
    if not candidates:
        raise RuntimeError("random controller exhausted all legal replacement proposals")
    candidate_index = int(torch.randint(len(candidates), (), generator=generator))
    return candidates[candidate_index]


def _clone_training_branch(
    model: HardTypedWord,
    optimizer: torch.optim.Adam,
) -> tuple[HardTypedWord, torch.optim.Adam]:
    branch_model = copy.deepcopy(model)
    branch_optimizer = torch.optim.Adam(branch_model.parameters())
    branch_optimizer.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    return branch_model, branch_optimizer


def _one_swap_candidates(model: HardTypedWord) -> tuple[tuple[int, int], ...]:
    return tuple(
        (family_index, atom.atom_id)
        for family_index, family in enumerate(model.dictionary.family_names)
        for atom in model.dictionary.legal_atoms_in_family(family)
        if atom.atom_id != model.support[family_index]
    )


def run_typed_controller(
    dictionary: TypedProgramDictionary,
    training_dataset: RecoveryDataset,
    validation_dataset: RecoveryDataset,
    probe_dataset: RecoveryDataset,
    *,
    training_root_seed_hex: str,
    support_root_seed_hex: str,
    controller_root_seed_hex: str,
    config: SparseFitConfig,
    policy: str,
) -> TypedControllerResult:
    """Run the evidence-guided typed atom controller or its random control."""
    if policy not in ("typed_cml", "random_birth_death"):
        raise ValueError("unknown typed sparse controller policy")
    initial_support = initial_typed_support(
        dictionary, support_root_seed_hex=support_root_seed_hex
    )
    model = HardTypedWord(
        dictionary,
        initial_support,
        training_root_seed_hex=training_root_seed_hex,
    )
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.learning_rate
    )
    _fit_steps(model, training_dataset, optimizer, steps=config.initial_steps)
    events: list[ControllerEvent] = []
    rejected: set[tuple[int, int]] = set()
    selector_probes = 0
    candidate_branch_trials = 0
    random_generator = torch.Generator(device="cpu").manual_seed(
        derive_seed(controller_root_seed_hex, "random-controller-proposals")
    )
    for event_index in range(config.event_count):
        if policy == "typed_cml":
            family_index, candidate, birth, deletion_delta, probes = _evidence_proposal(
                model, probe_dataset, rejected
            )
        else:
            family_index, candidate = _random_proposal(
                model, random_generator, rejected
            )
            birth = None
            deletion_delta = None
            probes = 0
        selector_probes += probes
        retired = model.support[family_index]
        support_before_event = model.support
        before = _loss_value(model, validation_dataset)
        incumbent_model, incumbent_optimizer = _clone_training_branch(
            model, optimizer
        )
        _fit_steps(
            incumbent_model,
            training_dataset,
            incumbent_optimizer,
            steps=config.probation_steps,
        )
        incumbent_after = _loss_value(incumbent_model, validation_dataset)
        trial_candidates = (
            _one_swap_candidates(model)
            if config.exhaustive_swap_diagnostics
            else ((family_index, candidate),)
        )
        candidate_branch_trials += len(trial_candidates)
        trials: list[
            tuple[
                float,
                int,
                int,
                HardTypedWord,
                torch.optim.Adam,
            ]
        ] = []
        for trial_family_index, trial_candidate in trial_candidates:
            trial_model, trial_optimizer = _clone_training_branch(
                model, optimizer
            )
            _replace_atom(
                trial_model,
                trial_optimizer,
                family_index=trial_family_index,
                atom_id=trial_candidate,
            )
            _fit_steps(
                trial_model,
                training_dataset,
                trial_optimizer,
                steps=config.probation_steps,
            )
            trials.append(
                (
                    _loss_value(trial_model, validation_dataset),
                    trial_family_index,
                    trial_candidate,
                    trial_model,
                    trial_optimizer,
                )
            )
        ordered_trials = sorted(
            trials, key=lambda trial: (trial[0], trial[1], trial[2])
        )
        selected_rank, selected_trial = next(
            (rank, trial)
            for rank, trial in enumerate(ordered_trials, start=1)
            if trial[1:3] == (family_index, candidate)
        )
        candidate_after = selected_trial[0]
        candidate_model = selected_trial[3]
        candidate_optimizer = selected_trial[4]
        paired_improvement = incumbent_after - candidate_after
        accepted = paired_improvement > config.minimum_improvement
        if accepted:
            model, optimizer = candidate_model, candidate_optimizer
        else:
            model, optimizer = incumbent_model, incumbent_optimizer
            rejected.add((retired, candidate))
        events.append(
            ControllerEvent(
                event_index=event_index,
                retired_atom_id=retired,
                proposed_atom_id=candidate,
                birth_score=birth,
                deletion_loss_delta=deletion_delta,
                selector_probes=probes,
                validation_loss_before=before,
                incumbent_validation_loss_after=incumbent_after,
                validation_loss_after=candidate_after,
                paired_improvement=paired_improvement,
                diagnostic_candidate_trials=(
                    len(trial_candidates) - 1
                    if config.exhaustive_swap_diagnostics
                    else 0
                ),
                selected_candidate_rank=(
                    selected_rank if config.exhaustive_swap_diagnostics else None
                ),
                oracle_retired_atom_id=(
                    support_before_event[ordered_trials[0][1]]
                    if config.exhaustive_swap_diagnostics
                    else None
                ),
                oracle_proposed_atom_id=(
                    ordered_trials[0][2]
                    if config.exhaustive_swap_diagnostics
                    else None
                ),
                oracle_paired_improvement=(
                    incumbent_after - ordered_trials[0][0]
                    if config.exhaustive_swap_diagnostics
                    else None
                ),
                accepted=accepted,
            )
        )
    _fit_steps(model, training_dataset, optimizer, steps=config.final_steps)
    retained_optimizer_steps = (
        config.initial_steps
        + config.event_count * config.probation_steps
        + config.final_steps
    )
    branch_optimizer_steps = (
        config.event_count + candidate_branch_trials
    ) * config.probation_steps
    attempted_optimizer_steps = (
        config.initial_steps + branch_optimizer_steps + config.final_steps
    )
    probe_samples = int(probe_dataset.initial.shape[0])
    admission_samples = int(validation_dataset.initial.shape[0])
    training_samples = int(training_dataset.initial.shape[0])
    deletion_interventions = (
        len(model.support) * config.event_count if policy == "typed_cml" else 0
    )
    birth_vjp_evaluations = selector_probes * probe_samples
    return TypedControllerResult(
        policy=policy,
        model=model,
        initial_support=initial_support,
        events=tuple(events),
        optimizer_steps=retained_optimizer_steps,
        selector_probes=selector_probes,
        attempted_optimizer_steps=attempted_optimizer_steps,
        branch_optimizer_steps=branch_optimizer_steps,
        candidate_branch_trials=candidate_branch_trials,
        birth_vjp_evaluations=birth_vjp_evaluations,
        deletion_interventions=deletion_interventions,
        probe_target_queries=(
            birth_vjp_evaluations + deletion_interventions * probe_samples
        ),
        admission_target_queries=(
            (2 * config.event_count + candidate_branch_trials)
            * admission_samples
        ),
        training_target_exposures=attempted_optimizer_steps * training_samples,
        retained_training_target_exposures=(
            retained_optimizer_steps * training_samples
        ),
    )


def initial_scalar_support(
    dictionary: TypedProgramDictionary,
    *,
    support_root_seed_hex: str,
    live_count: int = 12,
) -> tuple[ScalarCoordinateKey, ...]:
    ambient = tuple(
        (atom.atom_id, coordinate)
        for atom in dictionary.atoms
        for coordinate in (0, 1)
    )
    if not 0 < live_count <= len(ambient):
        raise ValueError("scalar live count must fit inside the ambient coordinates")
    generator = torch.Generator(device="cpu").manual_seed(
        derive_seed(support_root_seed_hex, "initial-scalar-support")
    )
    indices = torch.randperm(len(ambient), generator=generator)[:live_count]
    return tuple(ambient[int(index)] for index in indices)


def zero_gate_scalar_birth_score(
    model: ScalarCoordinateWord,
    dataset: RecoveryDataset,
    *,
    candidate: ScalarCoordinateKey,
) -> float:
    squared: list[Tensor] = []
    for sample_index in range(dataset.initial.shape[0]):
        candidate_value = torch.zeros((), dtype=torch.float64, requires_grad=True)
        transition = model.transition_matrix_with_candidate(candidate, candidate_value)
        prediction = apply_transition_depths(
            dataset.initial[sample_index : sample_index + 1],
            transition,
            dataset.depths[sample_index : sample_index + 1],
        )
        loss = torch.mean(
            (prediction - dataset.targets[sample_index : sample_index + 1]) ** 2
        )
        gradient = torch.autograd.grad(loss, candidate_value)[0]
        squared.append(gradient.square())
    return math.sqrt(float(torch.stack(squared).mean()))


class _ContributionRing:
    """Four-event newest-aligned Hamming energy history for live scalars."""

    _kernel = torch.tensor(
        (0.0471, 0.4529, 0.4529, 0.0471), dtype=torch.float64
    )

    def __init__(self, live_count: int) -> None:
        self._events = torch.full((4, live_count), math.exp(-30.0), dtype=torch.float64)
        self._head = 0

    def write_energy(self, gradient_energy: Tensor) -> None:
        if gradient_energy.shape != (self._events.shape[1],):
            raise ValueError("contribution event has the wrong live width")
        if bool(torch.any(gradient_energy < 0.0)):
            raise ValueError("contribution energy cannot be negative")
        self._events[self._head % 4].copy_(
            gradient_energy.detach() + math.exp(-30.0)
        )
        self._head += 1

    def square_root_estimate(self) -> Tensor:
        newest = (self._head - 1) % 4
        ordered = torch.stack(
            tuple(self._events[(newest - offset) % 4] for offset in range(4))
        )
        return torch.sqrt(torch.sum(self._kernel[:, None] * ordered, dim=0))

    def reset_coordinate(self, index: int) -> None:
        self._events[:, index].fill_(math.exp(-30.0))


def _fit_scalar_steps(
    model: ScalarCoordinateWord,
    dataset: RecoveryDataset,
    optimizer: torch.optim.Adam,
    ring: _ContributionRing,
    *,
    steps: int,
) -> None:
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        model.loss(dataset).backward()
        gradient = model.scalar_parameters.grad
        if gradient is None:
            raise RuntimeError("scalar CML parameter gradient is missing")
        ring.write_energy(scalar_per_example_gradient_energy(model, dataset))
        optimizer.step()


def scalar_per_example_gradient_energy(
    model: ScalarCoordinateWord,
    dataset: RecoveryDataset,
) -> Tensor:
    """Return mean-example task-gradient squares for each live scalar."""
    energies: list[Tensor] = []
    for sample_index in range(dataset.initial.shape[0]):
        prediction = model(
            dataset.initial[sample_index : sample_index + 1],
            dataset.depths[sample_index : sample_index + 1],
        )
        loss = torch.mean(
            (prediction - dataset.targets[sample_index : sample_index + 1]) ** 2
        )
        gradient = torch.autograd.grad(loss, model.scalar_parameters)[0]
        energies.append(gradient.square())
    return torch.stack(energies).mean(dim=0)


def _reset_optimizer_coordinate(optimizer: torch.optim.Adam, index: int) -> None:
    for state in optimizer.state.values():
        if not isinstance(state, dict):
            continue
        typed_state = cast(dict[str, object], state)
        for name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            value = typed_state.get(name)
            if isinstance(value, Tensor) and value.ndim == 1:
                value[index].zero_()


def run_scalar_cml(
    dictionary: TypedProgramDictionary,
    training_dataset: RecoveryDataset,
    probe_dataset: RecoveryDataset,
    *,
    training_root_seed_hex: str,
    support_root_seed_hex: str,
    controller_root_seed_hex: str,
    config: ScalarCMLConfig,
) -> ScalarControllerResult:
    """Run the scalar-coordinate population control with physical churn."""
    initial_support = initial_scalar_support(
        dictionary, support_root_seed_hex=support_root_seed_hex
    )
    model = ScalarCoordinateWord(
        dictionary,
        initial_support,
        training_root_seed_hex=training_root_seed_hex,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    ring = _ContributionRing(model.mutable_parameter_count)
    _fit_scalar_steps(
        model, training_dataset, optimizer, ring, steps=config.initial_steps
    )
    ages = [config.protection_events] * model.mutable_parameter_count
    ambient = tuple(
        (atom.atom_id, coordinate)
        for atom in dictionary.atoms
        for coordinate in (0, 1)
    )
    generator = torch.Generator(device="cpu").manual_seed(
        derive_seed(controller_root_seed_hex, "scalar-cml-proposals")
    )
    events: list[ScalarControllerEvent] = []
    selector_probes = 0
    for event_index in range(config.event_count):
        _fit_scalar_steps(
            model,
            training_dataset,
            optimizer,
            ring,
            steps=config.collection_steps,
        )
        keep_scores = model.scalar_parameters.detach().abs() * (
            ring.square_root_estimate() + config.keep_epsilon
        )
        eligible = tuple(
            index
            for index, age in enumerate(ages)
            if age >= config.protection_events
        )
        if not eligible:
            raise RuntimeError("scalar CML has no retirement-eligible coordinate")
        retired_index = min(eligible, key=lambda index: float(keep_scores[index]))
        dormant = tuple(key for key in ambient if key not in model.support)
        probe_count = min(config.candidate_probe_count, len(dormant))
        proposal_indices = torch.randperm(
            len(dormant), generator=generator
        )[:probe_count]
        candidates = tuple(dormant[int(index)] for index in proposal_indices)
        scored = tuple(
            (
                zero_gate_scalar_birth_score(
                    model, probe_dataset, candidate=candidate
                ),
                candidate,
            )
            for candidate in candidates
        )
        birth_score, candidate = max(scored)
        retired = model.support[retired_index]
        support = list(model.support)
        support[retired_index] = candidate
        model.support = tuple(support)
        with torch.no_grad():
            model.scalar_parameters[retired_index].zero_()
        _reset_optimizer_coordinate(optimizer, retired_index)
        ring.reset_coordinate(retired_index)
        ages = [age + 1 for age in ages]
        ages[retired_index] = 0
        selector_probes += probe_count
        events.append(
            ScalarControllerEvent(
                event_index=event_index,
                retired_coordinate=retired,
                proposed_coordinate=candidate,
                keep_score=float(keep_scores[retired_index]),
                birth_score=birth_score,
                selector_probes=probe_count,
                proposed_illegal_signature=not dictionary.by_id[candidate[0]].legal,
            )
        )
    _fit_scalar_steps(
        model, training_dataset, optimizer, ring, steps=config.final_steps
    )
    return ScalarControllerResult(
        model=model,
        initial_support=initial_support,
        events=tuple(events),
        optimizer_steps=(
            config.initial_steps
            + config.event_count * config.collection_steps
            + config.final_steps
        ),
        selector_probes=selector_probes,
    )
