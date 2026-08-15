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

from phase_the_first.typed_program_models import HardTypedWord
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
    proposal_score: float | None
    selector_probes: int
    validation_loss_before: float
    validation_loss_after: float
    accepted: bool


@dataclass(frozen=True)
class TypedControllerResult:
    policy: str
    model: HardTypedWord
    initial_support: tuple[int, ...]
    events: tuple[ControllerEvent, ...]
    optimizer_steps: int
    selector_probes: int

    @property
    def accepted_events(self) -> int:
        return sum(event.accepted for event in self.events)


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
            slots.append((active, (candidate_atom_id, candidate_block)))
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
    """RMS per-example gradient norm for one dormant coherent atom block."""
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
def deletion_loss_increase(
    model: HardTypedWord,
    dataset: RecoveryDataset,
    *,
    family_index: int,
) -> float:
    """Measure the actual retirement intervention: replace one slot by identity."""
    slots = tuple(
        ()
        if index == family_index
        else ((atom_id, model.atom_parameters[index]),)
        for index, atom_id in enumerate(model.support)
    )
    deleted_transition = program_slots_matrix(model.dictionary, slots)
    deleted = apply_transition_depths(dataset.initial, deleted_transition, dataset.depths)
    deleted_loss = torch.mean((deleted - dataset.targets) ** 2)
    return max(0.0, float(deleted_loss) - _loss_value(model, dataset))


def _evidence_proposal(
    model: HardTypedWord,
    probe_dataset: RecoveryDataset,
    rejected: set[tuple[int, int]],
) -> tuple[int, int, float, int]:
    deletion_costs = tuple(
        deletion_loss_increase(model, probe_dataset, family_index=index)
        for index in range(len(model.support))
    )
    scored: list[tuple[float, int, int]] = []
    probes = 0
    for family_index, family in enumerate(model.dictionary.family_names):
        active_atom_id = model.support[family_index]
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
            score = birth / (deletion_costs[family_index] + 1.0e-15)
            scored.append((score, family_index, atom.atom_id))
    if not scored:
        raise RuntimeError("typed controller exhausted all legal replacement proposals")
    score, family_index, atom_id = max(scored)
    return family_index, atom_id, score, probes


def _random_proposal(
    model: HardTypedWord,
    generator: torch.Generator,
) -> tuple[int, int]:
    family_index = int(torch.randint(len(model.support), (), generator=generator))
    family = model.dictionary.family_names[family_index]
    candidates = tuple(
        atom.atom_id
        for atom in model.dictionary.legal_atoms_in_family(family)
        if atom.atom_id != model.support[family_index]
    )
    candidate_index = int(torch.randint(len(candidates), (), generator=generator))
    return family_index, candidates[candidate_index]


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
    """Run evidence-guided typed CML or its random-proposal control."""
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
    random_generator = torch.Generator(device="cpu").manual_seed(
        derive_seed(controller_root_seed_hex, "random-controller-proposals")
    )
    for event_index in range(config.event_count):
        if policy == "typed_cml":
            family_index, candidate, score, probes = _evidence_proposal(
                model, probe_dataset, rejected
            )
        else:
            family_index, candidate = _random_proposal(model, random_generator)
            score = None
            probes = 0
        selector_probes += probes
        retired = model.support[family_index]
        before = _loss_value(model, validation_dataset)
        parameter_snapshot = model.atom_parameters.detach().clone()
        support_snapshot = model.support
        optimizer_snapshot = copy.deepcopy(optimizer.state_dict())
        _replace_atom(
            model,
            optimizer,
            family_index=family_index,
            atom_id=candidate,
        )
        _fit_steps(
            model,
            training_dataset,
            optimizer,
            steps=config.probation_steps,
        )
        after = _loss_value(model, validation_dataset)
        accepted = after + config.minimum_improvement < before
        if not accepted:
            model.support = support_snapshot
            with torch.no_grad():
                model.atom_parameters.copy_(parameter_snapshot)
            optimizer.load_state_dict(optimizer_snapshot)
            rejected.add((retired, candidate))
        events.append(
            ControllerEvent(
                event_index=event_index,
                retired_atom_id=retired,
                proposed_atom_id=candidate,
                proposal_score=score,
                selector_probes=probes,
                validation_loss_before=before,
                validation_loss_after=after,
                accepted=accepted,
            )
        )
    _fit_steps(model, training_dataset, optimizer, steps=config.final_steps)
    optimizer_steps = (
        config.initial_steps
        + config.event_count * config.probation_steps
        + config.final_steps
    )
    return TypedControllerResult(
        policy=policy,
        model=model,
        initial_support=initial_support,
        events=tuple(events),
        optimizer_steps=optimizer_steps,
        selector_probes=selector_probes,
    )
