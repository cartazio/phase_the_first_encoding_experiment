"""Executable model boundary for typed recurrent program recovery.

This module contains program mechanics, not a controller policy. Sparse CML,
random birth/death, group shrinkage, and dense fitting all operate through the
same family-slot composition operation defined here.

Author: Carter Schonwald
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from phase_the_first.typed_program_recovery import (
    STATE_WIDTH,
    TEACHER_DECAY,
    RecoveryDataset,
    TypedProgramDictionary,
    apply_transition_depths,
    derive_seed,
    program_slots_matrix,
    validate_legal_support,
)

type ScalarCoordinateKey = tuple[int, int]


def _fresh_parameter_tensor(
    shape: tuple[int, ...],
    *,
    training_root_seed_hex: str,
    domain: str,
    scale: float,
) -> Tensor:
    """Replayably initialize parameters beneath an explicit training root."""
    if scale < 0.0:
        raise ValueError("parameter initialization scale cannot be negative")
    generator = torch.Generator(device="cpu").manual_seed(
        derive_seed(training_root_seed_hex, domain)
    )
    values = torch.empty(shape, dtype=torch.float64)
    return values.uniform_(-scale, scale, generator=generator)


class HardTypedWord(nn.Module):
    """One live coherent atom block in each of the six typed family slots."""

    dictionary: TypedProgramDictionary
    support: tuple[int, ...]
    atom_parameters: nn.Parameter

    def __init__(
        self,
        dictionary: TypedProgramDictionary,
        support: tuple[int, ...],
        *,
        training_root_seed_hex: str,
        initialization_scale: float = 1.0e-3,
    ) -> None:
        super().__init__()
        validate_legal_support(dictionary, support)
        if len(support) != len(dictionary.family_names):
            raise ValueError("hard typed word needs one atom per family")
        for family, atom_id in zip(
            dictionary.family_names, support, strict=True
        ):
            if dictionary.by_id[atom_id].family != family:
                raise ValueError(
                    f"atom {atom_id} does not belong to family slot {family}"
                )
        self.dictionary = dictionary
        self.support = support
        self.atom_parameters = nn.Parameter(
            _fresh_parameter_tensor(
                (len(support), 2),
                training_root_seed_hex=training_root_seed_hex,
                domain="hard-typed-word-initialization",
                scale=initialization_scale,
            )
        )

    @property
    def mutable_parameter_count(self) -> int:
        return int(self.atom_parameters.numel())

    def transition_matrix(self) -> Tensor:
        slots = tuple(
            ((atom_id, self.atom_parameters[index]),)
            for index, atom_id in enumerate(self.support)
        )
        return program_slots_matrix(self.dictionary, slots)

    def forward(self, initial: Tensor, depths: Tensor) -> Tensor:
        return apply_transition_depths(initial, self.transition_matrix(), depths)

    def loss(self, dataset: RecoveryDataset) -> Tensor:
        return torch.mean((self(dataset.initial, dataset.depths) - dataset.targets) ** 2)


class NativeComplexParameterWord(nn.Module):
    """Native-complex parameter view of the same paired-real typed word."""

    dictionary: TypedProgramDictionary
    support: tuple[int, ...]
    atom_parameters: nn.Parameter

    def __init__(
        self,
        dictionary: TypedProgramDictionary,
        support: tuple[int, ...],
        *,
        training_root_seed_hex: str,
        initialization_scale: float = 1.0e-3,
    ) -> None:
        super().__init__()
        validate_legal_support(dictionary, support)
        if len(support) != len(dictionary.family_names):
            raise ValueError("native-complex typed word needs one atom per family")
        for family, atom_id in zip(
            dictionary.family_names, support, strict=True
        ):
            if dictionary.by_id[atom_id].family != family:
                raise ValueError(
                    f"atom {atom_id} does not belong to family slot {family}"
                )
        paired = _fresh_parameter_tensor(
            (len(support), 2),
            training_root_seed_hex=training_root_seed_hex,
            domain="native-complex-word-initialization",
            scale=initialization_scale,
        )
        self.dictionary = dictionary
        self.support = support
        self.atom_parameters = nn.Parameter(
            torch.view_as_complex(paired.contiguous())
        )

    @property
    def mutable_parameter_count(self) -> int:
        return 2 * int(self.atom_parameters.numel())

    def paired_parameters(self) -> Tensor:
        return torch.view_as_real(self.atom_parameters)

    def transition_matrix(self) -> Tensor:
        paired = self.paired_parameters()
        slots = tuple(
            ((atom_id, paired[index]),)
            for index, atom_id in enumerate(self.support)
        )
        return program_slots_matrix(self.dictionary, slots)

    def forward(self, initial: Tensor, depths: Tensor) -> Tensor:
        return apply_transition_depths(initial, self.transition_matrix(), depths)

    def loss(self, dataset: RecoveryDataset) -> Tensor:
        return torch.mean((self(dataset.initial, dataset.depths) - dataset.targets) ** 2)


class DenseTypedWord(nn.Module):
    """All 64 legal whole atom blocks, superposed within typed family slots."""

    dictionary: TypedProgramDictionary
    atom_ids: tuple[int, ...]
    atom_parameters: nn.Parameter

    def __init__(
        self,
        dictionary: TypedProgramDictionary,
        *,
        training_root_seed_hex: str,
        initialization_scale: float = 1.0e-3,
    ) -> None:
        super().__init__()
        self.dictionary = dictionary
        self.atom_ids = tuple(atom.atom_id for atom in dictionary.legal_atoms)
        self.atom_parameters = nn.Parameter(
            _fresh_parameter_tensor(
                (len(self.atom_ids), 2),
                training_root_seed_hex=training_root_seed_hex,
                domain="dense-typed-word-initialization",
                scale=initialization_scale,
            )
        )

    @property
    def mutable_parameter_count(self) -> int:
        return int(self.atom_parameters.numel())

    def transition_matrix(self) -> Tensor:
        row_by_atom = {
            atom_id: row for row, atom_id in enumerate(self.atom_ids)
        }
        slots = tuple(
            tuple(
                (atom.atom_id, self.atom_parameters[row_by_atom[atom.atom_id]])
                for atom in self.dictionary.legal_atoms_in_family(family)
            )
            for family in self.dictionary.family_names
        )
        return program_slots_matrix(self.dictionary, slots)

    def forward(self, initial: Tensor, depths: Tensor) -> Tensor:
        return apply_transition_depths(initial, self.transition_matrix(), depths)

    def loss(self, dataset: RecoveryDataset) -> Tensor:
        return torch.mean((self(dataset.initial, dataset.depths) - dataset.targets) ** 2)

    def strongest_atom_per_family(self) -> tuple[int, ...]:
        """Report a six-atom support without changing the dense allocation."""
        row_by_atom = {
            atom_id: row for row, atom_id in enumerate(self.atom_ids)
        }
        selected: list[int] = []
        for family in self.dictionary.family_names:
            candidates = self.dictionary.legal_atoms_in_family(family)
            norms_list: list[Tensor] = []
            for atom in candidates:
                block = self.atom_parameters[row_by_atom[atom.atom_id]]
                norms_list.append(torch.sqrt(torch.sum(block.square())))
            norms = torch.stack(norms_list)
            selected.append(candidates[int(torch.argmax(norms))].atom_id)
        return tuple(selected)


class ScalarCoordinateWord(nn.Module):
    """Physically sparse scalar coordinates, allowed to split typed blocks.

    Legal coordinates aggregate back into their family's instruction. Illegal
    sentinel coordinates execute in a final explicitly untyped residual slot so
    the scalar controller's illegal selections remain observable rather than
    being silently filtered out.
    """

    dictionary: TypedProgramDictionary
    support: tuple[ScalarCoordinateKey, ...]
    scalar_parameters: nn.Parameter

    def __init__(
        self,
        dictionary: TypedProgramDictionary,
        support: tuple[ScalarCoordinateKey, ...],
        *,
        training_root_seed_hex: str,
        initialization_scale: float = 1.0e-3,
    ) -> None:
        super().__init__()
        if not support or len(set(support)) != len(support):
            raise ValueError("scalar support must contain distinct coordinates")
        lookup = dictionary.by_id
        for atom_id, coordinate in support:
            if atom_id not in lookup:
                raise ValueError(f"unknown scalar atom identity: {atom_id}")
            if coordinate not in (0, 1):
                raise ValueError("scalar atom coordinate must be zero or one")
        self.dictionary = dictionary
        self.support = support
        self.scalar_parameters = nn.Parameter(
            _fresh_parameter_tensor(
                (len(support),),
                training_root_seed_hex=training_root_seed_hex,
                domain="scalar-coordinate-word-initialization",
                scale=initialization_scale,
            )
        )

    @property
    def mutable_parameter_count(self) -> int:
        return int(self.scalar_parameters.numel())

    def selected_atom_ids(self) -> tuple[int, ...]:
        return tuple(atom_id for atom_id, _coordinate in self.support)

    def _transition_from(
        self,
        support: tuple[ScalarCoordinateKey, ...],
        values: Tensor,
    ) -> Tensor:
        if values.shape != (len(support),):
            raise ValueError("scalar support and value counts must match")
        lookup = self.dictionary.by_id
        zero = values.new_zeros(())
        coordinate_values: dict[int, list[Tensor]] = {}
        illegal_terms: list[Tensor] = []
        for index, (atom_id, coordinate) in enumerate(support):
            atom = lookup[atom_id]
            value = values[index]
            if not atom.legal:
                illegal_terms.append(value * atom.basis[coordinate])
                continue
            atom_values = coordinate_values.setdefault(atom_id, [zero, zero])
            atom_values[coordinate] = value
        slots = tuple(
            tuple(
                (atom.atom_id, torch.stack(coordinate_values[atom.atom_id]))
                for atom in self.dictionary.legal_atoms_in_family(family)
                if atom.atom_id in coordinate_values
            )
            for family in self.dictionary.family_names
        )
        transition = program_slots_matrix(self.dictionary, slots)
        if illegal_terms:
            identity = torch.eye(STATE_WIDTH, dtype=torch.float64)
            illegal_instruction = identity + torch.stack(illegal_terms).sum(dim=0)
            transition = illegal_instruction @ transition
        return transition

    def transition_matrix(self) -> Tensor:
        return self._transition_from(self.support, self.scalar_parameters)

    def transition_matrix_with_candidate(
        self,
        candidate: ScalarCoordinateKey,
        candidate_value: Tensor,
    ) -> Tensor:
        if candidate in self.support:
            raise ValueError("candidate scalar coordinate is already live")
        if candidate_value.shape != ():
            raise ValueError("candidate scalar value must be rank zero")
        return self._transition_from(
            (*self.support, candidate),
            torch.cat((self.scalar_parameters.detach(), candidate_value.view(1))),
        )

    def forward(self, initial: Tensor, depths: Tensor) -> Tensor:
        return apply_transition_depths(initial, self.transition_matrix(), depths)

    def loss(self, dataset: RecoveryDataset) -> Tensor:
        return torch.mean((self(dataset.initial, dataset.depths) - dataset.targets) ** 2)


class MatchedRecurrentMLP(nn.Module):
    """Generic recurrent residual MLP with exactly 128 mutable scalars."""

    input_weight: nn.Parameter
    hidden_bias: nn.Parameter
    output_weight: nn.Parameter
    output_bias_prefix: nn.Parameter

    def __init__(self, *, training_root_seed_hex: str) -> None:
        super().__init__()
        self.input_weight = nn.Parameter(
            _fresh_parameter_tensor(
                (3, STATE_WIDTH),
                training_root_seed_hex=training_root_seed_hex,
                domain="matched-mlp-input-weight",
                scale=1.0 / STATE_WIDTH**0.5,
            )
        )
        self.hidden_bias = nn.Parameter(torch.zeros(3, dtype=torch.float64))
        self.output_weight = nn.Parameter(
            _fresh_parameter_tensor(
                (STATE_WIDTH, 3),
                training_root_seed_hex=training_root_seed_hex,
                domain="matched-mlp-output-weight",
                scale=1.0 / 3.0**0.5,
            )
        )
        # Omitting one fixed-zero output bias matches the dense typed arm's 128
        # mutable scalars exactly without hiding an extra gain or state vector.
        self.output_bias_prefix = nn.Parameter(
            torch.zeros(STATE_WIDTH - 1, dtype=torch.float64)
        )

    @property
    def mutable_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def step(self, state: Tensor) -> Tensor:
        hidden = torch.tanh(state @ self.input_weight.T + self.hidden_bias)
        output_bias = torch.cat(
            (self.output_bias_prefix, self.output_bias_prefix.new_zeros(1))
        )
        residual = hidden @ self.output_weight.T + output_bias
        return TEACHER_DECAY * (state + residual)

    def forward(self, initial: Tensor, depths: Tensor) -> Tensor:
        if initial.ndim != 2 or initial.shape[1] != STATE_WIDTH:
            raise ValueError("MLP recurrent state batch has the wrong shape")
        if depths.shape != (initial.shape[0],) or depths.dtype != torch.int64:
            raise ValueError("MLP depths must be one int64 value per sample")
        if bool(torch.any(depths < 1)):
            raise ValueError("MLP depths must be positive")
        state = initial.to(dtype=torch.float64)
        states: list[Tensor] = []
        for _ in range(int(depths.max())):
            state = self.step(state)
            states.append(state)
        stacked = torch.stack(states, dim=1)
        indices = (depths - 1).view(-1, 1, 1).expand(-1, 1, STATE_WIDTH)
        return stacked.gather(1, indices).squeeze(1)

    def loss(self, dataset: RecoveryDataset) -> Tensor:
        return torch.mean((self(dataset.initial, dataset.depths) - dataset.targets) ** 2)
