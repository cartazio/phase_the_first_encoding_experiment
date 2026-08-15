"""Executable model boundary for typed recurrent program recovery.

This module contains program mechanics, not a controller policy. Sparse CML,
random birth/death, group shrinkage, and dense fitting all operate through the
same family-slot composition law defined here.

Author: Carter Schonwald
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from phase_the_first.typed_program_recovery import (
    RecoveryDataset,
    TypedProgramDictionary,
    apply_transition_depths,
    derive_seed,
    program_slots_matrix,
    validate_legal_support,
)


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
