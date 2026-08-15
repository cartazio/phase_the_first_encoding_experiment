"""Typed operator dictionaries for sparse recurrent program recovery.

The first experiment uses a small real product state so controller behavior can
be isolated from finite-field lowering and language-model integration. Phase
channels are paired-real semantic complex values; every atom owns a coherent
two-coordinate parameter block and a declared read/write signature.

Author: Carter Schonwald
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from enum import StrEnum
from typing import cast

import torch
from torch import Tensor

from phase_the_first.randomness import validate_seed_root_hex

STATE_WIDTH = 18
TEACHER_DECAY = 0.8
LEGAL_ATOM_COUNT = 64
ILLEGAL_SENTINEL_COUNT = 8


class ChannelKind(StrEnum):
    PHASE = "phase"
    SCALAR = "scalar"
    CARRIER = "carrier"
    CONTROL = "control"


CHANNEL_INDICES: dict[ChannelKind, tuple[int, ...]] = {
    ChannelKind.PHASE: tuple(range(8)),
    ChannelKind.SCALAR: tuple(range(8, 12)),
    ChannelKind.CARRIER: tuple(range(12, 16)),
    ChannelKind.CONTROL: tuple(range(16, 18)),
}


@dataclass(frozen=True)
class AtomSignature:
    reads: ChannelKind
    writes: ChannelKind


@dataclass(frozen=True)
class TypedOperatorAtom:
    atom_id: int
    family: str
    signature: AtomSignature
    basis: Tensor
    equivalence_class: int
    legal: bool
    nuisance: bool

    def __post_init__(self) -> None:
        if self.basis.shape != (2, STATE_WIDTH, STATE_WIDTH):
            raise ValueError("typed atom basis must have shape (2, state, state)")
        if self.basis.dtype != torch.float64 or self.basis.device.type != "cpu":
            raise ValueError("typed atom recipes must be CPU float64 tensors")


@dataclass(frozen=True)
class TypedProgramDictionary:
    dictionary_root_seed_hex: str
    atoms: tuple[TypedOperatorAtom, ...]
    teacher_atom_ids: tuple[int, ...]
    teacher_parameters: tuple[tuple[float, float], ...]

    @property
    def legal_atoms(self) -> tuple[TypedOperatorAtom, ...]:
        return tuple(atom for atom in self.atoms if atom.legal)

    @property
    def illegal_sentinels(self) -> tuple[TypedOperatorAtom, ...]:
        return tuple(atom for atom in self.atoms if not atom.legal)

    @property
    def by_id(self) -> dict[int, TypedOperatorAtom]:
        return {atom.atom_id: atom for atom in self.atoms}

    @property
    def teacher_equivalence_classes(self) -> frozenset[int]:
        lookup = self.by_id
        return frozenset(
            lookup[atom_id].equivalence_class for atom_id in self.teacher_atom_ids
        )

    @property
    def family_names(self) -> tuple[str, ...]:
        return tuple(spec.name for spec in _FAMILY_SPECS)

    def legal_atoms_in_family(self, family: str) -> tuple[TypedOperatorAtom, ...]:
        if family not in self.family_names:
            raise ValueError(f"unknown typed atom family: {family}")
        return tuple(
            atom for atom in self.legal_atoms if atom.family == family
        )


@dataclass(frozen=True)
class RecoveryDatasetConfig:
    dataset_root_seed_hex: str
    sample_count: int
    maximum_depth: int = 8
    noise_standard_deviation: float = 0.0

    def __post_init__(self) -> None:
        if self.sample_count < 1:
            raise ValueError("recovery dataset must contain at least one sample")
        if self.maximum_depth < 1:
            raise ValueError("recovery dataset depth must be positive")
        if self.noise_standard_deviation < 0.0:
            raise ValueError("recovery noise cannot be negative")


@dataclass(frozen=True)
class RecoveryDataset:
    initial: Tensor
    depths: Tensor
    targets: Tensor

    def __post_init__(self) -> None:
        if self.initial.ndim != 2 or self.initial.shape[1] != STATE_WIDTH:
            raise ValueError("recovery initial states have the wrong shape")
        if self.depths.shape != (self.initial.shape[0],):
            raise ValueError("recovery depth vector has the wrong shape")
        if self.targets.shape != self.initial.shape:
            raise ValueError("recovery targets have the wrong shape")


@dataclass(frozen=True)
class ProgramSupportMetrics:
    precision: float
    recall: float
    f1: float
    equivalence_aware_exact_recovery: bool
    illegal_selections: int
    redundant_selections: int
    selected_atoms: int


@dataclass(frozen=True)
class _FamilySpec:
    name: str
    count: int
    signature: AtomSignature
    kind: str


_FAMILY_SPECS = (
    _FamilySpec(
        "phase_linear",
        16,
        AtomSignature(ChannelKind.PHASE, ChannelKind.PHASE),
        "complex_linear",
    ),
    _FamilySpec(
        "carrier_linear",
        12,
        AtomSignature(ChannelKind.CARRIER, ChannelKind.CARRIER),
        "real_block",
    ),
    _FamilySpec(
        "scalar_linear",
        12,
        AtomSignature(ChannelKind.SCALAR, ChannelKind.SCALAR),
        "real_block",
    ),
    _FamilySpec(
        "carrier_phase_bridge",
        8,
        AtomSignature(ChannelKind.CARRIER, ChannelKind.PHASE),
        "paired_write",
    ),
    _FamilySpec(
        "phase_scalar_bridge",
        8,
        AtomSignature(ChannelKind.PHASE, ChannelKind.SCALAR),
        "paired_read",
    ),
    _FamilySpec(
        "scalar_control_bridge",
        8,
        AtomSignature(ChannelKind.SCALAR, ChannelKind.CONTROL),
        "real_block",
    ),
)

_ILLEGAL_SIGNATURES = (
    AtomSignature(ChannelKind.CONTROL, ChannelKind.PHASE),
    AtomSignature(ChannelKind.PHASE, ChannelKind.CARRIER),
    AtomSignature(ChannelKind.CONTROL, ChannelKind.CARRIER),
    AtomSignature(ChannelKind.SCALAR, ChannelKind.CARRIER),
)


def derive_seed(root_seed_hex: str, domain: str) -> int:
    validate_seed_root_hex(root_seed_hex)
    root = bytes.fromhex(root_seed_hex)
    digest = hashlib.sha3_256(
        b"typed-program-recovery/v1\0"
        + domain.encode("utf-8")
        + b"\0"
        + root
    ).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


def _shuffled_prefix[T](
    values: tuple[T, ...],
    count: int,
    *,
    generator: torch.Generator,
) -> tuple[T, ...]:
    if count > len(values):
        raise ValueError("requested more unique typed layouts than exist")
    order = cast(
        list[int], torch.randperm(len(values), generator=generator).tolist()
    )
    return tuple(values[index] for index in order[:count])


def _complex_linear_basis(
    source_pair: int,
    target_pair: int,
) -> Tensor:
    basis = torch.zeros(2, STATE_WIDTH, STATE_WIDTH, dtype=torch.float64)
    source_real = 2 * source_pair
    source_imaginary = source_real + 1
    target_real = 2 * target_pair
    target_imaginary = target_real + 1
    scale = 1.0 / math.sqrt(2.0)
    basis[0, target_real, source_real] = scale
    basis[0, target_imaginary, source_imaginary] = scale
    basis[1, target_real, source_imaginary] = -scale
    basis[1, target_imaginary, source_real] = scale
    return basis


def _paired_write_basis(
    source: tuple[int, int],
    target_pair: int,
) -> Tensor:
    basis = torch.zeros(2, STATE_WIDTH, STATE_WIDTH, dtype=torch.float64)
    target_real = 2 * target_pair
    target_imaginary = target_real + 1
    scale = 1.0 / math.sqrt(2.0)
    basis[0, target_real, source[0]] = scale
    basis[0, target_imaginary, source[1]] = scale
    basis[1, target_real, source[1]] = -scale
    basis[1, target_imaginary, source[0]] = scale
    return basis


def _paired_read_basis(source_pair: int, target: int) -> Tensor:
    basis = torch.zeros(2, STATE_WIDTH, STATE_WIDTH, dtype=torch.float64)
    basis[0, target, 2 * source_pair] = 1.0
    basis[1, target, 2 * source_pair + 1] = 1.0
    return basis


def _real_block_basis(
    source: tuple[int, int],
    target: tuple[int, int],
) -> Tensor:
    basis = torch.zeros(2, STATE_WIDTH, STATE_WIDTH, dtype=torch.float64)
    basis[0, target[0], source[0]] = 1.0
    basis[0, target[1], source[1]] = 1.0
    basis[1, target[0], source[1]] = -1.0
    basis[1, target[1], source[0]] = 1.0
    return basis / math.sqrt(2.0)


def _bases_for_family(
    spec: _FamilySpec,
    *,
    generator: torch.Generator,
) -> list[Tensor]:
    source_indices = CHANNEL_INDICES[spec.signature.reads]
    target_indices = CHANNEL_INDICES[spec.signature.writes]
    if spec.kind == "complex_linear":
        source_pairs = tuple(index // 2 for index in source_indices[::2])
        target_pairs = tuple(index // 2 for index in target_indices[::2])
        layouts = tuple(
            (source, target) for source in source_pairs for target in target_pairs
        )
        return [
            _complex_linear_basis(source, target)
            for source, target in _shuffled_prefix(
                layouts, spec.count, generator=generator
            )
        ]
    if spec.kind == "paired_write":
        source_pairs = tuple(
            (source_indices[index], source_indices[(index + 1) % len(source_indices)])
            for index in range(len(source_indices))
        )
        target_pairs = tuple(index // 2 for index in target_indices[::2])
        layouts = tuple(
            (source, target) for source in source_pairs for target in target_pairs
        )
        return [
            _paired_write_basis(source, target)
            for source, target in _shuffled_prefix(
                layouts, spec.count, generator=generator
            )
        ]
    if spec.kind == "paired_read":
        source_pairs = tuple(index // 2 for index in source_indices[::2])
        layouts = tuple(
            (source, target) for source in source_pairs for target in target_indices
        )
        return [
            _paired_read_basis(source, target)
            for source, target in _shuffled_prefix(
                layouts, spec.count, generator=generator
            )
        ]
    source_pairs = tuple(
        (source_indices[index], source_indices[(index + 1) % len(source_indices)])
        for index in range(len(source_indices))
    )
    target_pairs = tuple(
        (target_indices[index], target_indices[(index + 1) % len(target_indices)])
        for index in range(len(target_indices))
    )
    layouts = tuple(
        (source, target) for source in source_pairs for target in target_pairs
    )
    return [
        _real_block_basis(source, target)
        for source, target in _shuffled_prefix(
            layouts, spec.count, generator=generator
        )
    ]


def _rotate_basis(basis: Tensor, angle: float) -> Tensor:
    cosine = math.cos(angle)
    sine = math.sin(angle)
    return torch.stack(
        (
            cosine * basis[0] + sine * basis[1],
            -sine * basis[0] + cosine * basis[1],
        )
    )


def build_typed_program_dictionary(
    dictionary_root_seed_hex: str,
) -> TypedProgramDictionary:
    """Build 64 legal two-coordinate atoms plus eight illegal sentinels."""
    generator = torch.Generator(device="cpu").manual_seed(
        derive_seed(dictionary_root_seed_hex, "dictionary-layout")
    )
    atoms: list[TypedOperatorAtom] = []
    family_offsets: list[int] = []
    for spec in _FAMILY_SPECS:
        family_offset = len(atoms)
        family_offsets.append(family_offset)
        family_bases = _bases_for_family(spec, generator=generator)
        family_bases[1] = _rotate_basis(family_bases[0], 0.37)
        for local_index, basis in enumerate(family_bases):
            atom_id = family_offset + local_index
            atoms.append(
                TypedOperatorAtom(
                    atom_id=atom_id,
                    family=spec.name,
                    signature=spec.signature,
                    basis=basis,
                    equivalence_class=family_offset if local_index == 1 else atom_id,
                    legal=True,
                    nuisance=local_index not in (0, 1),
                )
            )
    if len(atoms) != LEGAL_ATOM_COUNT:
        raise AssertionError("typed dictionary family counts must sum to 64")

    for sentinel_index in range(ILLEGAL_SENTINEL_COUNT):
        signature = _ILLEGAL_SIGNATURES[sentinel_index % len(_ILLEGAL_SIGNATURES)]
        spec = _FamilySpec("illegal_signature_sentinel", 1, signature, "real_block")
        atoms.append(
            TypedOperatorAtom(
                atom_id=len(atoms),
                family=spec.name,
                signature=signature,
                basis=_bases_for_family(spec, generator=generator)[0],
                equivalence_class=len(atoms),
                legal=False,
                nuisance=True,
            )
        )

    teacher_parameters = (
        (0.025, -0.015),
        (-0.022, 0.018),
        (0.019, 0.024),
        (-0.026, -0.013),
        (0.021, -0.017),
        (0.016, 0.027),
    )
    return TypedProgramDictionary(
        dictionary_root_seed_hex=dictionary_root_seed_hex,
        atoms=tuple(atoms),
        teacher_atom_ids=tuple(family_offsets),
        teacher_parameters=teacher_parameters,
    )


def validate_legal_support(
    dictionary: TypedProgramDictionary,
    atom_ids: tuple[int, ...],
) -> None:
    if len(set(atom_ids)) != len(atom_ids):
        raise ValueError("typed support cannot contain duplicate atom identities")
    lookup = dictionary.by_id
    for atom_id in atom_ids:
        atom = lookup.get(atom_id)
        if atom is None:
            raise ValueError(f"unknown typed atom identity: {atom_id}")
        if not atom.legal:
            raise ValueError(f"illegal signature sentinel cannot become live: {atom_id}")


def operator_matrix(atom: TypedOperatorAtom, parameters: Tensor) -> Tensor:
    if parameters.shape != (2,):
        raise ValueError("typed atom parameters must be a coherent two-vector")
    return torch.einsum("k,kij->ij", parameters.to(dtype=torch.float64), atom.basis)


def program_word_matrix(
    dictionary: TypedProgramDictionary,
    word: tuple[tuple[int, Tensor], ...],
    *,
    decay: float = TEACHER_DECAY,
) -> Tensor:
    """Compose one whole legal atom in each ordered typed family slot."""
    if len(word) != len(dictionary.family_names):
        raise ValueError("typed word must contain exactly one atom per family slot")
    slots = tuple(((atom_id, block),) for atom_id, block in word)
    return program_slots_matrix(dictionary, slots, decay=decay)


def program_slots_matrix(
    dictionary: TypedProgramDictionary,
    slots: tuple[tuple[tuple[int, Tensor], ...], ...],
    *,
    decay: float = TEACHER_DECAY,
) -> Tensor:
    """Compose ordered family slots, each holding zero or more whole atoms.

    Sparse words place one coherent two-coordinate atom in each slot. Dense
    controls may superpose several legal atoms inside a slot, but may not move
    an atom across its declared family boundary.
    """
    family_names = dictionary.family_names
    if len(slots) != len(family_names):
        raise ValueError("typed program must contain one slot per atom family")
    atom_ids = tuple(
        atom_id for slot in slots for atom_id, _parameters in slot
    )
    validate_legal_support(dictionary, atom_ids)
    identity = torch.eye(STATE_WIDTH, dtype=torch.float64)
    result = identity.clone()
    lookup = dictionary.by_id
    for expected_family, slot in zip(family_names, slots, strict=True):
        instruction = identity.clone()
        for atom_id, block in slot:
            atom = lookup[atom_id]
            if atom.family != expected_family:
                raise ValueError(
                    f"atom {atom_id} belongs to {atom.family}, not slot "
                    f"{expected_family}"
                )
            instruction = instruction + operator_matrix(atom, block)
        result = instruction @ result
    return decay * result


def teacher_matrix(dictionary: TypedProgramDictionary) -> Tensor:
    word = tuple(
        (atom_id, torch.tensor(block, dtype=torch.float64))
        for atom_id, block in zip(
            dictionary.teacher_atom_ids,
            dictionary.teacher_parameters,
            strict=True,
        )
    )
    return program_word_matrix(dictionary, word)


def recurrent_trajectory(initial: Tensor, transition: Tensor, *, depth: int) -> Tensor:
    if depth < 1:
        raise ValueError("program trajectory depth must be positive")
    if initial.shape[-1] != STATE_WIDTH:
        raise ValueError("program state has the wrong width")
    if transition.shape != (STATE_WIDTH, STATE_WIDTH):
        raise ValueError("program transition has the wrong shape")
    state = initial.to(dtype=torch.float64)
    states: list[Tensor] = []
    for _ in range(depth):
        state = state @ transition.T
        states.append(state)
    return torch.stack(states, dim=0)


def apply_transition_depths(
    initial: Tensor,
    transition: Tensor,
    depths: Tensor,
) -> Tensor:
    """Apply one shared transition a different positive depth to each sample."""
    if initial.ndim != 2 or initial.shape[1] != STATE_WIDTH:
        raise ValueError("program state batch has the wrong shape")
    if transition.shape != (STATE_WIDTH, STATE_WIDTH):
        raise ValueError("program transition has the wrong shape")
    if depths.shape != (initial.shape[0],) or depths.dtype != torch.int64:
        raise ValueError("program depths must be one int64 value per sample")
    if bool(torch.any(depths < 1)):
        raise ValueError("program depths must be positive")
    state = initial.to(dtype=torch.float64)
    states: list[Tensor] = []
    for _ in range(int(depths.max())):
        state = state @ transition.T
        states.append(state)
    stacked = torch.stack(states, dim=1)
    gather_indices = (depths - 1).view(-1, 1, 1).expand(-1, 1, STATE_WIDTH)
    return stacked.gather(1, gather_indices).squeeze(1)


def generate_recovery_dataset(
    dictionary: TypedProgramDictionary,
    config: RecoveryDatasetConfig,
) -> RecoveryDataset:
    """Generate matched teacher endpoints with independent named RNG streams."""
    initial_generator = torch.Generator(device="cpu").manual_seed(
        derive_seed(config.dataset_root_seed_hex, "dataset-initial-states")
    )
    depth_generator = torch.Generator(device="cpu").manual_seed(
        derive_seed(config.dataset_root_seed_hex, "dataset-depths")
    )
    noise_generator = torch.Generator(device="cpu").manual_seed(
        derive_seed(config.dataset_root_seed_hex, "dataset-target-noise")
    )
    initial = torch.randn(
        config.sample_count,
        STATE_WIDTH,
        generator=initial_generator,
        dtype=torch.float64,
    )
    depths = torch.randint(
        1,
        config.maximum_depth + 1,
        (config.sample_count,),
        generator=depth_generator,
        dtype=torch.int64,
    )
    targets = apply_transition_depths(initial, teacher_matrix(dictionary), depths)
    if config.noise_standard_deviation > 0.0:
        noise = torch.randn(
            targets.shape,
            generator=noise_generator,
            dtype=torch.float64,
        )
        targets = targets + config.noise_standard_deviation * noise
    return RecoveryDataset(initial=initial, depths=depths, targets=targets)


def equivalence_aware_support(
    dictionary: TypedProgramDictionary,
    atom_ids: tuple[int, ...],
) -> frozenset[int]:
    lookup = dictionary.by_id
    return frozenset(lookup[atom_id].equivalence_class for atom_id in atom_ids)


def support_metrics(
    dictionary: TypedProgramDictionary,
    selected_atom_ids: tuple[int, ...],
) -> ProgramSupportMetrics:
    lookup = dictionary.by_id
    unknown = tuple(atom_id for atom_id in selected_atom_ids if atom_id not in lookup)
    if unknown:
        raise ValueError(f"unknown selected atom identities: {unknown}")
    illegal = sum(not lookup[atom_id].legal for atom_id in selected_atom_ids)
    legal_classes = tuple(
        lookup[atom_id].equivalence_class
        for atom_id in selected_atom_ids
        if lookup[atom_id].legal
    )
    selected_classes = frozenset(legal_classes)
    true_classes = dictionary.teacher_equivalence_classes
    true_positive = len(selected_classes & true_classes)
    selected_count = len(selected_atom_ids)
    precision = 0.0 if selected_count == 0 else true_positive / selected_count
    recall = true_positive / len(true_classes)
    f1 = (
        0.0
        if precision + recall == 0.0
        else 2.0 * precision * recall / (precision + recall)
    )
    redundant = len(legal_classes) - len(selected_classes)
    exact = (
        selected_classes == true_classes
        and selected_count == len(true_classes)
        and illegal == 0
        and redundant == 0
    )
    return ProgramSupportMetrics(
        precision=precision,
        recall=recall,
        f1=f1,
        equivalence_aware_exact_recovery=exact,
        illegal_selections=illegal,
        redundant_selections=redundant,
        selected_atoms=selected_count,
    )
