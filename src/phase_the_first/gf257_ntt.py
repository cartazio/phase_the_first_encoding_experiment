"""Exact radix-2 number-theoretic transforms over GF(257).

This module defines exact forward and inverse radix-2 NTT execution plus fixed
2x2 butterfly coefficient tables over GF(257). Experiment panels, exposure
policy, artifacts, and conclusions live elsewhere.

Author: Carter Schonwald
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import torch
from torch import Tensor

GF257_MODULUS = 257
GF257_PRIMITIVE_GENERATOR = 3
GF257_MAXIMUM_RADIX2_LENGTH = 256

type CoefficientRows = tuple[tuple[int, int], tuple[int, int]]
type FieldPair = tuple[int, int]
type StageOperation = Callable[[Tensor, int], Tensor]


def radix2_stage_count(length: int) -> int:
    if length < 1 or length > GF257_MAXIMUM_RADIX2_LENGTH or length & (length - 1):
        raise ValueError(
            "GF257 radix-2 transform length must be a positive power of two "
            "not exceeding 256"
        )
    return length.bit_length() - 1


def mod_inverse(value: int) -> int:
    residue = value % GF257_MODULUS
    if residue == 0:
        raise ZeroDivisionError("zero has no inverse in GF257")
    return pow(residue, GF257_MODULUS - 2, GF257_MODULUS)


def root_order(root: int) -> int:
    residue = root % GF257_MODULUS
    if residue == 0:
        raise ValueError("zero is not a multiplicative root")
    order = GF257_MAXIMUM_RADIX2_LENGTH
    while order > 1 and pow(residue, order // 2, GF257_MODULUS) == 1:
        order //= 2
    if pow(residue, order, GF257_MODULUS) != 1:
        raise ValueError("GF257 root order does not divide 256")
    return order


def root_for_length(length: int) -> int:
    radix2_stage_count(length)
    return pow(
        GF257_PRIMITIVE_GENERATOR,
        GF257_MAXIMUM_RADIX2_LENGTH // length,
        GF257_MODULUS,
    )


def _validate_values(values: Tensor) -> None:
    if values.ndim < 1 or values.dtype != torch.int64:
        raise TypeError("GF257 values must use an int64 transform dimension")
    radix2_stage_count(values.shape[-1])
    if bool(torch.any(values < 0)) or bool(torch.any(values >= GF257_MODULUS)):
        raise ValueError("GF257 values must be canonical residues 0 through 256")


def _coefficient_tensor(core: GF257ButterflyCore, *, device: torch.device) -> Tensor:
    return torch.tensor(core.coefficients, dtype=torch.int64, device=device)


@dataclass(frozen=True)
class GF257ButterflyCore:
    """One exact two-input/two-output linear map over GF(257)."""

    coefficients: CoefficientRows

    def __post_init__(self) -> None:
        if any(
            not 0 <= coefficient < GF257_MODULUS
            for row in self.coefficients
            for coefficient in row
        ):
            raise ValueError("butterfly coefficients must be canonical GF257 residues")
        if self.determinant == 0:
            raise ValueError("butterfly core must be invertible over GF257")

    @property
    def determinant(self) -> int:
        ((a, b), (c, d)) = self.coefficients
        return (a * d - b * c) % GF257_MODULUS

    def apply(self, pairs: Tensor) -> Tensor:
        if pairs.shape[-1] != 2 or pairs.dtype != torch.int64:
            raise TypeError("GF257 butterfly pairs must end in two int64 lanes")
        return torch.remainder(
            pairs @ _coefficient_tensor(self, device=pairs.device).T,
            GF257_MODULUS,
        )

    def inverse(self) -> GF257ButterflyCore:
        ((a, b), (c, d)) = self.coefficients
        scale = mod_inverse(self.determinant)
        return GF257ButterflyCore(
            (
                ((scale * d) % 257, (-scale * b) % 257),
                ((-scale * c) % 257, (scale * a) % 257),
            )
        )


@dataclass(frozen=True)
class GF257StagewiseBank:
    cores: tuple[GF257ButterflyCore, ...]

    def __post_init__(self) -> None:
        if not self.cores:
            raise ValueError("GF257 stagewise bank must contain a core")

    def core(self, physical_stage: int) -> GF257ButterflyCore:
        if not 0 <= physical_stage < len(self.cores):
            raise ValueError("physical GF257 stage lies outside the bank")
        return self.cores[physical_stage]


def exact_butterfly_core() -> GF257ButterflyCore:
    return GF257ButterflyCore(((1, 1), (1, 256)))


def random_invertible_core(generator: torch.Generator) -> GF257ButterflyCore:
    while True:
        coefficients = cast(
            list[list[int]],
            torch.randint(
                GF257_MODULUS,
                (2, 2),
                generator=generator,
                dtype=torch.int64,
            ).tolist(),
        )
        typed = (
            (int(coefficients[0][0]), int(coefficients[0][1])),
            (int(coefficients[1][0]), int(coefficients[1][1])),
        )
        determinant = (
            typed[0][0] * typed[1][1] - typed[0][1] * typed[1][0]
        ) % GF257_MODULUS
        if determinant != 0:
            return GF257ButterflyCore(typed)


def random_invertible_bank(maximum_stages: int, *, seed: int) -> GF257StagewiseBank:
    if maximum_stages < 1:
        raise ValueError("GF257 stagewise bank must contain a stage")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return GF257StagewiseBank(
        tuple(random_invertible_core(generator) for _stage in range(maximum_stages))
    )


def transport_shared_core(
    core: GF257ButterflyCore,
    *,
    maximum_stages: int,
) -> GF257StagewiseBank:
    return GF257StagewiseBank(
        tuple(GF257ButterflyCore(core.coefficients) for _stage in range(maximum_stages))
    )


def bit_reversal_indices(length: int, *, device: torch.device) -> Tensor:
    stages = radix2_stage_count(length)
    values = torch.arange(length, dtype=torch.int64, device=device)
    reversed_values = torch.zeros_like(values)
    for bit in range(stages):
        reversed_values |= values.bitwise_right_shift(bit).bitwise_and(1) << (
            stages - 1 - bit
        )
    return reversed_values


def stage_twiddles(
    size: int,
    *,
    inverse: bool,
    device: torch.device,
) -> Tensor:
    if size < 2:
        raise ValueError("GF257 butterfly size must be at least two")
    radix2_stage_count(size)
    root = root_for_length(size)
    if inverse:
        root = mod_inverse(root)
    return torch.tensor(
        [pow(root, position, GF257_MODULUS) for position in range(size // 2)],
        dtype=torch.int64,
        device=device,
    )


def _forward_transform(
    values: Tensor,
    operation: StageOperation,
) -> tuple[Tensor, tuple[Tensor, ...], tuple[Tensor, ...], tuple[Tensor, ...]]:
    _validate_values(values)
    length = values.shape[-1]
    stages = radix2_stage_count(length)
    state = values.index_select(
        -1,
        bit_reversal_indices(length, device=values.device),
    )
    traces: list[Tensor] = []
    observed_pairs: list[Tensor] = []
    observed_outputs: list[Tensor] = []
    batch_shape = state.shape[:-1]
    for logical_stage in range(stages):
        size = 1 << (logical_stage + 1)
        half = size // 2
        grouped = state.reshape(*batch_shape, length // size, size)
        upper = grouped[..., :half]
        lower = torch.remainder(
            grouped[..., half:]
            * stage_twiddles(size, inverse=False, device=values.device),
            GF257_MODULUS,
        )
        pairs = torch.stack((upper, lower), dim=-1)
        outputs = operation(pairs, logical_stage)
        if outputs.shape != pairs.shape:
            raise ValueError("GF257 butterfly operation returned the wrong shape")
        state = torch.cat((outputs[..., 0], outputs[..., 1]), dim=-1).reshape(
            *batch_shape, length
        )
        traces.append(state)
        observed_pairs.append(pairs)
        observed_outputs.append(outputs)
    return state, tuple(traces), tuple(observed_pairs), tuple(observed_outputs)


def gf257_ntt_exact_observations(
    values: Tensor,
) -> tuple[Tensor, tuple[Tensor, ...], tuple[Tensor, ...], tuple[Tensor, ...]]:
    core = exact_butterfly_core()
    return _forward_transform(values, lambda pairs, _stage: core.apply(pairs))


def gf257_ntt_exact(values: Tensor) -> Tensor:
    result, _traces, _pairs, _outputs = gf257_ntt_exact_observations(values)
    return result


def gf257_ntt_shared(
    core: GF257ButterflyCore,
    values: Tensor,
) -> tuple[Tensor, tuple[Tensor, ...]]:
    result, traces, _pairs, _outputs = _forward_transform(
        values,
        lambda pairs, _stage: core.apply(pairs),
    )
    return result, traces


def gf257_ntt_stagewise(
    bank: GF257StagewiseBank,
    values: Tensor,
    *,
    physical_stage_mapping: tuple[int, ...] | None = None,
) -> tuple[Tensor, tuple[Tensor, ...]]:
    stages = radix2_stage_count(values.shape[-1])
    mapping = (
        tuple(range(stages))
        if physical_stage_mapping is None
        else physical_stage_mapping
    )
    if len(mapping) != stages or len(set(mapping)) != len(mapping):
        raise ValueError(
            "physical-stage mapping must uniquely cover every logical stage"
        )
    result, traces, _pairs, _outputs = _forward_transform(
        values,
        lambda pairs, stage: bank.core(mapping[stage]).apply(pairs),
    )
    return result, traces


def _inverse_transform(
    values: Tensor,
    core_for_stage: Callable[[int], GF257ButterflyCore],
) -> Tensor:
    _validate_values(values)
    length = values.shape[-1]
    stages = radix2_stage_count(length)
    state = values
    batch_shape = state.shape[:-1]
    for logical_stage in reversed(range(stages)):
        size = 1 << (logical_stage + 1)
        half = size // 2
        grouped = state.reshape(*batch_shape, length // size, size)
        outputs = torch.stack((grouped[..., :half], grouped[..., half:]), dim=-1)
        pairs = core_for_stage(logical_stage).inverse().apply(outputs)
        lower = torch.remainder(
            pairs[..., 1] * stage_twiddles(size, inverse=True, device=values.device),
            GF257_MODULUS,
        )
        state = torch.cat((pairs[..., 0], lower), dim=-1).reshape(*batch_shape, length)
    return state.index_select(
        -1,
        bit_reversal_indices(length, device=values.device),
    )


def gf257_ntt_inverse_exact(values: Tensor) -> Tensor:
    core = exact_butterfly_core()
    return _inverse_transform(values, lambda _stage: core)


def gf257_ntt_inverse_shared(core: GF257ButterflyCore, values: Tensor) -> Tensor:
    return _inverse_transform(values, lambda _stage: core)


def gf257_ntt_inverse_stagewise(
    bank: GF257StagewiseBank,
    values: Tensor,
    *,
    physical_stage_mapping: tuple[int, ...] | None = None,
) -> Tensor:
    stages = radix2_stage_count(values.shape[-1])
    mapping = (
        tuple(range(stages))
        if physical_stage_mapping is None
        else physical_stage_mapping
    )
    if len(mapping) != stages or len(set(mapping)) != len(mapping):
        raise ValueError(
            "physical-stage mapping must uniquely cover every logical stage"
        )
    return _inverse_transform(values, lambda stage: bank.core(mapping[stage]))


def direct_ntt(values: Tensor, *, inverse: bool = False) -> Tensor:
    _validate_values(values)
    length = values.shape[-1]
    root = root_for_length(length)
    if inverse:
        root = mod_inverse(root)
    matrix = torch.tensor(
        [
            [
                pow(root, frequency * position, GF257_MODULUS)
                for position in range(length)
            ]
            for frequency in range(length)
        ],
        dtype=torch.int64,
        device=values.device,
    )
    transformed = torch.remainder(values @ matrix.T, GF257_MODULUS)
    if inverse:
        transformed = torch.remainder(transformed * mod_inverse(length), GF257_MODULUS)
    return transformed


def direct_circular_convolution(left: Tensor, right: Tensor) -> Tensor:
    if left.shape != right.shape:
        raise ValueError("GF257 convolution operands must have matching shapes")
    _validate_values(left)
    _validate_values(right)
    length = left.shape[-1]
    output_positions = torch.arange(length, device=left.device)[:, None]
    left_positions = torch.arange(length, device=left.device)[None, :]
    right_positions = (output_positions - left_positions).remainder(length)
    gathered_right = right[..., right_positions]
    return torch.remainder(
        torch.sum(left.unsqueeze(-2) * gathered_right, dim=-1),
        GF257_MODULUS,
    )


def _field_pair(row: Tensor) -> FieldPair:
    values = cast(list[int], row.tolist())
    if len(values) != 2:
        raise ValueError("GF257 field pair must contain exactly two values")
    return int(values[0]), int(values[1])


def infer_butterfly_core(pairs: Tensor, outputs: Tensor) -> GF257ButterflyCore:
    if pairs.shape != outputs.shape or pairs.shape[-1] != 2:
        raise ValueError("GF257 identification pairs and outputs must match")
    _validate_values(pairs)
    _validate_values(outputs)
    flat_pairs = pairs.reshape(-1, 2)
    flat_outputs = outputs.reshape(-1, 2)
    basis: tuple[int, int] | None = None
    for first in range(flat_pairs.shape[0]):
        a, b = _field_pair(flat_pairs[first])
        for second in range(first + 1, flat_pairs.shape[0]):
            c, d = _field_pair(flat_pairs[second])
            if (a * d - b * c) % GF257_MODULUS != 0:
                basis = (first, second)
                break
        if basis is not None:
            break
    if basis is None:
        raise ValueError("GF257 observations do not span both butterfly inputs")
    first, second = basis
    a, b = _field_pair(flat_pairs[first])
    c, d = _field_pair(flat_pairs[second])
    determinant_inverse = mod_inverse(a * d - b * c)
    inverse_rows = (
        ((determinant_inverse * d) % 257, (-determinant_inverse * b) % 257),
        ((-determinant_inverse * c) % 257, (determinant_inverse * a) % 257),
    )
    first_output = _field_pair(flat_outputs[first])
    second_output = _field_pair(flat_outputs[second])
    transpose: CoefficientRows = (
        (
            (
                inverse_rows[0][0] * first_output[0]
                + inverse_rows[0][1] * second_output[0]
            )
            % GF257_MODULUS,
            (
                inverse_rows[0][0] * first_output[1]
                + inverse_rows[0][1] * second_output[1]
            )
            % GF257_MODULUS,
        ),
        (
            (
                inverse_rows[1][0] * first_output[0]
                + inverse_rows[1][1] * second_output[0]
            )
            % GF257_MODULUS,
            (
                inverse_rows[1][0] * first_output[1]
                + inverse_rows[1][1] * second_output[1]
            )
            % GF257_MODULUS,
        ),
    )
    core = GF257ButterflyCore(
        (
            (transpose[0][0], transpose[1][0]),
            (transpose[0][1], transpose[1][1]),
        )
    )
    if not torch.equal(core.apply(pairs), outputs):
        raise ValueError("GF257 observations are inconsistent with one linear core")
    return core
