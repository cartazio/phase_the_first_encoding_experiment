"""Gradient-trainable phase circuits for inspectable arithmetic experiments.

Author: Carter Schonwald
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class PhaseAdderTrainingConfig:
    steps: int = 1_000
    learning_rate: float = 0.05
    seed: int = 1847293651


@dataclass(frozen=True)
class EndToEndPhaseAdderTrainingConfig:
    steps: int = 5_000
    learning_rate: float = 0.01
    seed: int = 1847293651
    training_widths: tuple[int, ...] = (2, 3, 4)


def boolean_phase_characters(bits: Tensor) -> Tensor:
    """Evaluate all eight Fourier characters of three phase-encoded bits."""
    if bits.ndim < 1 or bits.shape[-1] != 3:
        raise ValueError("phase-character inputs must end in three bit lanes")
    modes = torch.arange(8, device=bits.device, dtype=torch.int64)
    lanes = torch.arange(3, device=bits.device, dtype=torch.int64)
    masks = modes[:, None].bitwise_right_shift(lanes[None, :]).bitwise_and(1)
    angles = bits.to(dtype=torch.float32) * math.pi
    return torch.cos(angles @ masks.to(dtype=torch.float32).T)


def full_adder_truth_table(
    *, device: torch.device | None = None
) -> tuple[Tensor, Tensor]:
    """Return the eight input triples and signed sum/carry targets."""
    indices = torch.arange(8, device=device, dtype=torch.int64)
    bits = torch.stack(
        tuple(indices.bitwise_right_shift(lane).bitwise_and(1) for lane in range(3)),
        dim=-1,
    )
    total = bits.sum(dim=-1)
    targets = torch.stack((total.remainder(2), total.floor_divide(2)), dim=-1)
    return bits.to(dtype=torch.float32), targets.to(dtype=torch.float32) * 2.0 - 1.0


def exact_full_adder_coefficients(*, device: torch.device | None = None) -> Tensor:
    """Return the exact Walsh coefficients for signed sum and carry outputs."""
    inputs, targets = full_adder_truth_table(device=device)
    input_bits = inputs.to(dtype=torch.int64)
    masks = torch.tensor(
        [[(mask >> bit) & 1 for bit in range(3)] for mask in range(8)],
        dtype=torch.int64,
        device=inputs.device,
    )
    parity = (input_bits @ masks.T).remainder(2)
    characters = (1 - 2 * parity).to(dtype=torch.float32)
    return targets.T @ characters / 8


class PhaseFullAdderCircuit(nn.Module):
    """A two-output linear circuit over the Fourier characters of C2^3."""

    coefficients: nn.Parameter

    def __init__(self, *, seed: int = 1847293651) -> None:
        super().__init__()
        self.coefficients = nn.Parameter(torch.empty(2, 8, dtype=torch.float32))
        generator = torch.Generator(device="cpu").manual_seed(seed)
        with torch.no_grad():
            self.coefficients.uniform_(-0.1, 0.1, generator=generator)

    def forward(self, bits: Tensor) -> Tensor:
        return boolean_phase_characters(bits) @ self.coefficients.T


class PositionwisePhaseFullAdderCircuit(nn.Module):
    """An independent Fourier full-adder cell for each bit position."""

    coefficients: nn.Parameter

    def __init__(
        self,
        maximum_width: int,
        *,
        seed: int = 1847293651,
    ) -> None:
        super().__init__()
        if maximum_width < 1:
            raise ValueError("positionwise calculator width must be positive")
        self.maximum_width = maximum_width
        self.coefficients = nn.Parameter(
            torch.empty(maximum_width, 2, 8, dtype=torch.float32)
        )
        generator = torch.Generator(device="cpu").manual_seed(seed)
        with torch.no_grad():
            self.coefficients.uniform_(-0.1, 0.1, generator=generator)

    def forward(self, bits: Tensor, *, position: int) -> Tensor:
        if not 0 <= position < self.maximum_width:
            raise ValueError("bit position lies outside the positionwise calculator")
        return boolean_phase_characters(bits) @ self.coefficients[position].T

    def forward_at_positions(self, bits: Tensor, positions: Tensor) -> Tensor:
        """Evaluate independently parameterized cells at broadcast positions."""
        if bits.ndim < 1 or bits.shape[-1] != 3:
            raise ValueError("positionwise inputs must end in three bit lanes")
        if positions.shape != bits.shape[:-1]:
            raise ValueError("physical positions must match the input batch shape")
        if positions.dtype != torch.int64:
            raise ValueError("physical positions must use int64 indices")
        if bool(torch.any(positions < 0)) or bool(
            torch.any(positions >= self.maximum_width)
        ):
            raise ValueError("physical position lies outside the cell bank")
        characters = boolean_phase_characters(bits)
        coefficients = self.coefficients[positions]
        return torch.einsum("...k,...ok->...o", characters, coefficients)


@torch.no_grad()
def snap_full_adder_to_half_grid_(
    circuit: PhaseFullAdderCircuit,
    *,
    tolerance: float = 1.0e-3,
) -> float:
    """Snap learned coefficients to half-integers and return max displacement."""
    if tolerance < 0:
        raise ValueError("tolerance must be nonnegative")

    coefficients = circuit.coefficients
    snapped = torch.round(coefficients * 2) / 2
    max_displacement = float((snapped - coefficients).abs().max().item())
    if max_displacement > tolerance:
        raise ValueError(
            "coefficients are not within the requested half-grid tolerance: "
            f"{max_displacement:.9g} > {tolerance:.9g}"
        )

    expected = exact_full_adder_coefficients(device=coefficients.device).to(
        dtype=coefficients.dtype
    )
    if not torch.equal(snapped, expected):
        raise ValueError("nearest half-grid point is not the exact full-adder circuit")

    coefficients.copy_(snapped)
    return max_displacement


def train_phase_full_adder(
    config: PhaseAdderTrainingConfig,
    *,
    device: torch.device | None = None,
) -> tuple[PhaseFullAdderCircuit, tuple[float, ...]]:
    """Fit the local phase circuit by gradient descent on the full truth table."""
    if config.steps < 1:
        raise ValueError("training steps must be positive")
    if config.learning_rate <= 0.0:
        raise ValueError("learning rate must be positive")
    execution_device = torch.device("cpu") if device is None else device
    circuit = PhaseFullAdderCircuit(seed=config.seed).to(device=execution_device)
    inputs, targets = full_adder_truth_table(device=execution_device)
    optimizer = torch.optim.Adam(circuit.parameters(), lr=config.learning_rate)
    losses: list[float] = []
    for _ in range(config.steps):
        optimizer.zero_grad(set_to_none=True)
        loss = F.mse_loss(circuit(inputs), targets)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return circuit, tuple(losses)


def signed_sum_bits(left: Tensor, right: Tensor, *, width: int) -> Tensor:
    """Encode the exact unsigned sum as signed output bits, least-significant first."""
    if width < 1:
        raise ValueError("calculator width must be positive")
    total = left.to(dtype=torch.int64) + right.to(dtype=torch.int64)
    lanes = tuple(
        total.bitwise_right_shift(index).bitwise_and(1) for index in range(width + 1)
    )
    return torch.stack(lanes, dim=-1).to(dtype=torch.float32) * 2.0 - 1.0


def differentiable_add_unsigned(
    circuit: PhaseFullAdderCircuit,
    left: Tensor,
    right: Tensor,
    *,
    width: int,
) -> Tensor:
    """Roll out signed sum bits while keeping intermediate carry phases differentiable."""
    if width < 1:
        raise ValueError("calculator width must be positive")
    if left.shape != right.shape:
        raise ValueError("calculator operands must have matching shapes")
    left_work = left.to(device=circuit.coefficients.device, dtype=torch.int64)
    right_work = right.to(device=circuit.coefficients.device, dtype=torch.int64)
    carry_bit = torch.zeros_like(left_work, dtype=torch.float32)
    sum_outputs: list[Tensor] = []
    carry_signed = torch.full_like(carry_bit, -1.0)
    for bit_index in range(width):
        inputs = torch.stack(
            (
                left_work.bitwise_right_shift(bit_index)
                .bitwise_and(1)
                .to(dtype=torch.float32),
                right_work.bitwise_right_shift(bit_index)
                .bitwise_and(1)
                .to(dtype=torch.float32),
                carry_bit,
            ),
            dim=-1,
        )
        signed_outputs = circuit(inputs)
        sum_outputs.append(signed_outputs[..., 0])
        carry_signed = signed_outputs[..., 1]
        carry_bit = 0.5 * (carry_signed + 1.0)
    return torch.stack((*sum_outputs, carry_signed), dim=-1)


def differentiable_add_unsigned_positionwise(
    circuit: PositionwisePhaseFullAdderCircuit,
    left: Tensor,
    right: Tensor,
    *,
    width: int,
) -> Tensor:
    """Roll out addition through independent cells indexed by bit position."""
    if width < 1:
        raise ValueError("calculator width must be positive")
    if width > circuit.maximum_width:
        raise ValueError("calculator width exceeds the positionwise cell bank")
    if left.shape != right.shape:
        raise ValueError("calculator operands must have matching shapes")
    left_work = left.to(device=circuit.coefficients.device, dtype=torch.int64)
    right_work = right.to(device=circuit.coefficients.device, dtype=torch.int64)
    carry_bit = torch.zeros_like(left_work, dtype=torch.float32)
    sum_outputs: list[Tensor] = []
    carry_signed = torch.full_like(carry_bit, -1.0)
    for bit_index in range(width):
        inputs = torch.stack(
            (
                left_work.bitwise_right_shift(bit_index)
                .bitwise_and(1)
                .to(dtype=torch.float32),
                right_work.bitwise_right_shift(bit_index)
                .bitwise_and(1)
                .to(dtype=torch.float32),
                carry_bit,
            ),
            dim=-1,
        )
        signed_outputs = circuit(inputs, position=bit_index)
        sum_outputs.append(signed_outputs[..., 0])
        carry_signed = signed_outputs[..., 1]
        carry_bit = 0.5 * (carry_signed + 1.0)
    return torch.stack((*sum_outputs, carry_signed), dim=-1)


def differentiable_add_unsigned_positionwise_offsets(
    circuit: PositionwisePhaseFullAdderCircuit,
    left: Tensor,
    right: Tensor,
    *,
    width: int,
    offsets: Tensor,
) -> Tensor:
    """Roll out every declared cyclic placement of a logical ripple."""
    if width < 1:
        raise ValueError("calculator width must be positive")
    if width > circuit.maximum_width:
        raise ValueError("logical width exceeds the positionwise cell bank")
    if left.shape != right.shape or left.ndim != 1:
        raise ValueError("offset calculator operands must be matching vectors")
    if offsets.ndim != 1 or offsets.dtype != torch.int64:
        raise ValueError("offsets must be an int64 vector")
    device = circuit.coefficients.device
    left_work = left.to(device=device, dtype=torch.int64)
    right_work = right.to(device=device, dtype=torch.int64)
    offsets_work = offsets.to(device=device)
    operand_shape = (offsets_work.numel(), left_work.numel())
    carry_bit = torch.zeros(operand_shape, device=device, dtype=torch.float32)
    sum_outputs: list[Tensor] = []
    carry_signed = torch.full_like(carry_bit, -1.0)
    for bit_index in range(width):
        left_bit = (
            left_work.bitwise_right_shift(bit_index)
            .bitwise_and(1)
            .to(dtype=torch.float32)
            .expand(operand_shape)
        )
        right_bit = (
            right_work.bitwise_right_shift(bit_index)
            .bitwise_and(1)
            .to(dtype=torch.float32)
            .expand(operand_shape)
        )
        inputs = torch.stack((left_bit, right_bit, carry_bit), dim=-1)
        positions = (
            offsets_work[:, None] + bit_index
        ).remainder(circuit.maximum_width).expand(operand_shape)
        signed_outputs = circuit.forward_at_positions(inputs, positions)
        sum_outputs.append(signed_outputs[..., 0])
        carry_signed = signed_outputs[..., 1]
        carry_bit = 0.5 * (carry_signed + 1.0)
    return torch.stack((*sum_outputs, carry_signed), dim=-1)


def cyclic_role_exposure_counts(
    training_widths: tuple[int, ...],
    *,
    maximum_width: int,
) -> Tensor:
    """Count logical ripple roles seen by every cyclic physical cell."""
    if maximum_width < 1:
        raise ValueError("maximum width must be positive")
    if not training_widths or min(training_widths) < 1:
        raise ValueError("training widths must be positive")
    if max(training_widths) > maximum_width:
        raise ValueError("training width exceeds the physical cell bank")
    maximum_role = max(training_widths)
    counts = torch.zeros(maximum_width, maximum_role, dtype=torch.int64)
    for width in training_widths:
        for offset in range(maximum_width):
            for logical_role in range(width):
                physical = (offset + logical_role) % maximum_width
                counts[physical, logical_role] += 1
    return counts


@torch.no_grad()
def transport_shared_cell_to_positionwise(
    shared: PhaseFullAdderCircuit,
    *,
    maximum_width: int,
) -> PositionwisePhaseFullAdderCircuit:
    """Copy one learned cell into untied physical storage for inference."""
    bank = PositionwisePhaseFullAdderCircuit(maximum_width).to(
        device=shared.coefficients.device
    )
    bank.coefficients.copy_(
        shared.coefficients.detach().expand(maximum_width, -1, -1)
    )
    return bank


def train_phase_adder_end_to_end(
    config: EndToEndPhaseAdderTrainingConfig,
    *,
    device: torch.device | None = None,
) -> tuple[PhaseFullAdderCircuit, tuple[float, ...]]:
    """Train from complete addition answers with every intermediate carry latent."""
    if config.steps < 1:
        raise ValueError("training steps must be positive")
    if config.learning_rate <= 0.0:
        raise ValueError("learning rate must be positive")
    if not config.training_widths or min(config.training_widths) < 2:
        raise ValueError("end-to-end training widths must all be at least two")
    execution_device = torch.device("cpu") if device is None else device
    circuit = PhaseFullAdderCircuit(seed=config.seed).to(device=execution_device)
    panels: list[tuple[Tensor, Tensor, Tensor, int]] = []
    for width in config.training_widths:
        values = torch.arange(1 << width, device=execution_device, dtype=torch.int64)
        left, right = torch.meshgrid(values, values, indexing="ij")
        flat_left = left.flatten()
        flat_right = right.flatten()
        panels.append(
            (
                flat_left,
                flat_right,
                signed_sum_bits(flat_left, flat_right, width=width),
                width,
            )
        )
    optimizer = torch.optim.Adam(circuit.parameters(), lr=config.learning_rate)
    losses: list[float] = []
    for _ in range(config.steps):
        optimizer.zero_grad(set_to_none=True)
        loss = torch.zeros((), device=execution_device)
        for left, right, targets, width in panels:
            prediction = differentiable_add_unsigned(circuit, left, right, width=width)
            loss = loss + F.mse_loss(prediction, targets) / len(panels)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return circuit, tuple(losses)


def train_positionwise_phase_adder_end_to_end(
    config: EndToEndPhaseAdderTrainingConfig,
    *,
    maximum_width: int,
    device: torch.device | None = None,
) -> tuple[PositionwisePhaseFullAdderCircuit, tuple[float, ...]]:
    """Train independent position cells from the same latent-carry panels."""
    if config.steps < 1:
        raise ValueError("training steps must be positive")
    if config.learning_rate <= 0.0:
        raise ValueError("learning rate must be positive")
    if not config.training_widths or min(config.training_widths) < 2:
        raise ValueError("end-to-end training widths must all be at least two")
    if max(config.training_widths) > maximum_width:
        raise ValueError("training width exceeds the positionwise cell bank")
    execution_device = torch.device("cpu") if device is None else device
    circuit = PositionwisePhaseFullAdderCircuit(
        maximum_width,
        seed=config.seed,
    ).to(device=execution_device)
    panels: list[tuple[Tensor, Tensor, Tensor, int]] = []
    for width in config.training_widths:
        values = torch.arange(1 << width, device=execution_device, dtype=torch.int64)
        left, right = torch.meshgrid(values, values, indexing="ij")
        flat_left = left.flatten()
        flat_right = right.flatten()
        panels.append(
            (
                flat_left,
                flat_right,
                signed_sum_bits(flat_left, flat_right, width=width),
                width,
            )
        )
    optimizer = torch.optim.Adam(circuit.parameters(), lr=config.learning_rate)
    losses: list[float] = []
    for _ in range(config.steps):
        optimizer.zero_grad(set_to_none=True)
        loss = torch.zeros((), device=execution_device)
        for left, right, targets, width in panels:
            prediction = differentiable_add_unsigned_positionwise(
                circuit,
                left,
                right,
                width=width,
            )
            loss = loss + F.mse_loss(prediction, targets) / len(panels)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return circuit, tuple(losses)


def train_balanced_positionwise_phase_adder_end_to_end(
    config: EndToEndPhaseAdderTrainingConfig,
    *,
    maximum_width: int,
    clone_shared_initialization: bool,
    device: torch.device | None = None,
) -> tuple[PositionwisePhaseFullAdderCircuit, tuple[float, ...]]:
    """Train every untied cell under the same cyclic logical-role exposure."""
    if config.steps < 1:
        raise ValueError("training steps must be positive")
    if config.learning_rate <= 0.0:
        raise ValueError("learning rate must be positive")
    if not config.training_widths or min(config.training_widths) < 2:
        raise ValueError("end-to-end training widths must all be at least two")
    if maximum_width < max(config.training_widths):
        raise ValueError("training width exceeds the positionwise cell bank")
    execution_device = torch.device("cpu") if device is None else device
    circuit = PositionwisePhaseFullAdderCircuit(
        maximum_width,
        seed=config.seed,
    ).to(device=execution_device)
    if clone_shared_initialization:
        shared_initial = PhaseFullAdderCircuit(seed=config.seed).to(
            device=execution_device
        )
        with torch.no_grad():
            circuit.coefficients.copy_(
                shared_initial.coefficients.expand(maximum_width, -1, -1)
            )
    panels: list[tuple[Tensor, Tensor, Tensor, int]] = []
    for width in config.training_widths:
        values = torch.arange(1 << width, device=execution_device, dtype=torch.int64)
        left, right = torch.meshgrid(values, values, indexing="ij")
        flat_left = left.flatten()
        flat_right = right.flatten()
        panels.append(
            (
                flat_left,
                flat_right,
                signed_sum_bits(flat_left, flat_right, width=width),
                width,
            )
        )
    offsets = torch.arange(maximum_width, device=execution_device, dtype=torch.int64)
    optimizer = torch.optim.Adam(circuit.parameters(), lr=config.learning_rate)
    losses: list[float] = []
    for _ in range(config.steps):
        optimizer.zero_grad(set_to_none=True)
        gradient_matched_loss = torch.zeros((), device=execution_device)
        for left, right, targets, width in panels:
            prediction = differentiable_add_unsigned_positionwise_offsets(
                circuit,
                left,
                right,
                width=width,
                offsets=offsets,
            )
            expanded_targets = targets.unsqueeze(0).expand(maximum_width, -1, -1)
            gradient_matched_loss = gradient_matched_loss + (
                maximum_width
                * F.mse_loss(prediction, expanded_targets)
                / len(panels)
            )
        gradient_matched_loss.backward()
        optimizer.step()
        losses.append(float(gradient_matched_loss.detach()) / maximum_width)
    return circuit, tuple(losses)


@torch.no_grad()
def add_unsigned(
    circuit: PhaseFullAdderCircuit,
    left: Tensor,
    right: Tensor,
    *,
    width: int,
) -> Tensor:
    """Compose the learned shared cell as an unsigned ripple-carry calculator."""
    if width < 1:
        raise ValueError("calculator width must be positive")
    if left.shape != right.shape:
        raise ValueError("calculator operands must have matching shapes")
    return_device = left.device
    circuit_device = circuit.coefficients.device
    left_work = left.to(device=circuit_device, dtype=torch.int64)
    right_work = right.to(device=circuit_device, dtype=torch.int64)
    limit = 1 << width
    if bool(torch.any(left_work < 0)) or bool(torch.any(left_work >= limit)):
        raise ValueError("left operand is outside the unsigned width")
    if bool(torch.any(right_work < 0)) or bool(torch.any(right_work >= limit)):
        raise ValueError("right operand is outside the unsigned width")

    carry = torch.zeros_like(left_work)
    result = torch.zeros_like(left_work)
    for bit_index in range(width):
        inputs = torch.stack(
            (
                left_work.bitwise_right_shift(bit_index).bitwise_and(1),
                right_work.bitwise_right_shift(bit_index).bitwise_and(1),
                carry,
            ),
            dim=-1,
        ).to(dtype=torch.float32)
        signed_outputs = circuit(inputs)
        sum_bit = (signed_outputs[..., 0] >= 0.0).to(dtype=torch.int64)
        carry = (signed_outputs[..., 1] >= 0.0).to(dtype=torch.int64)
        result = result.bitwise_or(sum_bit.bitwise_left_shift(bit_index))
    result = result.bitwise_or(carry.bitwise_left_shift(width))
    return result.to(device=return_device)


@torch.no_grad()
def add_unsigned_positionwise(
    circuit: PositionwisePhaseFullAdderCircuit,
    left: Tensor,
    right: Tensor,
    *,
    width: int,
) -> Tensor:
    """Compose an unshared cell bank as an unsigned ripple-carry calculator."""
    if width < 1:
        raise ValueError("calculator width must be positive")
    if width > circuit.maximum_width:
        raise ValueError("calculator width exceeds the positionwise cell bank")
    if left.shape != right.shape:
        raise ValueError("calculator operands must have matching shapes")
    return_device = left.device
    circuit_device = circuit.coefficients.device
    left_work = left.to(device=circuit_device, dtype=torch.int64)
    right_work = right.to(device=circuit_device, dtype=torch.int64)
    limit = 1 << width
    if bool(torch.any(left_work < 0)) or bool(torch.any(left_work >= limit)):
        raise ValueError("left operand is outside the unsigned width")
    if bool(torch.any(right_work < 0)) or bool(torch.any(right_work >= limit)):
        raise ValueError("right operand is outside the unsigned width")

    carry = torch.zeros_like(left_work)
    result = torch.zeros_like(left_work)
    for bit_index in range(width):
        inputs = torch.stack(
            (
                left_work.bitwise_right_shift(bit_index).bitwise_and(1),
                right_work.bitwise_right_shift(bit_index).bitwise_and(1),
                carry,
            ),
            dim=-1,
        ).to(dtype=torch.float32)
        signed_outputs = circuit(inputs, position=bit_index)
        sum_bit = (signed_outputs[..., 0] >= 0.0).to(dtype=torch.int64)
        carry = (signed_outputs[..., 1] >= 0.0).to(dtype=torch.int64)
        result = result.bitwise_or(sum_bit.bitwise_left_shift(bit_index))
    result = result.bitwise_or(carry.bitwise_left_shift(width))
    return result.to(device=return_device)
