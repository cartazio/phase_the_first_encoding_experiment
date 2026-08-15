"""Nested-fold unsigned multiplication using learned full-adder arguments.

The outer fold walks multiplier bits. Each step conditionally shifts the
multiplicand and invokes the supplied ripple-addition fold. The structure is
fixed; only the full-adder circuit carried by the inner fold is learned.

Author: Carter Schonwald
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from phase_the_first.phase_calculator_recurrence import (
    CalculatorCircuit,
    hard_prediction,
)

MAXIMUM_INT64_OPERAND_WIDTH = 30


@dataclass(frozen=True)
class MultiplicationTrace:
    product: Tensor
    accumulators: tuple[Tensor, ...]
    exact_accumulators: tuple[Tensor, ...]
    overflow_counts: tuple[int, ...]


def _validate_operands(left: Tensor, right: Tensor, *, width: int) -> None:
    if not 1 <= width <= MAXIMUM_INT64_OPERAND_WIDTH:
        raise ValueError("multiplication width must lie between one and 30 bits")
    if left.shape != right.shape:
        raise ValueError("multiplication operands must have matching shapes")
    if left.dtype != torch.int64 or right.dtype != torch.int64:
        raise TypeError("multiplication operands must use int64")
    limit = 1 << width
    if bool(torch.any(left < 0)) or bool(torch.any(left >= limit)):
        raise ValueError("left multiplication operand is outside its width")
    if bool(torch.any(right < 0)) or bool(torch.any(right >= limit)):
        raise ValueError("right multiplication operand is outside its width")


@torch.no_grad()
def multiply_unsigned_trace(
    circuit: CalculatorCircuit,
    left: Tensor,
    right: Tensor,
    *,
    width: int,
) -> MultiplicationTrace:
    """Execute shift-add multiplication and preserve every outer-fold state."""
    _validate_operands(left, right, width=width)
    product_width = 2 * width
    product_limit = 1 << product_width
    accumulator = torch.zeros_like(left)
    exact_accumulator = torch.zeros_like(left)
    accumulators: list[Tensor] = []
    exact_accumulators: list[Tensor] = []
    overflow_counts: list[int] = []
    for multiplier_position in range(width):
        multiplier_bit = right.bitwise_right_shift(multiplier_position).bitwise_and(1)
        addend = (left * multiplier_bit).bitwise_left_shift(multiplier_position)
        predicted = hard_prediction(
            circuit,
            accumulator,
            addend,
            width=product_width,
        )
        overflow = predicted >= product_limit
        overflow_counts.append(int(overflow.sum().item()))
        accumulator = predicted.remainder(product_limit)
        exact_accumulator = exact_accumulator + addend
        accumulators.append(accumulator)
        exact_accumulators.append(exact_accumulator)
    return MultiplicationTrace(
        product=accumulator,
        accumulators=tuple(accumulators),
        exact_accumulators=tuple(exact_accumulators),
        overflow_counts=tuple(overflow_counts),
    )


@torch.no_grad()
def multiplication_metrics(
    circuit: CalculatorCircuit,
    left: Tensor,
    right: Tensor,
    *,
    width: int,
) -> dict[str, object]:
    trace = multiply_unsigned_trace(circuit, left, right, width=width)
    expected = left * right
    mismatched = trace.product != expected
    xor = trace.product.bitwise_xor(expected)
    product_width = 2 * width
    mismatches_by_bit = [
        int(xor.bitwise_right_shift(bit).bitwise_and(1).sum().item())
        for bit in range(product_width)
    ]
    state_mismatches = [
        int((predicted != exact).sum().item())
        for predicted, exact in zip(
            trace.accumulators,
            trace.exact_accumulators,
            strict=True,
        )
    ]
    first_divergent_outer_step = next(
        (
            step
            for step, mismatch_count in enumerate(state_mismatches)
            if mismatch_count > 0
        ),
        None,
    )
    return {
        "width": width,
        "pairs": left.numel(),
        "hard_correct": int((~mismatched).sum().item()),
        "mismatched_products": int(mismatched.sum().item()),
        "maximum_absolute_integer_error": int(
            torch.max(torch.abs(trace.product - expected)).item()
        ),
        "mismatches_by_product_bit": mismatches_by_bit,
        "outer_state_mismatches_after_step": state_mismatches,
        "first_divergent_outer_step": first_divergent_outer_step,
        "overflow_counts_after_step": list(trace.overflow_counts),
        "full_adder_applications": left.numel() * width * product_width,
    }
