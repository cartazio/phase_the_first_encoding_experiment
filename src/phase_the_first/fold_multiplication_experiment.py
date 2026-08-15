"""Panels and measurements for frozen-argument fold multiplication.

Author: Carter Schonwald
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import cast

import torch
from torch import Tensor

from phase_the_first.fold_multiplication import multiplication_metrics
from phase_the_first.phase_calculator_recurrence import CalculatorCircuit
from phase_the_first.randomness import validate_seed_root_hex


@dataclass(frozen=True)
class FoldMultiplicationConfig:
    evaluation_root_seed_hex: str
    exhaustive_widths: tuple[int, ...] = (1, 2, 3, 4, 5, 6)
    sampled_widths: tuple[int, ...] = (8, 12, 15)
    sampled_pairs_per_width: int = 4_096

    def __post_init__(self) -> None:
        validate_seed_root_hex(self.evaluation_root_seed_hex)
        if self.sampled_pairs_per_width < 1:
            raise ValueError("multiplication sample count must be positive")
        if not self.exhaustive_widths or tuple(sorted(self.exhaustive_widths)) != (
            self.exhaustive_widths
        ):
            raise ValueError("exhaustive multiplication widths must be sorted")
        if not self.sampled_widths or tuple(sorted(self.sampled_widths)) != (
            self.sampled_widths
        ):
            raise ValueError("sampled multiplication widths must be sorted")
        if len(set(self.exhaustive_widths)) != len(self.exhaustive_widths):
            raise ValueError("exhaustive multiplication widths must be unique")
        if len(set(self.sampled_widths)) != len(self.sampled_widths):
            raise ValueError("sampled multiplication widths must be unique")
        if set(self.exhaustive_widths) & set(self.sampled_widths):
            raise ValueError("exhaustive and sampled multiplication widths must differ")
        all_widths = self.exhaustive_widths + self.sampled_widths
        if min(all_widths) < 1:
            raise ValueError("multiplication widths must be positive")
        if max(all_widths) > 15:
            raise ValueError("paired calculator-bank evaluation is limited to width 15")


def config_from_json_value(value: object) -> FoldMultiplicationConfig:
    if not isinstance(value, dict):
        raise TypeError("fold multiplication experiment_config must be an object")
    raw = cast(dict[str, object], value)
    root = raw.get("evaluation_root_seed_hex")
    if not isinstance(root, str):
        raise TypeError("fold multiplication evaluation root must be a string")
    count = raw.get("sampled_pairs_per_width")
    if not isinstance(count, int):
        raise TypeError("fold multiplication sample count must be an integer")
    widths: dict[str, tuple[int, ...]] = {}
    for name in ("exhaustive_widths", "sampled_widths"):
        item = raw.get(name)
        if not isinstance(item, list):
            raise TypeError(f"fold multiplication {name} must be a list")
        elements = cast(list[object], item)
        if any(not isinstance(element, int) for element in elements):
            raise TypeError(f"fold multiplication {name} must contain integers")
        widths[name] = tuple(cast(list[int], elements))
    return FoldMultiplicationConfig(
        evaluation_root_seed_hex=root,
        exhaustive_widths=widths["exhaustive_widths"],
        sampled_widths=widths["sampled_widths"],
        sampled_pairs_per_width=count,
    )


def derive_seed(root_hex: str, domain: str) -> int:
    validate_seed_root_hex(root_hex)
    digest = hashlib.sha3_256(
        b"nested-fold-shift-add-multiplication/v1\0"
        + domain.encode("utf-8")
        + b"\0"
        + bytes.fromhex(root_hex)
    ).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


def exhaustive_operands(width: int) -> tuple[Tensor, Tensor]:
    values = torch.arange(1 << width, dtype=torch.int64)
    left, right = torch.meshgrid(values, values, indexing="ij")
    return left.flatten(), right.flatten()


def sampled_operands(
    config: FoldMultiplicationConfig, width: int
) -> tuple[Tensor, Tensor]:
    if width not in config.sampled_widths:
        raise ValueError("requested multiplication width is not sampled")
    generator = torch.Generator(device="cpu").manual_seed(
        derive_seed(config.evaluation_root_seed_hex, f"operand-pairs/width-{width}")
    )
    limit = 1 << width
    return (
        torch.randint(
            limit,
            (config.sampled_pairs_per_width,),
            generator=generator,
            dtype=torch.int64,
        ),
        torch.randint(
            limit,
            (config.sampled_pairs_per_width,),
            generator=generator,
            dtype=torch.int64,
        ),
    )


def evaluate_circuit_multiplication(
    circuit: CalculatorCircuit,
    config: FoldMultiplicationConfig,
) -> dict[str, object]:
    exhaustive = {
        str(width): multiplication_metrics(
            circuit,
            *exhaustive_operands(width),
            width=width,
        )
        for width in config.exhaustive_widths
    }
    sampled = {
        str(width): multiplication_metrics(
            circuit,
            *sampled_operands(config, width),
            width=width,
        )
        for width in config.sampled_widths
    }
    measurements = (*exhaustive.values(), *sampled.values())
    return {
        "all_products_exact": all(
            measurement["mismatched_products"] == 0 for measurement in measurements
        ),
        "exhaustive_widths": exhaustive,
        "sampled_widths": sampled,
    }


def evaluate_source_models(
    models: dict[str, CalculatorCircuit],
    config: FoldMultiplicationConfig,
) -> dict[str, object]:
    return {
        name: evaluate_circuit_multiplication(circuit, config)
        for name, circuit in models.items()
    }


def evaluation_resource_accounting(
    config: FoldMultiplicationConfig,
) -> dict[str, object]:
    pairs_by_width = {
        **{str(width): (1 << width) ** 2 for width in config.exhaustive_widths},
        **{
            str(width): config.sampled_pairs_per_width
            for width in config.sampled_widths
        },
    }
    applications_by_width = {
        width_text: pairs * int(width_text) * (2 * int(width_text))
        for width_text, pairs in pairs_by_width.items()
    }
    return {
        "operand_pairs_by_width": pairs_by_width,
        "full_adder_applications_by_width_and_model": applications_by_width,
        "outer_fold_depth_by_width": {width: int(width) for width in pairs_by_width},
        "inner_fold_depth_by_width": {
            width: 2 * int(width) for width in pairs_by_width
        },
        "maximum_outer_fold_depth": max(
            config.exhaustive_widths + config.sampled_widths
        ),
        "maximum_inner_fold_depth": 2
        * max(config.exhaustive_widths + config.sampled_widths),
    }
