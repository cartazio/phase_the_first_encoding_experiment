"""Exact GF(257) treatment and controls for radix-2 recurrence.

The exact NTT, inverse, and circular-convolution operations live in
:mod:`phase_the_first.gf257_ntt`. This module owns only the experiment's seed
domains, exposure policies, exact local system identification, and evaluation
measurements.

Author: Carter Schonwald
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, cast

import torch
from torch import Tensor

from phase_the_first.gf257_ntt import (
    GF257_MODULUS,
    GF257ButterflyCore,
    GF257StagewiseBank,
    direct_circular_convolution,
    direct_ntt,
    exact_butterfly_core,
    gf257_ntt_exact_observations,
    gf257_ntt_inverse_exact,
    gf257_ntt_inverse_shared,
    gf257_ntt_inverse_stagewise,
    gf257_ntt_shared,
    gf257_ntt_stagewise,
    infer_butterfly_core,
    radix2_stage_count,
    random_invertible_bank,
    transport_shared_core,
)
from phase_the_first.randomness import validate_seed_root_hex

MODEL_NAMES = (
    "exact_analytic",
    "shared_inferred",
    "prefix_stagewise",
    "balanced_seen_stagewise",
    "transported_shared",
)

type GF257Model = GF257ButterflyCore | GF257StagewiseBank | None
type JsonObject = dict[str, Any]


@dataclass(frozen=True)
class GF257NTTConfig:
    prefix_initialization_root_seed_hex: str
    balanced_initialization_root_seed_hex: str
    training_root_seed_hex: str
    evaluation_root_seed_hex: str
    training_lengths: tuple[int, ...] = (2, 4, 8, 16)
    evaluation_lengths: tuple[int, ...] = (2, 4, 8, 16, 32, 64, 128, 256)
    training_examples_per_length: int = 16
    evaluation_examples_per_length: int = 8

    def __post_init__(self) -> None:
        for root in (
            self.prefix_initialization_root_seed_hex,
            self.balanced_initialization_root_seed_hex,
            self.training_root_seed_hex,
            self.evaluation_root_seed_hex,
        ):
            validate_seed_root_hex(root)
        if (
            len(
                {
                    self.prefix_initialization_root_seed_hex,
                    self.balanced_initialization_root_seed_hex,
                    self.training_root_seed_hex,
                    self.evaluation_root_seed_hex,
                }
            )
            != 4
        ):
            raise ValueError("GF257 experiment root seeds must be pairwise distinct")
        if (
            self.training_examples_per_length < 1
            or self.evaluation_examples_per_length < 1
        ):
            raise ValueError("GF257 panel sizes must be positive")
        if not self.training_lengths or tuple(sorted(self.training_lengths)) != (
            self.training_lengths
        ):
            raise ValueError("GF257 training lengths must be nonempty and sorted")
        if not self.evaluation_lengths or tuple(sorted(self.evaluation_lengths)) != (
            self.evaluation_lengths
        ):
            raise ValueError("GF257 evaluation lengths must be nonempty and sorted")
        for length in (*self.training_lengths, *self.evaluation_lengths):
            radix2_stage_count(length)
        expected_training = tuple(
            1 << stage for stage in range(1, self.trained_stage_count + 1)
        )
        if self.training_lengths != expected_training:
            raise ValueError(
                "GF257 training lengths must cover a contiguous stage prefix"
            )
        if not set(self.training_lengths).issubset(self.evaluation_lengths):
            raise ValueError("GF257 evaluation must include every training length")
        if self.trained_stage_count >= self.maximum_stage_count:
            raise ValueError(
                "GF257 evaluation requires at least one unseen radix-2 stage"
            )

    @property
    def trained_stage_count(self) -> int:
        return radix2_stage_count(max(self.training_lengths))

    @property
    def maximum_stage_count(self) -> int:
        return radix2_stage_count(max(self.evaluation_lengths))

    @property
    def prefix_initialization_seed(self) -> int:
        return derive_seed(
            self.prefix_initialization_root_seed_hex,
            "prefix-stagewise-bank",
        )

    @property
    def balanced_initialization_seed(self) -> int:
        return derive_seed(
            self.balanced_initialization_root_seed_hex,
            "balanced-stagewise-bank",
        )


@dataclass(frozen=True)
class GF257NTTTrainingOutcome:
    shared: GF257ButterflyCore
    prefix: GF257StagewiseBank
    balanced: GF257StagewiseBank
    transported: GF257StagewiseBank
    observation_counts: dict[str, tuple[int, ...]]

    def models(self) -> dict[str, GF257Model]:
        return {
            "exact_analytic": None,
            "shared_inferred": self.shared,
            "prefix_stagewise": self.prefix,
            "balanced_seen_stagewise": self.balanced,
            "transported_shared": self.transported,
        }


def config_from_json_value(value: object) -> GF257NTTConfig:
    if not isinstance(value, dict):
        raise TypeError("GF257 experiment_config must be a JSON object")
    raw = cast(dict[str, object], value)
    roots: dict[str, str] = {}
    for name in (
        "prefix_initialization_root_seed_hex",
        "balanced_initialization_root_seed_hex",
        "training_root_seed_hex",
        "evaluation_root_seed_hex",
    ):
        item = raw.get(name)
        if not isinstance(item, str):
            raise TypeError(f"GF257 experiment_config.{name} must be a string")
        roots[name] = item
    counts: dict[str, int] = {}
    for name in (
        "training_examples_per_length",
        "evaluation_examples_per_length",
    ):
        item = raw.get(name)
        if not isinstance(item, int):
            raise TypeError(f"GF257 experiment_config.{name} must be an integer")
        counts[name] = item
    lengths: dict[str, tuple[int, ...]] = {}
    for name in ("training_lengths", "evaluation_lengths"):
        item = raw.get(name)
        if not isinstance(item, list):
            raise TypeError(f"GF257 experiment_config.{name} must be a list")
        elements = cast(list[object], item)
        if any(not isinstance(element, int) for element in elements):
            raise TypeError(f"GF257 experiment_config.{name} must contain integers")
        lengths[name] = tuple(cast(list[int], elements))
    return GF257NTTConfig(
        prefix_initialization_root_seed_hex=roots[
            "prefix_initialization_root_seed_hex"
        ],
        balanced_initialization_root_seed_hex=roots[
            "balanced_initialization_root_seed_hex"
        ],
        training_root_seed_hex=roots["training_root_seed_hex"],
        evaluation_root_seed_hex=roots["evaluation_root_seed_hex"],
        training_lengths=lengths["training_lengths"],
        evaluation_lengths=lengths["evaluation_lengths"],
        training_examples_per_length=counts["training_examples_per_length"],
        evaluation_examples_per_length=counts["evaluation_examples_per_length"],
    )


def derive_seed(root_hex: str, domain: str) -> int:
    validate_seed_root_hex(root_hex)
    digest = hashlib.sha3_256(
        b"gf257-exact-radix2-recurrence/v1\0"
        + domain.encode("utf-8")
        + b"\0"
        + bytes.fromhex(root_hex)
    ).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


def field_panel(
    root_hex: str,
    *,
    domain: str,
    examples: int,
    length: int,
) -> Tensor:
    if examples < 1:
        raise ValueError("GF257 panel must contain an example")
    radix2_stage_count(length)
    generator = torch.Generator(device="cpu").manual_seed(
        derive_seed(root_hex, f"{domain}/length-{length}")
    )
    return torch.randint(
        GF257_MODULUS,
        (examples, length),
        generator=generator,
        dtype=torch.int64,
    )


def _append_observations(
    pairs_by_stage: list[list[Tensor]],
    outputs_by_stage: list[list[Tensor]],
    *,
    physical_stage: int,
    pairs: Tensor,
    outputs: Tensor,
) -> None:
    pairs_by_stage[physical_stage].append(pairs.reshape(-1, 2))
    outputs_by_stage[physical_stage].append(outputs.reshape(-1, 2))


def _infer_stage(
    pairs: list[Tensor],
    outputs: list[Tensor],
) -> GF257ButterflyCore:
    if not pairs or not outputs:
        raise ValueError("cannot identify a GF257 core without observations")
    return infer_butterfly_core(torch.cat(pairs), torch.cat(outputs))


def train_gf257_ntt(config: GF257NTTConfig) -> GF257NTTTrainingOutcome:
    maximum_stages = config.maximum_stage_count
    trained_stages = config.trained_stage_count
    prefix_initial = random_invertible_bank(
        maximum_stages,
        seed=config.prefix_initialization_seed,
    )
    balanced_initial = random_invertible_bank(
        maximum_stages,
        seed=config.balanced_initialization_seed,
    )
    shared_pairs: list[Tensor] = []
    shared_outputs: list[Tensor] = []
    prefix_pairs: list[list[Tensor]] = [[] for _stage in range(maximum_stages)]
    prefix_outputs: list[list[Tensor]] = [[] for _stage in range(maximum_stages)]
    balanced_pairs: list[list[Tensor]] = [[] for _stage in range(maximum_stages)]
    balanced_outputs: list[list[Tensor]] = [[] for _stage in range(maximum_stages)]

    for length in config.training_lengths:
        panel = field_panel(
            config.training_root_seed_hex,
            domain="local-identification",
            examples=config.training_examples_per_length,
            length=length,
        )
        _result, _traces, stage_pairs, stage_outputs = gf257_ntt_exact_observations(
            panel
        )
        for logical_stage, (pairs, outputs) in enumerate(
            zip(stage_pairs, stage_outputs, strict=True)
        ):
            flattened_pairs = pairs.reshape(-1, 2)
            flattened_outputs = outputs.reshape(-1, 2)
            shared_pairs.append(flattened_pairs)
            shared_outputs.append(flattened_outputs)
            _append_observations(
                prefix_pairs,
                prefix_outputs,
                physical_stage=logical_stage,
                pairs=pairs,
                outputs=outputs,
            )
            for offset in range(trained_stages):
                _append_observations(
                    balanced_pairs,
                    balanced_outputs,
                    physical_stage=(logical_stage + offset) % trained_stages,
                    pairs=pairs,
                    outputs=outputs,
                )

    shared = infer_butterfly_core(torch.cat(shared_pairs), torch.cat(shared_outputs))
    prefix_cores = list(prefix_initial.cores)
    balanced_cores = list(balanced_initial.cores)
    for stage in range(trained_stages):
        prefix_cores[stage] = _infer_stage(prefix_pairs[stage], prefix_outputs[stage])
        balanced_cores[stage] = _infer_stage(
            balanced_pairs[stage], balanced_outputs[stage]
        )
    prefix = GF257StagewiseBank(tuple(prefix_cores))
    balanced = GF257StagewiseBank(tuple(balanced_cores))
    transported = transport_shared_core(shared, maximum_stages=maximum_stages)
    return GF257NTTTrainingOutcome(
        shared=shared,
        prefix=prefix,
        balanced=balanced,
        transported=transported,
        observation_counts={
            "shared_inferred": (sum(panel.shape[0] for panel in shared_pairs),),
            "prefix_stagewise": tuple(
                sum(panel.shape[0] for panel in stage) for stage in prefix_pairs
            ),
            "balanced_seen_stagewise": tuple(
                sum(panel.shape[0] for panel in stage) for stage in balanced_pairs
            ),
            "transported_shared": (0,) * maximum_stages,
        },
    )


def _forward(model: GF257Model, values: Tensor) -> tuple[Tensor, tuple[Tensor, ...]]:
    if model is None:
        result, traces, _pairs, _outputs = gf257_ntt_exact_observations(values)
        return result, traces
    if isinstance(model, GF257ButterflyCore):
        return gf257_ntt_shared(model, values)
    return gf257_ntt_stagewise(model, values)


def _inverse(model: GF257Model, values: Tensor) -> Tensor:
    if model is None:
        return gf257_ntt_inverse_exact(values)
    if isinstance(model, GF257ButterflyCore):
        return gf257_ntt_inverse_shared(model, values)
    return gf257_ntt_inverse_stagewise(model, values)


def _mismatch(predicted: Tensor, expected: Tensor) -> JsonObject:
    if predicted.shape != expected.shape:
        raise ValueError("GF257 comparison tensors must have matching shapes")
    differing = predicted != expected
    per_example = differing.reshape(differing.shape[0], -1).any(dim=-1)
    mismatched_values = int(differing.sum().item())
    return {
        "mismatched_values": mismatched_values,
        "total_values": predicted.numel(),
        "examples_with_any_mismatch": int(per_example.sum().item()),
        "all_exact": mismatched_values == 0,
    }


def _coefficient_measurements(
    model: GF257Model,
    maximum_stages: int,
) -> JsonObject:
    exact = exact_butterfly_core()
    if model is None:
        cores = (exact,) * maximum_stages
    elif isinstance(model, GF257ButterflyCore):
        cores = (model,) * maximum_stages
    else:
        cores = model.cores
    return {
        "exact_core_by_stage": [core == exact for core in cores],
        "coefficients_by_stage": [core.coefficients for core in cores],
    }


def evaluate_gf257_ntt(
    outcome: GF257NTTTrainingOutcome,
    config: GF257NTTConfig,
) -> dict[str, JsonObject]:
    evaluations: dict[str, JsonObject] = {}
    for model_name, model in outcome.models().items():
        lengths: dict[str, JsonObject] = {}
        all_exact_checks_pass = True
        for length in config.evaluation_lengths:
            left = field_panel(
                config.evaluation_root_seed_hex,
                domain="left-operands",
                examples=config.evaluation_examples_per_length,
                length=length,
            )
            right = field_panel(
                config.evaluation_root_seed_hex,
                domain="right-operands",
                examples=config.evaluation_examples_per_length,
                length=length,
            )
            direct_forward = direct_ntt(left)
            exact_forward, exact_traces, _pairs, _outputs = (
                gf257_ntt_exact_observations(left)
            )
            predicted_forward, predicted_traces = _forward(model, left)
            forward = _mismatch(predicted_forward, direct_forward)
            direct_inverse = _mismatch(_inverse(model, direct_forward), left)
            roundtrip = _mismatch(_inverse(model, predicted_forward), left)
            right_forward, _right_traces = _forward(model, right)
            predicted_convolution = _inverse(
                model,
                torch.remainder(
                    predicted_forward * right_forward,
                    GF257_MODULUS,
                ),
            )
            convolution = _mismatch(
                predicted_convolution,
                direct_circular_convolution(left, right),
            )
            stagewise = [
                _mismatch(predicted, expected)
                for predicted, expected in zip(
                    predicted_traces, exact_traces, strict=True
                )
            ]
            factorization_oracle = _mismatch(exact_forward, direct_forward)
            length_exact = all(
                measurement["all_exact"]
                for measurement in (
                    forward,
                    direct_inverse,
                    roundtrip,
                    convolution,
                    factorization_oracle,
                    *stagewise,
                )
            )
            all_exact_checks_pass = all_exact_checks_pass and length_exact
            lengths[str(length)] = {
                "forward_vs_direct": forward,
                "inverse_of_direct": direct_inverse,
                "roundtrip": roundtrip,
                "convolution": convolution,
                "stagewise_forward": stagewise,
                "analytic_factorization_vs_direct": factorization_oracle,
                "all_exact_checks_pass": length_exact,
            }
        evaluations[model_name] = {
            "all_exact_checks_pass": all_exact_checks_pass,
            "lengths": lengths,
            "coefficients": _coefficient_measurements(
                model, config.maximum_stage_count
            ),
            "local_observations_by_stage": outcome.observation_counts.get(
                model_name,
                (0,) * config.maximum_stage_count,
            ),
        }
    return evaluations
