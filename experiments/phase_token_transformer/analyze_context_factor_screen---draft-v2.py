# pyright: strict

"""Analyze one sealed 2^4 context-factor prose screen.

The input boundary rejects partial cubes, mixed experimental strata, and any
screen payload that materialized or evaluated test data.  Walsh terms retain a
fixed mask order; the analysis makes no architecture-ordering claim.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal, cast
from zoneinfo import ZoneInfo

AUTHOR = "Carter Schonwald"
ARTIFACT_VERSION = 2
TRANSFORMER_SCHEMA_VERSION = 10
EQUALITY_BAND_BPB = 1e-4
MINIMUM_SCIENTIFIC_UPDATES = 1_000
FLOAT_RELATIVE_TOLERANCE = 1e-12
FLOAT_ABSOLUTE_TOLERANCE = 1e-12

type Factor = Literal["position", "line", "paragraph", "flags"]
type Resolution = Literal["equal_within_band", "separated_at_observed_root"]
type ObservedDirection = Literal[
    "equal_within_band",
    "lower_bpb_for_positive_contrast",
    "higher_bpb_for_positive_contrast",
]
type ArmBits = tuple[bool, bool, bool, bool]

FACTOR_ORDER: tuple[Factor, ...] = (
    "position",
    "line",
    "paragraph",
    "flags",
)
CANONICAL_ARM_IDS: tuple[str, ...] = tuple(f"{value:04b}" for value in range(16))
PAIRED_SCREEN_SEED_NAMES: tuple[str, ...] = (
    "codec_initialization",
    "transformer_initialization",
    "paired_training_sampler",
    "initial_validation_sampler",
    "training_evaluation_sampler",
    "validation_evaluation_sampler",
)
V10_ENVELOPE_KEYS = frozenset(
    {
        "author",
        "task",
        "experiment_root",
        "device",
        "deterministic_runtime",
        "torch_version",
        "cuda_version",
        "source_sha3_256",
        "config",
        "study",
        "evidence_tier",
        "training",
        "evaluation",
        "sequence_length",
        "token_embedding",
        "context_factor_order",
        "context_arms",
        "phase_lane_layouts",
        "token_codecs",
        "block_transports",
        "inputs",
        "results",
    }
)
V10_STUDY_KEYS = frozenset(
    {
        "stage",
        "optimizer_updates",
        "primary_update",
        "validation_updates",
        "test_policy",
    }
)
V10_EVALUATION_PLAN_KEYS = frozenset(
    {
        "batches",
        "validation_checkpoint_steps",
        "primary_step",
        "test_policy",
    }
)
V10_EVALUATION_KEYS = frozenset(
    {
        "nats_per_byte",
        "bits_per_byte",
        "byte_accuracy",
        "batch_nats_per_byte",
        "batch_bits_per_byte",
    }
)
V10_CHECKPOINT_KEYS = frozenset({"step", "evaluation"})
V10_SCREEN_RESULT_KEYS = frozenset(
    {
        "model",
        "study",
        "seeds",
        "token_embedding",
        "token_codec",
        "token_codec_diagnostics",
        "block_transport",
        "block_transport_diagnostics",
        "training_block_transport_trace",
        "parameters",
        "steps",
        "synchronized_training_update_seconds",
        "synchronized_training_updates_per_second",
        "timing_protocol",
        "initial_validation",
        "train",
        "validation",
        "validation_curve",
        "curve",
    }
)


def require_mapping(value: object, context: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise TypeError(f"{context} must be an object")
    mapping = cast(dict[object, object], value)
    if any(not isinstance(key, str) for key in mapping):
        raise TypeError(f"{context} object keys must be strings")
    return cast(dict[str, object], mapping)


def require_sequence(value: object, context: str) -> list[object]:
    if not isinstance(value, list):
        raise TypeError(f"{context} must be an array")
    return cast(list[object], value)


def require_string(value: object, context: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{context} must be a string")
    return value


def require_bool(value: object, context: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{context} must be a boolean")
    return value


def require_int(value: object, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{context} must be an integer")
    return value


def require_number(value: object, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{context} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{context} must be finite")
    return result


def require_key(mapping: Mapping[str, object], key: str, context: str) -> object:
    if key not in mapping:
        raise KeyError(f"{context} is missing {key!r}")
    return mapping[key]


def require_exact_keys(
    mapping: Mapping[str, object], expected: frozenset[str], context: str
) -> None:
    observed = frozenset(mapping)
    if observed != expected:
        missing = sorted(expected - observed)
        unexpected = sorted(observed - expected)
        raise ValueError(
            f"{context} does not match the v{TRANSFORMER_SCHEMA_VERSION} schema: "
            f"missing={missing}, unexpected={unexpected}"
        )


def require_string_tuple(value: object, context: str) -> tuple[str, ...]:
    return tuple(
        require_string(item, f"{context}[{index}]")
        for index, item in enumerate(require_sequence(value, context))
    )


def require_int_tuple(value: object, context: str) -> tuple[int, ...]:
    return tuple(
        require_int(item, f"{context}[{index}]")
        for index, item in enumerate(require_sequence(value, context))
    )


def arm_bits(arm_id: str) -> ArmBits:
    if len(arm_id) != 4 or any(bit not in "01" for bit in arm_id):
        raise ValueError(f"invalid context arm id: {arm_id!r}")
    return (
        arm_id[0] == "1",
        arm_id[1] == "1",
        arm_id[2] == "1",
        arm_id[3] == "1",
    )


@dataclass(frozen=True, slots=True)
class Evaluation:
    nats_per_byte: float
    bits_per_byte: float
    byte_accuracy: float
    batch_nats_per_byte: tuple[float, ...]
    batch_bits_per_byte: tuple[float, ...]
    raw: dict[str, object]

    @classmethod
    def parse(cls, value: object, context: str) -> Evaluation:
        raw = require_mapping(value, context)
        require_exact_keys(raw, V10_EVALUATION_KEYS, context)
        nats_per_byte = require_number(
            require_key(raw, "nats_per_byte", context),
            f"{context}.nats_per_byte",
        )
        bits_per_byte = require_number(
            require_key(raw, "bits_per_byte", context),
            f"{context}.bits_per_byte",
        )
        byte_accuracy = require_number(
            require_key(raw, "byte_accuracy", context),
            f"{context}.byte_accuracy",
        )
        if not 0.0 <= byte_accuracy <= 1.0:
            raise ValueError(f"{context}.byte_accuracy must lie in [0, 1]")
        batch_nats_values = require_sequence(
            require_key(raw, "batch_nats_per_byte", context),
            f"{context}.batch_nats_per_byte",
        )
        batch_bits_values = require_sequence(
            require_key(raw, "batch_bits_per_byte", context),
            f"{context}.batch_bits_per_byte",
        )
        batch_nats_per_byte = tuple(
            require_number(item, f"{context}.batch_nats_per_byte[{index}]")
            for index, item in enumerate(batch_nats_values)
        )
        batch_bits_per_byte = tuple(
            require_number(item, f"{context}.batch_bits_per_byte[{index}]")
            for index, item in enumerate(batch_bits_values)
        )
        if not batch_nats_per_byte or len(batch_nats_per_byte) != len(
            batch_bits_per_byte
        ):
            raise ValueError(
                f"{context} must contain equal nonzero nats/bits batch arrays"
            )
        expected_bits = nats_per_byte / math.log(2.0)
        if not math.isclose(
            bits_per_byte,
            expected_bits,
            rel_tol=FLOAT_RELATIVE_TOLERANCE,
            abs_tol=FLOAT_ABSOLUTE_TOLERANCE,
        ):
            raise ValueError(f"{context} aggregate nats/bits disagree")
        for index, (batch_nats, batch_bits) in enumerate(
            zip(batch_nats_per_byte, batch_bits_per_byte, strict=True)
        ):
            if not math.isclose(
                batch_bits,
                batch_nats / math.log(2.0),
                rel_tol=FLOAT_RELATIVE_TOLERANCE,
                abs_tol=FLOAT_ABSOLUTE_TOLERANCE,
            ):
                raise ValueError(f"{context} batch {index} nats/bits disagree")
        mean_nats = sum(batch_nats_per_byte) / len(batch_nats_per_byte)
        mean_bits = sum(batch_bits_per_byte) / len(batch_bits_per_byte)
        if not math.isclose(
            nats_per_byte,
            mean_nats,
            rel_tol=FLOAT_RELATIVE_TOLERANCE,
            abs_tol=FLOAT_ABSOLUTE_TOLERANCE,
        ) or not math.isclose(
            bits_per_byte,
            mean_bits,
            rel_tol=FLOAT_RELATIVE_TOLERANCE,
            abs_tol=FLOAT_ABSOLUTE_TOLERANCE,
        ):
            raise ValueError(f"{context} aggregate does not equal its batch mean")
        return cls(
            nats_per_byte,
            bits_per_byte,
            byte_accuracy,
            batch_nats_per_byte,
            batch_bits_per_byte,
            raw,
        )


@dataclass(frozen=True, slots=True)
class ValidationCheckpoint:
    step: int
    evaluation: Evaluation
    raw: dict[str, object]

    @classmethod
    def parse(cls, value: object, context: str) -> ValidationCheckpoint:
        raw = require_mapping(value, context)
        require_exact_keys(raw, V10_CHECKPOINT_KEYS, context)
        step = require_int(require_key(raw, "step", context), f"{context}.step")
        evaluation = Evaluation.parse(
            require_key(raw, "evaluation", context), f"{context}.evaluation"
        )
        return cls(step, evaluation, raw)


@dataclass(frozen=True, slots=True)
class ContextArmResult:
    arm_id: str
    bits: ArmBits
    model: str
    parameters: int
    seeds: dict[str, int]
    block_transport: dict[str, object]
    token_codec: dict[str, object]
    codec_invariant: dict[str, object]
    initial_validation: Evaluation
    training_evaluation: Evaluation
    primary_validation: Evaluation
    checkpoints: tuple[ValidationCheckpoint, ...]
    raw: dict[str, object]

    @classmethod
    def parse(
        cls,
        value: object,
        index: int,
        *,
        expected_study: Mapping[str, object],
        expected_steps: int,
        expected_checkpoints: tuple[int, ...],
        primary_step: int,
        expected_eval_batches: int,
    ) -> ContextArmResult:
        context = f"results[{index}]"
        raw = require_mapping(value, context)
        if "test" in raw:
            raise ValueError(f"{context} opened test during a screen")
        require_exact_keys(raw, V10_SCREEN_RESULT_KEYS, context)
        if (
            require_string(
                require_key(raw, "token_embedding", context),
                f"{context}.token_embedding",
            )
            != "etf16_context32"
        ):
            raise ValueError(f"{context} is not an etf16_context32 arm")
        result_study = require_mapping(
            require_key(raw, "study", context), f"{context}.study"
        )
        require_exact_keys(result_study, V10_STUDY_KEYS, f"{context}.study")
        if result_study != expected_study:
            raise ValueError(f"{context} study does not match the envelope")
        if (
            require_string(
                require_key(result_study, "test_policy", f"{context}.study"),
                f"{context}.study.test_policy",
            )
            != "omitted"
        ):
            raise ValueError(f"{context} study did not seal test")
        if (
            require_int(require_key(raw, "steps", context), f"{context}.steps")
            != expected_steps
        ):
            raise ValueError(f"{context} optimizer step count differs")

        codec = require_mapping(
            require_key(raw, "token_codec", context), f"{context}.token_codec"
        )
        if (
            require_string(
                require_key(codec, "kind", f"{context}.token_codec"),
                f"{context}.token_codec.kind",
            )
            != "etf16_context32"
        ):
            raise ValueError(f"{context} codec kind differs")
        arm_id = require_string(
            require_key(codec, "context_arm_id", f"{context}.token_codec"),
            f"{context}.token_codec.context_arm_id",
        )
        bits = arm_bits(arm_id)
        factor_payload = require_mapping(
            require_key(codec, "context_factors", f"{context}.token_codec"),
            f"{context}.token_codec.context_factors",
        )
        observed_factors = tuple(
            require_bool(
                require_key(factor_payload, factor, f"{context}.context_factors"),
                f"{context}.context_factors.{factor}",
            )
            for factor in FACTOR_ORDER
        )
        if observed_factors != bits:
            raise ValueError(f"{context} arm id and factor payload disagree")
        codec_order = require_string_tuple(
            require_key(codec, "context_factor_order", f"{context}.token_codec"),
            f"{context}.token_codec.context_factor_order",
        )
        if codec_order != FACTOR_ORDER:
            raise ValueError(f"{context} codec factor order differs")
        if (
            require_string(
                require_key(codec, "off_semantics", f"{context}.token_codec"),
                f"{context}.token_codec.off_semantics",
            )
            != "zero_phase_same_radius"
        ):
            raise ValueError(f"{context} codec off semantics differ")
        codec_common = {
            key: item
            for key, item in codec.items()
            if key not in {"context_arm_id", "context_factors"}
        }

        raw_seeds = require_mapping(
            require_key(raw, "seeds", context), f"{context}.seeds"
        )
        if set(raw_seeds) != set(PAIRED_SCREEN_SEED_NAMES):
            raise ValueError(f"{context} seed domain set is not the sealed screen set")
        seeds = {
            name: require_int(raw_seeds[name], f"{context}.seeds.{name}")
            for name in PAIRED_SCREEN_SEED_NAMES
        }

        curve_values = require_sequence(
            require_key(raw, "validation_curve", context),
            f"{context}.validation_curve",
        )
        checkpoints = tuple(
            ValidationCheckpoint.parse(item, f"{context}.validation_curve[{offset}]")
            for offset, item in enumerate(curve_values)
        )
        if tuple(checkpoint.step for checkpoint in checkpoints) != expected_checkpoints:
            raise ValueError(f"{context} validation checkpoint sequence differs")
        for checkpoint in checkpoints:
            if len(checkpoint.evaluation.batch_bits_per_byte) != expected_eval_batches:
                raise ValueError(
                    f"{context} checkpoint {checkpoint.step} batch count differs"
                )
        primary_validation = Evaluation.parse(
            require_key(raw, "validation", context), f"{context}.validation"
        )
        primary_matches = tuple(
            checkpoint for checkpoint in checkpoints if checkpoint.step == primary_step
        )
        if len(primary_matches) != 1:
            raise ValueError(f"{context} has no unique primary checkpoint")
        if primary_matches[0].evaluation.raw != primary_validation.raw:
            raise ValueError(f"{context} primary validation is not curve-bound")
        initial_validation = Evaluation.parse(
            require_key(raw, "initial_validation", context),
            f"{context}.initial_validation",
        )
        expected_initial_batches = max(2, expected_eval_batches // 4)
        if len(initial_validation.batch_bits_per_byte) != expected_initial_batches:
            raise ValueError(f"{context} initial validation batch count differs")
        training_evaluation = Evaluation.parse(
            require_key(raw, "train", context), f"{context}.train"
        )
        if len(training_evaluation.batch_bits_per_byte) != expected_eval_batches:
            raise ValueError(f"{context} training evaluation batch count differs")
        model = require_string(require_key(raw, "model", context), f"{context}.model")
        parameters = require_int(
            require_key(raw, "parameters", context), f"{context}.parameters"
        )
        if parameters <= 0:
            raise ValueError(f"{context}.parameters must be positive")
        block_transport = require_mapping(
            require_key(raw, "block_transport", context),
            f"{context}.block_transport",
        )
        return cls(
            arm_id=arm_id,
            bits=bits,
            model=model,
            parameters=parameters,
            seeds=seeds,
            block_transport=block_transport,
            token_codec=codec,
            codec_invariant=codec_common,
            initial_validation=initial_validation,
            training_evaluation=training_evaluation,
            primary_validation=primary_validation,
            checkpoints=checkpoints,
            raw=raw,
        )

    def checkpoint(self, step: int) -> ValidationCheckpoint:
        for checkpoint in self.checkpoints:
            if checkpoint.step == step:
                return checkpoint
        raise KeyError(f"arm {self.arm_id} has no checkpoint {step}")

    def raw_validation_payload(self) -> dict[str, object]:
        return {
            "initial_validation": self.initial_validation.raw,
            "validation_curve": tuple(
                checkpoint.raw for checkpoint in self.checkpoints
            ),
            "primary_validation": self.primary_validation.raw,
        }


@dataclass(frozen=True, slots=True)
class ScreenCube:
    input_path: Path
    input_sha3_256: str
    envelope_source_sha3_256: str
    experiment_root: str
    config: dict[str, object]
    study: dict[str, object]
    checkpoint_steps: tuple[int, ...]
    primary_step: int
    eval_batches: int
    model: str
    parameters: int
    block_transport: dict[str, object]
    seeds: dict[str, int]
    arms: tuple[ContextArmResult, ...]

    @classmethod
    def parse(
        cls,
        input_path: Path,
        input_sha3_256: str,
        value: object,
    ) -> ScreenCube:
        envelope = require_mapping(value, "envelope")
        require_exact_keys(envelope, V10_ENVELOPE_KEYS, "envelope")
        if (
            require_string(
                require_key(envelope, "author", "envelope"), "envelope.author"
            )
            != AUTHOR
        ):
            raise ValueError("screen author differs")
        if (
            require_string(require_key(envelope, "task", "envelope"), "envelope.task")
            != "prose"
        ):
            raise ValueError("context-factor analysis requires a prose envelope")
        if (
            require_string(
                require_key(envelope, "evidence_tier", "envelope"),
                "envelope.evidence_tier",
            )
            != "scientific_screen"
        ):
            raise ValueError("context-factor analysis requires scientific_screen")
        if (
            require_string(
                require_key(envelope, "token_embedding", "envelope"),
                "envelope.token_embedding",
            )
            != "etf16_context32"
        ):
            raise ValueError("envelope token embedding differs")
        factor_order = require_string_tuple(
            require_key(envelope, "context_factor_order", "envelope"),
            "envelope.context_factor_order",
        )
        if factor_order != FACTOR_ORDER:
            raise ValueError("envelope factor order differs")
        envelope_arm_ids = require_string_tuple(
            require_key(envelope, "context_arms", "envelope"),
            "envelope.context_arms",
        )
        if envelope_arm_ids != CANONICAL_ARM_IDS:
            raise ValueError("envelope does not declare the canonical 16-arm cube")

        study = require_mapping(
            require_key(envelope, "study", "envelope"), "envelope.study"
        )
        require_exact_keys(study, V10_STUDY_KEYS, "envelope.study")
        if (
            require_string(
                require_key(study, "stage", "envelope.study"),
                "envelope.study.stage",
            )
            != "screen"
        ):
            raise ValueError("analysis accepts only a screen study")
        if (
            require_string(
                require_key(study, "test_policy", "envelope.study"),
                "envelope.study.test_policy",
            )
            != "omitted"
        ):
            raise ValueError("screen study did not seal test")
        optimizer_updates = require_int(
            require_key(study, "optimizer_updates", "envelope.study"),
            "envelope.study.optimizer_updates",
        )
        if optimizer_updates < MINIMUM_SCIENTIFIC_UPDATES:
            raise ValueError("screen has fewer than 1,000 optimizer updates")
        primary_step = require_int(
            require_key(study, "primary_update", "envelope.study"),
            "envelope.study.primary_update",
        )
        checkpoint_steps = require_int_tuple(
            require_key(study, "validation_updates", "envelope.study"),
            "envelope.study.validation_updates",
        )
        if (
            not checkpoint_steps
            or tuple(sorted(set(checkpoint_steps))) != checkpoint_steps
            or checkpoint_steps[-1] != primary_step
            or primary_step != optimizer_updates
        ):
            raise ValueError("screen checkpoint schedule is not canonical and terminal")

        training = require_mapping(
            require_key(envelope, "training", "envelope"), "envelope.training"
        )
        if (
            require_int(
                require_key(training, "steps", "envelope.training"),
                "envelope.training.steps",
            )
            != optimizer_updates
        ):
            raise ValueError("training steps do not match study")
        evaluation = require_mapping(
            require_key(envelope, "evaluation", "envelope"), "envelope.evaluation"
        )
        require_exact_keys(evaluation, V10_EVALUATION_PLAN_KEYS, "envelope.evaluation")
        if (
            require_string(
                require_key(evaluation, "test_policy", "envelope.evaluation"),
                "envelope.evaluation.test_policy",
            )
            != "omitted"
        ):
            raise ValueError("screen evaluation did not seal test")
        if (
            require_int_tuple(
                require_key(
                    evaluation, "validation_checkpoint_steps", "envelope.evaluation"
                ),
                "envelope.evaluation.validation_checkpoint_steps",
            )
            != checkpoint_steps
        ):
            raise ValueError("evaluation checkpoints do not match study")
        if (
            require_int(
                require_key(evaluation, "primary_step", "envelope.evaluation"),
                "envelope.evaluation.primary_step",
            )
            != primary_step
        ):
            raise ValueError("evaluation primary step does not match study")
        eval_batches = require_int(
            require_key(evaluation, "batches", "envelope.evaluation"),
            "envelope.evaluation.batches",
        )
        if eval_batches <= 0:
            raise ValueError("evaluation batch count must be positive")

        inputs = require_mapping(
            require_key(envelope, "inputs", "envelope"), "envelope.inputs"
        )
        materialized_counts = require_mapping(
            require_key(inputs, "materialized_document_counts", "envelope.inputs"),
            "envelope.inputs.materialized_document_counts",
        )
        if (
            require_int(
                require_key(
                    materialized_counts,
                    "test",
                    "envelope.inputs.materialized_document_counts",
                ),
                "envelope.inputs.materialized_document_counts.test",
            )
            != 0
        ):
            raise ValueError("screen materialized test documents")

        top_block_transports = require_sequence(
            require_key(envelope, "block_transports", "envelope"),
            "envelope.block_transports",
        )
        if len(top_block_transports) != 1:
            raise ValueError("screen envelope must contain one transport stratum")
        envelope_transport = require_mapping(
            top_block_transports[0], "envelope.block_transports[0]"
        )
        result_values = require_sequence(
            require_key(envelope, "results", "envelope"), "envelope.results"
        )
        if len(result_values) != 16:
            raise ValueError("screen envelope must contain exactly 16 results")
        arms_unordered = tuple(
            ContextArmResult.parse(
                result,
                index,
                expected_study=study,
                expected_steps=optimizer_updates,
                expected_checkpoints=checkpoint_steps,
                primary_step=primary_step,
                expected_eval_batches=eval_batches,
            )
            for index, result in enumerate(result_values)
        )
        arms_by_id = {arm.arm_id: arm for arm in arms_unordered}
        if len(arms_by_id) != 16 or tuple(sorted(arms_by_id)) != CANONICAL_ARM_IDS:
            raise ValueError("results do not contain each canonical arm exactly once")
        arms = tuple(arms_by_id[arm_id] for arm_id in CANONICAL_ARM_IDS)

        top_token_codec_values = require_sequence(
            require_key(envelope, "token_codecs", "envelope"),
            "envelope.token_codecs",
        )
        if len(top_token_codec_values) != 16:
            raise ValueError("screen envelope must contain exactly 16 token codecs")
        top_token_codecs_by_id: dict[str, dict[str, object]] = {}
        for index, codec_value in enumerate(top_token_codec_values):
            context = f"envelope.token_codecs[{index}]"
            codec = require_mapping(codec_value, context)
            codec_arm_id = require_string(
                require_key(codec, "context_arm_id", context),
                f"{context}.context_arm_id",
            )
            _ = arm_bits(codec_arm_id)
            if codec_arm_id in top_token_codecs_by_id:
                raise ValueError(f"duplicate top-level token codec {codec_arm_id}")
            top_token_codecs_by_id[codec_arm_id] = codec
        if tuple(sorted(top_token_codecs_by_id)) != CANONICAL_ARM_IDS:
            raise ValueError("top-level token codecs do not cover the canonical cube")
        for arm in arms:
            if top_token_codecs_by_id[arm.arm_id] != arm.token_codec:
                raise ValueError(
                    f"top-level and result token codecs differ for arm {arm.arm_id}"
                )

        reference = arms[0]
        for arm in arms:
            if arm.model != reference.model:
                raise ValueError("screen results mix model strata")
            if arm.parameters != reference.parameters:
                raise ValueError("screen parameter counts differ")
            if arm.seeds != reference.seeds:
                raise ValueError("screen paired seeds differ")
            if arm.block_transport != reference.block_transport:
                raise ValueError("screen results mix transport strata")
            if arm.block_transport != envelope_transport:
                raise ValueError("result transport does not match envelope")
            if arm.codec_invariant != reference.codec_invariant:
                raise ValueError("non-arm codec configuration differs")

        config = require_mapping(
            require_key(envelope, "config", "envelope"), "envelope.config"
        )
        if not config:
            raise ValueError("envelope config must not be empty")
        source_sha3 = require_string(
            require_key(envelope, "source_sha3_256", "envelope"),
            "envelope.source_sha3_256",
        )
        if len(source_sha3) != 64 or any(
            char not in "0123456789abcdef" for char in source_sha3
        ):
            raise ValueError("envelope source SHA3-256 is malformed")
        experiment_root = require_string(
            require_key(envelope, "experiment_root", "envelope"),
            "envelope.experiment_root",
        )
        try:
            experiment_root_bytes = bytes.fromhex(experiment_root)
        except ValueError as error:
            raise ValueError("envelope experiment root is malformed") from error
        if len(experiment_root_bytes) != 32:
            raise ValueError("envelope experiment root must encode 32 bytes")
        return cls(
            input_path=input_path,
            input_sha3_256=input_sha3_256,
            envelope_source_sha3_256=source_sha3,
            experiment_root=experiment_root,
            config=config,
            study=study,
            checkpoint_steps=checkpoint_steps,
            primary_step=primary_step,
            eval_batches=eval_batches,
            model=reference.model,
            parameters=reference.parameters,
            block_transport=reference.block_transport,
            seeds=reference.seeds,
            arms=arms,
        )


def character(term_bits: ArmBits, arm: ArmBits) -> int:
    result = 1
    for selected, active in zip(term_bits, arm, strict=True):
        if selected:
            result *= 1 if active else -1
    return result


def resolution(effect_bpb: float) -> Resolution:
    return (
        "equal_within_band"
        if abs(effect_bpb) < EQUALITY_BAND_BPB
        else "separated_at_observed_root"
    )


def observed_direction(effect_bpb: float) -> ObservedDirection:
    if abs(effect_bpb) < EQUALITY_BAND_BPB:
        return "equal_within_band"
    if effect_bpb < 0.0:
        return "lower_bpb_for_positive_contrast"
    return "higher_bpb_for_positive_contrast"


def two_sided_sign_p_value(helps: int, harms: int) -> float:
    observations = helps + harms
    if observations == 0:
        return 1.0
    tail = min(helps, harms)
    probability = sum(math.comb(observations, count) for count in range(tail + 1))
    return min(1.0, 2.0 * probability / (2**observations))


@dataclass(frozen=True, slots=True)
class WalshEffect:
    term_id: str
    factors: tuple[Factor, ...]
    normalized_coefficient_bpb: float
    factorial_effect_bpb: float
    batch_factorial_effects_bpb: tuple[float, ...]
    helps: int
    equals: int
    harms: int
    batch_conditional_sign_test_p: float

    def payload(self, holm_adjusted_p: float) -> dict[str, object]:
        return {
            "term_id": self.term_id,
            "factors": self.factors,
            "interaction_order": len(self.factors),
            "normalized_walsh_coefficient_bpb": self.normalized_coefficient_bpb,
            "factorial_effect_bpb": self.factorial_effect_bpb,
            "benefit_bpb": -self.factorial_effect_bpb,
            "resolution": resolution(self.factorial_effect_bpb),
            "direction_at_observed_root": observed_direction(self.factorial_effect_bpb),
            "batch_factorial_effects_bpb": self.batch_factorial_effects_bpb,
            "batch_helps": self.helps,
            "batch_equals_within_band": self.equals,
            "batch_harms": self.harms,
            "batch_conditional_sign_test_p": self.batch_conditional_sign_test_p,
            "holm_adjusted_batch_conditional_p": holm_adjusted_p,
        }


@dataclass(frozen=True, slots=True)
class CheckpointEffects:
    step: int
    grand_mean_bpb: float
    effects: tuple[WalshEffect, ...]


def walsh_effects(cube: ScreenCube, step: int) -> CheckpointEffects:
    evaluations = tuple(arm.checkpoint(step).evaluation for arm in cube.arms)
    grand_mean = sum(evaluation.bits_per_byte for evaluation in evaluations) / 16.0
    effects: list[WalshEffect] = []
    for mask in range(1, 16):
        term_id = f"{mask:04b}"
        term_bits = arm_bits(term_id)
        factors = cast(
            tuple[Factor, ...],
            tuple(
                factor
                for factor, selected in zip(FACTOR_ORDER, term_bits, strict=True)
                if selected
            ),
        )
        coefficient = (
            sum(
                character(term_bits, arm.bits) * evaluation.bits_per_byte
                for arm, evaluation in zip(cube.arms, evaluations, strict=True)
            )
            / 16.0
        )
        factorial_effect = 2.0 * coefficient
        batch_effects = tuple(
            2.0
            * sum(
                character(term_bits, arm.bits)
                * evaluation.batch_bits_per_byte[batch_index]
                for arm, evaluation in zip(cube.arms, evaluations, strict=True)
            )
            / 16.0
            for batch_index in range(cube.eval_batches)
        )
        helps = sum(effect <= -EQUALITY_BAND_BPB for effect in batch_effects)
        harms = sum(effect >= EQUALITY_BAND_BPB for effect in batch_effects)
        equals = len(batch_effects) - helps - harms
        effects.append(
            WalshEffect(
                term_id=term_id,
                factors=factors,
                normalized_coefficient_bpb=coefficient,
                factorial_effect_bpb=factorial_effect,
                batch_factorial_effects_bpb=batch_effects,
                helps=helps,
                equals=equals,
                harms=harms,
                batch_conditional_sign_test_p=two_sided_sign_p_value(helps, harms),
            )
        )
    return CheckpointEffects(step, grand_mean, tuple(effects))


def holm_adjusted(p_values: Sequence[float]) -> tuple[float, ...]:
    if not p_values:
        return ()
    count = len(p_values)
    ordered = sorted(enumerate(p_values), key=lambda item: (item[1], item[0]))
    adjusted = [0.0] * count
    running_maximum = 0.0
    for position, (original_index, p_value) in enumerate(ordered):
        candidate = min(1.0, (count - position) * p_value)
        running_maximum = max(running_maximum, candidate)
        adjusted[original_index] = running_maximum
    return tuple(adjusted)


def analyze(cube: ScreenCube, analyzer_source_sha3_256: str) -> dict[str, object]:
    checkpoints = tuple(walsh_effects(cube, step) for step in cube.checkpoint_steps)
    flat_effects = tuple(effect for point in checkpoints for effect in point.effects)
    adjusted = holm_adjusted(
        tuple(effect.batch_conditional_sign_test_p for effect in flat_effects)
    )
    adjusted_index = 0
    checkpoint_payloads: list[dict[str, object]] = []
    for point in checkpoints:
        effect_payloads: list[dict[str, object]] = []
        for effect in point.effects:
            effect_payloads.append(effect.payload(adjusted[adjusted_index]))
            adjusted_index += 1
        checkpoint_payloads.append(
            {
                "step": point.step,
                "grand_mean_bpb": point.grand_mean_bpb,
                "effects": effect_payloads,
            }
        )
    return {
        "author": AUTHOR,
        "analyzer_version": ARTIFACT_VERSION,
        "transformer_schema_version": TRANSFORMER_SCHEMA_VERSION,
        "analyzer_source_sha3_256": analyzer_source_sha3_256,
        "input": {
            "path": str(cube.input_path),
            "sha3_256": cube.input_sha3_256,
            "transformer_source_sha3_256": cube.envelope_source_sha3_256,
        },
        "experiment_root": cube.experiment_root,
        "config": cube.config,
        "study": cube.study,
        "model": cube.model,
        "parameters": cube.parameters,
        "block_transport": cube.block_transport,
        "paired_screen_seeds": cube.seeds,
        "factor_order": FACTOR_ORDER,
        "sign_coding": "inactive=minus_one; active=plus_one",
        "normalized_walsh_formula": "2^-4 sum_arm character(term,arm)*bpb(arm)",
        "factorial_effect_formula": "2*normalized_walsh_coefficient_bpb",
        "equality_band_bpb": EQUALITY_BAND_BPB,
        "equality_rule": "abs(factorial_effect_bpb) < equality_band_bpb",
        "holm_family_size": len(flat_effects),
        "inference_limit": (
            "Validation batches share one trained experiment root and one fixed "
            "panel. Batch-conditional tests do not measure training-root or "
            "corpus-split variability."
        ),
        "verified_contract": {
            "exact_transformer_v10_schema": True,
            "canonical_complete_cube": True,
            "screen_at_least_1000_updates": True,
            "test_omitted_and_not_materialized": True,
            "paired_seeds": True,
            "equal_parameters": True,
            "single_model_config_transport_stratum": True,
            "fixed_checkpoint_and_batch_alignment": True,
            "primary_validation_curve_binding": True,
            "evaluation_nats_bits_batch_consistency": True,
            "top_result_token_codec_binding": True,
            "full_raw_results_preserved": True,
        },
        "raw_validation_by_arm": {
            arm.arm_id: arm.raw_validation_payload() for arm in cube.arms
        },
        "raw_results_by_arm": {arm.arm_id: arm.raw for arm in cube.arms},
        "checkpoints": checkpoint_payloads,
    }


def stamped_json(out_dir: Path, payload: Mapping[str, object]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    digest = hashlib.sha3_256(data).hexdigest()[:12]
    stamp = datetime.now(ZoneInfo("America/New_York")).strftime("%Y%m%dT%H%M%SNYC")
    path = out_dir / (
        f"context_factor_screen_analysis_v{ARTIFACT_VERSION}_{stamp}_{digest}.json"
    )
    path.write_bytes(data)
    return path


def synthetic_evaluation(
    bits_per_byte: float, batch_count: Literal[2, 3] = 3
) -> dict[str, object]:
    offsets = (-0.01, 0.01) if batch_count == 2 else (-0.01, 0.0, 0.01)
    batch_bpb = tuple(bits_per_byte + offset for offset in offsets)
    return {
        "nats_per_byte": bits_per_byte * math.log(2.0),
        "bits_per_byte": bits_per_byte,
        "byte_accuracy": 0.25,
        "batch_nats_per_byte": tuple(value * math.log(2.0) for value in batch_bpb),
        "batch_bits_per_byte": batch_bpb,
    }


def synthetic_screen_envelope() -> dict[str, object]:
    checkpoints = (100, 250, 500, 1_000)
    study: dict[str, object] = {
        "stage": "screen",
        "optimizer_updates": 1_000,
        "primary_update": 1_000,
        "validation_updates": checkpoints,
        "test_policy": "omitted",
    }
    seeds = {name: index + 100 for index, name in enumerate(PAIRED_SCREEN_SEED_NAMES)}
    results: list[dict[str, object]] = []
    token_codecs: list[dict[str, object]] = []
    for arm_id in CANONICAL_ARM_IDS:
        bits = arm_bits(arm_id)
        signs = tuple(1.0 if bit else -1.0 for bit in bits)
        coefficient_value = (
            5.0
            + 0.02 * signs[0]
            - 0.01 * signs[1] * signs[3]
            + 0.003 * math.prod(signs)
        )
        codec: dict[str, object] = {
            "kind": "etf16_context32",
            "context_arm_id": arm_id,
            "context_factors": {
                factor: bit for factor, bit in zip(FACTOR_ORDER, bits, strict=True)
            },
            "context_factor_order": FACTOR_ORDER,
            "off_semantics": "zero_phase_same_radius",
            "semantic_complex_lanes": 16,
            "context_complex_lanes": 32,
            "initial_logit_scale": 8.0,
        }
        token_codecs.append(codec)
        validation_curve = tuple(
            {
                "step": step,
                "evaluation": synthetic_evaluation(
                    coefficient_value + (1_000 - step) / 10_000.0
                ),
            }
            for step in checkpoints
        )
        primary_validation = cast(
            dict[str, object],
            validation_curve[-1]["evaluation"],
        )
        results.append(
            {
                "model": "phase_coupled",
                "study": study,
                "seeds": seeds,
                "token_embedding": "etf16_context32",
                "token_codec": codec,
                "token_codec_diagnostics": {},
                "block_transport": {"kind": "tensor"},
                "block_transport_diagnostics": {},
                "training_block_transport_trace": (),
                "parameters": 486_829,
                "steps": 1_000,
                "synchronized_training_update_seconds": 10.0,
                "synchronized_training_updates_per_second": 100.0,
                "timing_protocol": (
                    "device_synchronized_each_update_excludes_evaluation"
                ),
                "initial_validation": synthetic_evaluation(8.0, 2),
                "train": synthetic_evaluation(4.9),
                "validation": primary_validation,
                "validation_curve": validation_curve,
                "curve": (
                    {
                        "step": 1_000,
                        "train_nats_per_byte": 4.9 * math.log(2.0),
                        "train_bits_per_byte": 4.9,
                        "gradient_norm": 1.0,
                    },
                ),
            }
        )
    return {
        "author": AUTHOR,
        "task": "prose",
        "evidence_tier": "scientific_screen",
        "experiment_root": "01" * 32,
        "device": "cpu",
        "deterministic_runtime": {"synthetic": True},
        "torch_version": "synthetic",
        "cuda_version": None,
        "source_sha3_256": "02" * 32,
        "config": {"d_model": 96, "layers": 3},
        "study": study,
        "training": {"steps": 1_000, "batch_size": 24, "learning_rate": 0.002},
        "evaluation": {
            "batches": 3,
            "validation_checkpoint_steps": checkpoints,
            "primary_step": 1_000,
            "test_policy": "omitted",
        },
        "sequence_length": 64,
        "token_embedding": "etf16_context32",
        "context_factor_order": FACTOR_ORDER,
        "context_arms": CANONICAL_ARM_IDS,
        "token_codecs": token_codecs,
        "phase_lane_layouts": ({"kind": "semantic_only"},),
        "block_transports": ({"kind": "tensor"},),
        "inputs": {
            "materialized_document_counts": {
                "train": 5,
                "validation": 1,
                "test": 0,
            },
            "split_document_ids": {"train": (), "validation": (), "test": ("sealed",)},
        },
        "results": results,
    }


def run_self_test() -> dict[str, object]:
    def fresh_payload() -> dict[str, object]:
        return require_mapping(
            cast(object, json.loads(json.dumps(synthetic_screen_envelope()))),
            "synthetic",
        )

    def expect_contract_rejection(malformed: dict[str, object], label: str) -> None:
        try:
            _ = ScreenCube.parse(Path(f"<{label}>"), "05" * 32, malformed)
        except (KeyError, TypeError, ValueError):
            return
        raise AssertionError(f"screen parser accepted {label}")

    def first_result(screen: Mapping[str, object]) -> dict[str, object]:
        results = require_sequence(
            require_key(screen, "results", "synthetic"), "synthetic.results"
        )
        return require_mapping(results[0], "synthetic.results[0]")

    def initial_evaluation(screen: Mapping[str, object]) -> dict[str, object]:
        result = first_result(screen)
        return require_mapping(
            require_key(result, "initial_validation", "synthetic.results[0]"),
            "synthetic.results[0].initial_validation",
        )

    def first_checkpoint(screen: Mapping[str, object]) -> dict[str, object]:
        result = first_result(screen)
        curve = require_sequence(
            require_key(result, "validation_curve", "synthetic.results[0]"),
            "synthetic.results[0].validation_curve",
        )
        return require_mapping(curve[0], "synthetic.results[0].validation_curve[0]")

    synthetic_payload = fresh_payload()
    cube = ScreenCube.parse(Path("<synthetic-screen>"), "03" * 32, synthetic_payload)
    payload = analyze(cube, "04" * 32)
    checkpoint_values = require_sequence(payload["checkpoints"], "analysis.checkpoints")
    if len(checkpoint_values) != 4:
        raise AssertionError("synthetic checkpoint count differs")
    terminal = require_mapping(checkpoint_values[-1], "analysis.checkpoints[-1]")
    effects = require_sequence(terminal["effects"], "terminal.effects")
    if len(effects) != 15:
        raise AssertionError("synthetic term count differs")
    effects_by_id = {
        require_string(
            require_key(require_mapping(effect, "effect"), "term_id", "effect"),
            "effect.term_id",
        ): require_mapping(effect, "effect")
        for effect in effects
    }
    expected_coefficients = {"1000": 0.02, "0101": -0.01, "1111": 0.003}
    for term_id, expected in expected_coefficients.items():
        observed = require_number(
            effects_by_id[term_id]["normalized_walsh_coefficient_bpb"],
            f"effect[{term_id}].normalized_walsh_coefficient_bpb",
        )
        if not math.isclose(observed, expected, rel_tol=0.0, abs_tol=1e-12):
            raise AssertionError((term_id, observed, expected))
    for term_id, effect in effects_by_id.items():
        if term_id in expected_coefficients:
            continue
        observed = require_number(
            effect["normalized_walsh_coefficient_bpb"],
            f"effect[{term_id}].normalized_walsh_coefficient_bpb",
        )
        if abs(observed) > 1e-12:
            raise AssertionError((term_id, observed, 0.0))
    if resolution(EQUALITY_BAND_BPB) != "separated_at_observed_root":
        raise AssertionError("literal equality-band boundary was weakened")
    if resolution(EQUALITY_BAND_BPB / 2.0) != "equal_within_band":
        raise AssertionError("equality band was not applied")

    raw_results = require_mapping(
        require_key(payload, "raw_results_by_arm", "analysis"),
        "analysis.raw_results_by_arm",
    )
    input_results = require_sequence(
        require_key(synthetic_payload, "results", "synthetic"),
        "synthetic.results",
    )
    for index, input_result_value in enumerate(input_results):
        input_result = require_mapping(
            input_result_value, f"synthetic.results[{index}]"
        )
        input_codec = require_mapping(
            require_key(input_result, "token_codec", f"synthetic.results[{index}]"),
            f"synthetic.results[{index}].token_codec",
        )
        arm_id = require_string(
            require_key(
                input_codec,
                "context_arm_id",
                f"synthetic.results[{index}].token_codec",
            ),
            f"synthetic.results[{index}].token_codec.context_arm_id",
        )
        if raw_results.get(arm_id) != input_result:
            raise AssertionError(f"full raw result was not preserved for arm {arm_id}")

    opened_test = fresh_payload()
    first_result(opened_test)["test"] = synthetic_evaluation(1.0)
    expect_contract_rejection(opened_test, "an opened test payload")

    unknown_envelope = fresh_payload()
    unknown_envelope["future_envelope_field"] = None
    expect_contract_rejection(unknown_envelope, "an unknown envelope field")

    unknown_study = fresh_payload()
    require_mapping(unknown_study["study"], "synthetic.study")["future_study_field"] = (
        None
    )
    expect_contract_rejection(unknown_study, "an unknown study field")

    unknown_result = fresh_payload()
    first_result(unknown_result)["future_result_field"] = None
    expect_contract_rejection(unknown_result, "an unknown result field")

    unknown_checkpoint = fresh_payload()
    first_checkpoint(unknown_checkpoint)["future_checkpoint_field"] = None
    expect_contract_rejection(unknown_checkpoint, "an unknown checkpoint field")

    conversion_mismatch = fresh_payload()
    conversion_initial = initial_evaluation(conversion_mismatch)
    conversion_initial["bits_per_byte"] = (
        require_number(
            conversion_initial["bits_per_byte"],
            "synthetic.results[0].initial_validation.bits_per_byte",
        )
        + 1.0
    )
    expect_contract_rejection(conversion_mismatch, "a nats/bits mismatch")

    aggregate_mismatch = fresh_payload()
    aggregate_initial = initial_evaluation(aggregate_mismatch)
    aggregate_initial["nats_per_byte"] = require_number(
        aggregate_initial["nats_per_byte"],
        "synthetic.results[0].initial_validation.nats_per_byte",
    ) + math.log(2.0)
    aggregate_initial["bits_per_byte"] = (
        require_number(
            aggregate_initial["bits_per_byte"],
            "synthetic.results[0].initial_validation.bits_per_byte",
        )
        + 1.0
    )
    expect_contract_rejection(aggregate_mismatch, "an aggregate/batch mismatch")

    batch_length_mismatch = fresh_payload()
    batch_length_initial = initial_evaluation(batch_length_mismatch)
    batch_bits = require_sequence(
        batch_length_initial["batch_bits_per_byte"],
        "synthetic.results[0].initial_validation.batch_bits_per_byte",
    )
    _ = batch_bits.pop()
    expect_contract_rejection(batch_length_mismatch, "unequal batch array lengths")

    accuracy_out_of_range = fresh_payload()
    accuracy_initial = initial_evaluation(accuracy_out_of_range)
    accuracy_initial["byte_accuracy"] = 1.01
    expect_contract_rejection(accuracy_out_of_range, "out-of-range accuracy")

    codec_mismatch = fresh_payload()
    codec_values = require_sequence(
        codec_mismatch["token_codecs"], "synthetic.token_codecs"
    )
    require_mapping(codec_values[0], "synthetic.token_codecs[0]")["source_path"] = (
        "mismatched"
    )
    expect_contract_rejection(codec_mismatch, "a top/result token codec mismatch")
    return {
        "self_test": "pass",
        "canonical_arms": len(cube.arms),
        "checkpoints": len(checkpoint_values),
        "effects_per_checkpoint": len(effects),
        "holm_family_size": len(checkpoint_values) * len(effects),
        "test_seal_rejection": "pass",
        "literal_equality_boundary": "pass",
        "v10_exact_schema_rejections": "pass",
        "evaluation_consistency_rejections": "pass",
        "token_codec_cross_binding": "pass",
        "full_raw_result_preservation": "pass",
    }


@dataclass(frozen=True, slots=True)
class CliArgs:
    input_path: Path | None
    out_dir: Path
    self_test: bool


def parse_args() -> CliArgs:
    parser = argparse.ArgumentParser()
    _ = parser.add_argument("input", nargs="?", type=Path)
    _ = parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/phase_token_transformer"),
    )
    _ = parser.add_argument("--self-test", action="store_true")
    raw = parser.parse_args()
    return CliArgs(
        input_path=cast(Path | None, raw.input),
        out_dir=cast(Path, raw.out),
        self_test=cast(bool, raw.self_test),
    )


def main() -> None:
    args = parse_args()
    if args.self_test:
        print(json.dumps(run_self_test(), indent=2, sort_keys=True))
        return
    if args.input_path is None:
        raise ValueError("input screen JSON is required unless --self-test is used")
    input_bytes = args.input_path.read_bytes()
    input_sha3 = hashlib.sha3_256(input_bytes).hexdigest()
    decoded = cast(object, json.loads(input_bytes))
    cube = ScreenCube.parse(args.input_path, input_sha3, decoded)
    source_sha3 = hashlib.sha3_256(Path(__file__).read_bytes()).hexdigest()
    output_path = stamped_json(args.out_dir, analyze(cube, source_sha3))
    print(f"wrote {output_path}")


if __name__ == "__main__":
    main()
