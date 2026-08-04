# pyright: strict

"""Analyze one paired context radial-gain L2 screen.

The learned-gain candidates must share one experiment root, initialization,
training sampler, validation panel, model, transport, and parameter count.  The
lambda-zero learned-gain candidate is the paired control.  A fixed-gain replay
may be bound as contextual evidence but is not included in the learned-arm
inference family because it has four fewer trainable scalars.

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
from typing import cast
from zoneinfo import ZoneInfo

AUTHOR = "Carter Schonwald"
ARTIFACT_VERSION = 1
TRANSFORMER_SCHEMA_VERSION = 11
EQUALITY_BAND_BPB = 1e-4
MINIMUM_SCIENTIFIC_UPDATES = 1_000
EXPECTED_CHECKPOINTS: tuple[int, ...] = (100, 250, 500, 1_000)
EXPECTED_REGULARIZED_FACTORS: tuple[str, ...] = (
    "position",
    "line",
    "paragraph",
)
EXPECTED_SEED_NAMES = frozenset(
    {
        "codec_initialization",
        "transformer_initialization",
        "paired_training_sampler",
        "initial_validation_sampler",
        "training_evaluation_sampler",
        "validation_evaluation_sampler",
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


def require_key(mapping: Mapping[str, object], key: str, context: str) -> object:
    if key not in mapping:
        raise KeyError(f"{context} is missing {key!r}")
    return mapping[key]


def require_string(value: object, context: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{context} must be a string")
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


def canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def require_hex_digest(value: object, context: str) -> str:
    digest = require_string(value, context)
    if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        raise ValueError(f"{context} must be a lowercase SHA3-256 digest")
    return digest


def require_filename_digest(path: Path, digest: str) -> None:
    if path.stem.rsplit("_", 1)[-1] != digest[:12]:
        raise ValueError(f"{path} filename digest does not match its contents")


@dataclass(frozen=True, slots=True)
class Evaluation:
    bits_per_byte: float
    batch_bits_per_byte: tuple[float, ...]
    raw: dict[str, object]

    @classmethod
    def parse(cls, value: object, context: str, expected_batches: int) -> Evaluation:
        raw = require_mapping(value, context)
        bits = require_number(
            require_key(raw, "bits_per_byte", context),
            f"{context}.bits_per_byte",
        )
        batch_values = require_sequence(
            require_key(raw, "batch_bits_per_byte", context),
            f"{context}.batch_bits_per_byte",
        )
        batches = tuple(
            require_number(item, f"{context}.batch_bits_per_byte[{index}]")
            for index, item in enumerate(batch_values)
        )
        if len(batches) != expected_batches:
            raise ValueError(
                f"{context} has {len(batches)} batches; expected {expected_batches}"
            )
        mean = sum(batches) / len(batches)
        if not math.isclose(mean, bits, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"{context} aggregate bpb does not equal its batch mean")
        return cls(bits, batches, raw)


@dataclass(frozen=True, slots=True)
class GainCandidate:
    coefficient: float
    parameters: int
    checkpoints: tuple[Evaluation, ...]
    final_gains: dict[str, float]
    raw: dict[str, object]

    @classmethod
    def parse(
        cls,
        value: object,
        context: str,
        expected_batches: int,
    ) -> GainCandidate:
        raw = require_mapping(value, context)
        if "test" in raw:
            raise ValueError(f"{context} illegally materialized test evaluation")
        if (
            require_string(require_key(raw, "model", context), f"{context}.model")
            != "phase_coupled"
        ):
            raise ValueError(f"{context} is not the phase_coupled model")
        transport = require_mapping(
            require_key(raw, "block_transport", context),
            f"{context}.block_transport",
        )
        if (
            require_string(
                require_key(transport, "kind", f"{context}.block_transport"),
                f"{context}.block_transport.kind",
            )
            != "tensor"
        ):
            raise ValueError(f"{context} is not the tensor transport")
        if (
            require_int(require_key(raw, "steps", context), f"{context}.steps")
            < MINIMUM_SCIENTIFIC_UPDATES
        ):
            raise ValueError(f"{context} is below the scientific update floor")
        codec = require_mapping(
            require_key(raw, "token_codec", context), f"{context}.token_codec"
        )
        if (
            require_string(
                require_key(codec, "context_arm_id", f"{context}.token_codec"),
                f"{context}.token_codec.context_arm_id",
            )
            != "1111"
        ):
            raise ValueError(f"{context} is not the full context arm")
        gain_spec = require_mapping(
            require_key(codec, "context_radial_gains", f"{context}.token_codec"),
            f"{context}.token_codec.context_radial_gains",
        )
        if (
            require_string(
                require_key(gain_spec, "kind", f"{context}.gain_spec"),
                f"{context}.gain_spec.kind",
            )
            != "learned_l2"
        ):
            raise ValueError(f"{context} is not a learned-gain candidate")
        coefficient = require_number(
            require_key(gain_spec, "l2_coefficient", f"{context}.gain_spec"),
            f"{context}.gain_spec.l2_coefficient",
        )
        if coefficient < 0.0:
            raise ValueError(f"{context} has negative L2")
        factors = tuple(
            require_string(item, f"{context}.regularized_factors[{index}]")
            for index, item in enumerate(
                require_sequence(
                    require_key(
                        gain_spec,
                        "regularized_factors",
                        f"{context}.gain_spec",
                    ),
                    f"{context}.gain_spec.regularized_factors",
                )
            )
        )
        if factors != EXPECTED_REGULARIZED_FACTORS:
            raise ValueError(f"{context} changed the regularized factor set")
        curve = require_sequence(
            require_key(raw, "validation_curve", context),
            f"{context}.validation_curve",
        )
        steps: list[int] = []
        checkpoints: list[Evaluation] = []
        for index, checkpoint_value in enumerate(curve):
            checkpoint_context = f"{context}.validation_curve[{index}]"
            checkpoint = require_mapping(checkpoint_value, checkpoint_context)
            steps.append(
                require_int(
                    require_key(checkpoint, "step", checkpoint_context),
                    f"{checkpoint_context}.step",
                )
            )
            checkpoints.append(
                Evaluation.parse(
                    require_key(checkpoint, "evaluation", checkpoint_context),
                    f"{checkpoint_context}.evaluation",
                    expected_batches,
                )
            )
        if tuple(steps) != EXPECTED_CHECKPOINTS:
            raise ValueError(f"{context} checkpoint schedule changed: {steps}")
        terminal = Evaluation.parse(
            require_key(raw, "validation", context),
            f"{context}.validation",
            expected_batches,
        )
        if canonical_json(terminal.raw) != canonical_json(checkpoints[-1].raw):
            raise ValueError(
                f"{context} terminal validation is not its last checkpoint"
            )
        diagnostics = require_mapping(
            require_key(raw, "token_codec_diagnostics", context),
            f"{context}.token_codec_diagnostics",
        )
        final_gains = {
            factor: require_number(
                require_key(
                    diagnostics,
                    f"final_{factor}_radial_gain",
                    f"{context}.token_codec_diagnostics",
                ),
                f"{context}.final_{factor}_radial_gain",
            )
            for factor in ("position", "line", "paragraph", "flags")
        }
        if any(gain <= 0.0 for gain in final_gains.values()):
            raise ValueError(f"{context} produced a nonpositive radial gain")
        return cls(
            coefficient,
            require_int(
                require_key(raw, "parameters", context), f"{context}.parameters"
            ),
            tuple(checkpoints),
            final_gains,
            raw,
        )


@dataclass(frozen=True, slots=True)
class GainScreen:
    path: Path
    sha3_256: str
    source_sha3_256: str
    experiment_root: str
    validation_batches: int
    candidates: tuple[GainCandidate, ...]
    raw: dict[str, object]

    @classmethod
    def parse(cls, path: Path) -> GainScreen:
        source = path.read_bytes()
        digest = hashlib.sha3_256(source).hexdigest()
        require_filename_digest(path, digest)
        decoded = json.loads(source)
        raw = require_mapping(decoded, "envelope")
        if (
            require_string(require_key(raw, "author", "envelope"), "envelope.author")
            != AUTHOR
        ):
            raise ValueError("input author changed")
        if (
            require_string(require_key(raw, "task", "envelope"), "envelope.task")
            != "prose"
        ):
            raise ValueError("input is not a prose task")
        study = require_mapping(require_key(raw, "study", "envelope"), "envelope.study")
        if (
            require_string(require_key(study, "stage", "study"), "study.stage")
            != "screen"
        ):
            raise ValueError("input is not a screen")
        if (
            require_string(
                require_key(study, "test_policy", "study"), "study.test_policy"
            )
            != "omitted"
        ):
            raise ValueError("screen test policy is not omitted")
        inputs = require_mapping(
            require_key(raw, "inputs", "envelope"), "envelope.inputs"
        )
        counts = require_mapping(
            require_key(inputs, "materialized_document_counts", "inputs"),
            "inputs.materialized_document_counts",
        )
        if require_int(require_key(counts, "test", "counts"), "counts.test") != 0:
            raise ValueError("screen materialized test documents")
        evaluation = require_mapping(
            require_key(raw, "evaluation", "envelope"), "envelope.evaluation"
        )
        batches = require_int(
            require_key(evaluation, "batches", "evaluation"), "evaluation.batches"
        )
        results = require_sequence(require_key(raw, "results", "envelope"), "results")
        candidates = tuple(
            GainCandidate.parse(item, f"results[{index}]", batches)
            for index, item in enumerate(results)
        )
        if len(candidates) < 2:
            raise ValueError("gain screen requires a control and at least one L2 arm")
        coefficients = tuple(candidate.coefficient for candidate in candidates)
        if len(set(coefficients)) != len(coefficients):
            raise ValueError("gain screen coefficients must be unique")
        if 0.0 not in coefficients:
            raise ValueError("gain screen lacks the lambda-zero learned control")
        parameters = {candidate.parameters for candidate in candidates}
        if len(parameters) != 1:
            raise ValueError("learned gain candidates are not parameter matched")
        reference = candidates[0].raw
        paired_fields = (
            "model",
            "study",
            "seeds",
            "block_transport",
            "optimizer",
            "steps",
        )
        for index, candidate in enumerate(candidates[1:], start=1):
            for field in paired_fields:
                if canonical_json(candidate.raw[field]) != canonical_json(
                    reference[field]
                ):
                    raise ValueError(f"results[{index}] changed paired field {field!r}")
        seeds = require_mapping(
            require_key(reference, "seeds", "result"), "result.seeds"
        )
        if frozenset(seeds) != EXPECTED_SEED_NAMES:
            raise ValueError("paired seed domain set changed")
        return cls(
            path,
            digest,
            require_hex_digest(
                require_key(raw, "source_sha3_256", "envelope"),
                "envelope.source_sha3_256",
            ),
            require_hex_digest(
                require_key(raw, "experiment_root", "envelope"),
                "envelope.experiment_root",
            ),
            batches,
            candidates,
            raw,
        )


def two_sided_sign_p_value(helps: int, harms: int) -> float:
    trials = helps + harms
    if trials == 0:
        return 1.0
    tail = sum(math.comb(trials, index) for index in range(min(helps, harms) + 1))
    return min(1.0, 2.0 * tail / (2.0**trials))


def holm_adjusted(p_values: Sequence[float]) -> tuple[float, ...]:
    indexed = sorted(enumerate(p_values), key=lambda item: item[1])
    adjusted = [1.0] * len(p_values)
    running = 0.0
    family_size = len(p_values)
    for rank, (original_index, p_value) in enumerate(indexed):
        running = max(running, (family_size - rank) * p_value)
        adjusted[original_index] = min(1.0, running)
    return tuple(adjusted)


def analyze(screen: GainScreen, analyzer_sha3_256: str) -> dict[str, object]:
    control = next(
        candidate for candidate in screen.candidates if candidate.coefficient == 0.0
    )
    records: list[dict[str, object]] = []
    p_values: list[float] = []
    for candidate in screen.candidates:
        if candidate is control:
            continue
        for step, candidate_eval, control_eval in zip(
            EXPECTED_CHECKPOINTS,
            candidate.checkpoints,
            control.checkpoints,
            strict=True,
        ):
            batch_deltas = tuple(
                candidate_value - control_value
                for candidate_value, control_value in zip(
                    candidate_eval.batch_bits_per_byte,
                    control_eval.batch_bits_per_byte,
                    strict=True,
                )
            )
            delta = candidate_eval.bits_per_byte - control_eval.bits_per_byte
            if not math.isclose(
                sum(batch_deltas) / len(batch_deltas),
                delta,
                rel_tol=1e-12,
                abs_tol=1e-12,
            ):
                raise AssertionError(
                    "paired batch delta mean changed the scalar contrast"
                )
            helps = sum(value < -EQUALITY_BAND_BPB for value in batch_deltas)
            harms = sum(value > EQUALITY_BAND_BPB for value in batch_deltas)
            equals = len(batch_deltas) - helps - harms
            p_value = two_sided_sign_p_value(helps, harms)
            p_values.append(p_value)
            records.append(
                {
                    "l2_coefficient": candidate.coefficient,
                    "step": step,
                    "control_bpb": control_eval.bits_per_byte,
                    "candidate_bpb": candidate_eval.bits_per_byte,
                    "candidate_minus_control_bpb": delta,
                    "benefit_bpb": -delta,
                    "resolution": (
                        "equal_within_band"
                        if abs(delta) < EQUALITY_BAND_BPB
                        else "separated_at_observed_root"
                    ),
                    "batch_helps": helps,
                    "batch_harms": harms,
                    "batch_equals_within_band": equals,
                    "paired_batch_deltas_bpb": batch_deltas,
                    "batch_conditional_sign_test_p": p_value,
                    "inference_limit": (
                        "fixed training root/split/panel; batches are not training replicates"
                    ),
                }
            )
    adjusted = holm_adjusted(p_values)
    for record, adjusted_p in zip(records, adjusted, strict=True):
        record["holm_adjusted_batch_conditional_p"] = adjusted_p
    return {
        "author": AUTHOR,
        "analyzer_version": ARTIFACT_VERSION,
        "transformer_schema_version": TRANSFORMER_SCHEMA_VERSION,
        "analyzer_source_sha3_256": analyzer_sha3_256,
        "input": {
            "path": str(screen.path),
            "sha3_256": screen.sha3_256,
            "transformer_source_sha3_256": screen.source_sha3_256,
        },
        "experiment_root": screen.experiment_root,
        "equality_band_bpb": EQUALITY_BAND_BPB,
        "equality_rule": "abs(candidate_minus_control_bpb) < equality_band_bpb",
        "control": "learned positive radial gains with l2_coefficient=0",
        "regularized_factors": EXPECTED_REGULARIZED_FACTORS,
        "validation_batches": screen.validation_batches,
        "holm_family_size": len(records),
        "inference_limit": (
            "One deterministic training root and corpus split; batch-conditional "
            "tests do not estimate training-root or split variability."
        ),
        "candidates": tuple(
            {
                "l2_coefficient": candidate.coefficient,
                "parameters": candidate.parameters,
                "validation_bpb_by_checkpoint": tuple(
                    evaluation.bits_per_byte for evaluation in candidate.checkpoints
                ),
                "final_radial_gains": candidate.final_gains,
            }
            for candidate in screen.candidates
        ),
        "paired_contrasts": records,
        "raw_results": tuple(candidate.raw for candidate in screen.candidates),
    }


def stamped_json(out_dir: Path, payload: Mapping[str, object]) -> Path:
    enriched: dict[str, object] = {"author": AUTHOR, **payload}
    data = (json.dumps(enriched, indent=2, sort_keys=True) + "\n").encode("utf-8")
    digest = hashlib.sha3_256(data).hexdigest()[:12]
    stamp = datetime.now(ZoneInfo("America/New_York")).strftime("%Y%m%dT%H%M%SNYC")
    path = (
        out_dir
        / f"context_gain_l2_screen_analysis_v{ARTIFACT_VERSION}_{stamp}_{digest}.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_path", type=Path)
    parser.add_argument(
        "--out-dir", type=Path, default=Path("results/phase_token_transformer")
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = cast(Path, args.input_path)
    out_dir = cast(Path, args.out_dir)
    screen = GainScreen.parse(input_path)
    source_sha3 = hashlib.sha3_256(Path(__file__).read_bytes()).hexdigest()
    path = stamped_json(out_dir, analyze(screen, source_sha3))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
