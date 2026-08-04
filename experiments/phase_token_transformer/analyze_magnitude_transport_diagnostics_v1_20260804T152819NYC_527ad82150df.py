# pyright: strict

"""Analyze observational magnitude-transport traces from stable and failed roots.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import cast
from zoneinfo import ZoneInfo

AUTHOR = "Carter Schonwald"
ARTIFACT_VERSION = 1
REPLAY_KEYS: tuple[str, ...] = (
    "model",
    "token_embedding",
    "token_codec",
    "token_codec_diagnostics",
    "block_transport",
    "block_transport_diagnostics",
    "parameters",
    "steps",
    "initial_validation",
    "train",
    "validation",
    "test",
    "curve",
)
CHECKPOINTS: tuple[int, ...] = (20, 25, 29, 30, 31, 39, 41, 42, 50, 100, 132, 204, 400)


def as_mapping(value: object, context: str) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise TypeError(f"{context} must be a JSON object")
    return cast(dict[str, object], value)


def as_sequence(value: object, context: str) -> Sequence[object]:
    if not isinstance(value, list):
        raise TypeError(f"{context} must be a JSON array")
    return cast(list[object], value)


def as_string(value: object, context: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{context} must be a string")
    return value


def as_float(value: object, context: str) -> float:
    if not isinstance(value, (int, float)):
        raise TypeError(f"{context} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{context} must be finite")
    return result


def as_int(value: object, context: str) -> int:
    if not isinstance(value, int):
        raise TypeError(f"{context} must be an integer")
    return value


def load_document(path: Path) -> Mapping[str, object]:
    return as_mapping(
        cast(object, json.loads(path.read_text(encoding="utf-8"))), str(path)
    )


def results_by_transport(
    document: Mapping[str, object], context: str
) -> dict[str, Mapping[str, object]]:
    by_transport: dict[str, Mapping[str, object]] = {}
    for index, value in enumerate(as_sequence(document.get("results"), context)):
        result = as_mapping(value, f"{context}.results[{index}]")
        transport = as_mapping(result.get("block_transport"), "block_transport")
        kind = as_string(transport.get("kind"), "block_transport.kind")
        by_transport[kind] = result
    if set(by_transport) != {"zero_signal", "observed"}:
        raise ValueError(f"{context} does not contain the paired transports")
    return by_transport


def verify_replay(
    baseline: Mapping[str, object], traced: Mapping[str, object], role: str
) -> dict[str, object]:
    baseline_root = as_string(baseline.get("experiment_root"), "baseline root")
    traced_root = as_string(traced.get("experiment_root"), "traced root")
    if baseline_root != traced_root:
        raise ValueError(f"{role} root mismatch")
    old = results_by_transport(baseline, f"{role}.baseline")
    new = results_by_transport(traced, f"{role}.traced")
    for transport in ("zero_signal", "observed"):
        for key in REPLAY_KEYS:
            if old[transport].get(key) != new[transport].get(key):
                raise ValueError(f"{role} {transport} changed replay key {key}")
        trace = as_sequence(
            new[transport].get("training_block_transport_trace"),
            f"{role}.{transport}.trace",
        )
        steps = as_int(new[transport].get("steps"), f"{role}.{transport}.steps")
        if len(trace) != steps:
            raise ValueError(f"{role} {transport} trace length mismatch")
    return {
        "root": baseline_root,
        "all_model_metrics_and_curves_exact": True,
        "trace_records_per_transport": as_int(
            new["observed"].get("steps"), "observed.steps"
        ),
    }


def distribution(layer: Mapping[str, object], field: str) -> Mapping[str, object]:
    return as_mapping(layer.get(field), field)


def layer_ranges(trace: Sequence[object]) -> tuple[dict[str, float | int], ...]:
    first = as_mapping(trace[0], "trace[0]")
    layer_count = len(as_sequence(first.get("layers"), "trace[0].layers"))
    summaries: list[dict[str, float | int]] = []
    for layer_index in range(layer_count):
        input_minima: list[float] = []
        output_maxima: list[float] = []
        scale_minima: list[float] = []
        scale_maxima: list[float] = []
        for value in trace:
            point = as_mapping(value, "trace point")
            layers = as_sequence(point.get("layers"), "trace point layers")
            layer = as_mapping(layers[layer_index], f"layer {layer_index}")
            input_log = distribution(layer, "input_log_rms")
            output_log = distribution(layer, "output_log_rms")
            attention = distribution(layer, "attention_residual_scale")
            feed_forward = distribution(layer, "feed_forward_residual_scale")
            input_minima.append(as_float(input_log.get("minimum"), "input minimum"))
            output_maxima.append(as_float(output_log.get("maximum"), "output maximum"))
            scale_minima.extend(
                (
                    as_float(attention.get("minimum"), "attention minimum"),
                    as_float(feed_forward.get("minimum"), "feed-forward minimum"),
                )
            )
            scale_maxima.extend(
                (
                    as_float(attention.get("maximum"), "attention maximum"),
                    as_float(feed_forward.get("maximum"), "feed-forward maximum"),
                )
            )
        summaries.append(
            {
                "layer": layer_index,
                "minimum_input_log_rms": min(input_minima),
                "maximum_output_log_rms": max(output_maxima),
                "minimum_realized_residual_scale": min(scale_minima),
                "maximum_realized_residual_scale": max(scale_maxima),
            }
        )
    return tuple(summaries)


def checkpoint_payload(point: Mapping[str, object]) -> dict[str, object]:
    layers = as_sequence(point.get("layers"), "checkpoint layers")
    layer_payloads: list[dict[str, object]] = []
    for index, value in enumerate(layers):
        layer = as_mapping(value, f"checkpoint layer {index}")
        layer_payloads.append(
            {
                "layer": index,
                "output_log_rms": layer.get("output_log_rms"),
                "attention_residual_scale": layer.get("attention_residual_scale"),
                "feed_forward_residual_scale": layer.get("feed_forward_residual_scale"),
            }
        )
    return {
        "step": as_int(point.get("step"), "checkpoint step"),
        "gradient_norm": as_float(point.get("gradient_norm"), "gradient norm"),
        "layers": tuple(layer_payloads),
    }


def summarize_transport(result: Mapping[str, object]) -> dict[str, object]:
    trace = as_sequence(result.get("training_block_transport_trace"), "trace")
    points = [as_mapping(value, "trace point") for value in trace]
    post_warmup_spikes = [
        point
        for point in points
        if as_int(point.get("step"), "step") > 20
        and as_float(point.get("gradient_norm"), "gradient norm") > 10.0
    ]
    checkpoint_by_step = {as_int(point.get("step"), "step"): point for point in points}
    spike_payloads: list[dict[str, object]] = []
    for point in post_warmup_spikes:
        step = as_int(point.get("step"), "spike step")
        spike_payloads.append(
            {
                "at_spike": checkpoint_payload(point),
                "preceding_step": checkpoint_payload(checkpoint_by_step[step - 1]),
            }
        )
    return {
        "post_warmup_gradient_spike_threshold": 10.0,
        "post_warmup_gradient_spike_count": len(post_warmup_spikes),
        "maximum_post_warmup_gradient_norm": max(
            as_float(point.get("gradient_norm"), "gradient norm")
            for point in points
            if as_int(point.get("step"), "step") > 20
        ),
        "first_post_warmup_spike_step": (
            None
            if not post_warmup_spikes
            else as_int(post_warmup_spikes[0].get("step"), "first spike")
        ),
        "layer_global_ranges": layer_ranges(trace),
        "selected_checkpoints": tuple(
            checkpoint_payload(checkpoint_by_step[step])
            for step in CHECKPOINTS
            if step in checkpoint_by_step
        ),
        "spikes_with_preceding_step": tuple(spike_payloads),
    }


def stamped_json(out_dir: Path, payload: Mapping[str, object]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    enriched: dict[str, object] = {"author": AUTHOR, **payload}
    data = (json.dumps(enriched, indent=2, sort_keys=True) + "\n").encode("utf-8")
    digest = hashlib.sha3_256(data).hexdigest()[:12]
    stamp = datetime.now(ZoneInfo("America/New_York")).strftime("%Y%m%dT%H%M%SNYC")
    path = out_dir / (
        f"magnitude_transport_diagnostic_analysis_v{ARTIFACT_VERSION}_"
        f"{stamp}_{digest}.json"
    )
    path.write_bytes(data)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stable-baseline", type=Path, required=True)
    parser.add_argument("--stable-traced", type=Path, required=True)
    parser.add_argument("--failed-baseline", type=Path, required=True)
    parser.add_argument("--failed-traced", type=Path, required=True)
    parser.add_argument(
        "--out", type=Path, default=Path("results/phase_token_transformer")
    )
    args = parser.parse_args()
    stable_baseline = load_document(cast(Path, args.stable_baseline))
    stable_traced = load_document(cast(Path, args.stable_traced))
    failed_baseline = load_document(cast(Path, args.failed_baseline))
    failed_traced = load_document(cast(Path, args.failed_traced))
    stable_results = results_by_transport(stable_traced, "stable")
    failed_results = results_by_transport(failed_traced, "failed")
    traced_source_hashes = {
        as_string(stable_traced.get("source_sha3_256"), "stable source"),
        as_string(failed_traced.get("source_sha3_256"), "failed source"),
    }
    if len(traced_source_hashes) != 1:
        raise ValueError("traced roots do not share one source hash")
    payload: dict[str, object] = {
        "analysis_source_sha3_256": hashlib.sha3_256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        "traced_experiment_source_sha3_256": next(iter(traced_source_hashes)),
        "observational_replay": {
            "stable": verify_replay(stable_baseline, stable_traced, "stable"),
            "failed": verify_replay(failed_baseline, failed_traced, "failed"),
        },
        "stable": {
            transport: summarize_transport(stable_results[transport])
            for transport in ("zero_signal", "observed")
        },
        "failed": {
            transport: summarize_transport(failed_results[transport])
            for transport in ("zero_signal", "observed")
        },
        "interpretation_guardrail": (
            "Traces establish association and temporal order, not causal direction."
        ),
    }
    path = stamped_json(cast(Path, args.out), payload)
    print(path)


if __name__ == "__main__":
    main()
