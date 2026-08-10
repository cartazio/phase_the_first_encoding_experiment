#!/usr/bin/env python3
"""Replay optimizer updates with optional exhaustive TorchLens captures.

CPU replay is intentionally diagnostic: compiled BF16 CUDA and fused AdamW are
not bit-identical to eager CPU kernels. Sampler inputs remain exact.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import mmap
import time
from pathlib import Path
from typing import Any, Protocol, Self, cast

import torch
import torchlens as tl  # pyright: ignore[reportMissingTypeStubs]
from torch import Tensor, nn

from phase_the_first.byte_language_model import (
    BytePrediction,
    OrthogonalRayBitCoordinates,
    measure_prediction,
)
from phase_the_first.corpus_sampling import DocumentRunSampler, PackedByteCorpus
from phase_the_first.phase_scalar_hybrid import (
    ParameterGeometry,
    classify_parameters,
    learning_rate,
    optimizer_parameter_groups,
    parse_spans,
    partition_corpus,
)
from phase_the_first.pure_phase_language_model import (
    SEQUENCE_HARMONIC_ARCHITECTURE_KEY,
    PurePhaseByteLanguageModel,
    PurePhaseConfig,
)


class TorchLensTrace(Protocol):
    """Typed surface used from TorchLens, which does not publish `py.typed`."""

    raw_output: object

    def log_backward(self, loss: Tensor, **backward_kwargs: object) -> Self: ...


def identity_output(output: object) -> object:
    return output


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--spans", type=Path, required=True)
    parser.add_argument("--end-step", type=int, required=True)
    parser.add_argument(
        "--compute-dtype",
        choices=("float32", "bfloat16"),
        default="float32",
        help="CPU arithmetic mode; float32 is normally faster and more stable",
    )
    parser.add_argument("--intraop-threads", type=int, default=32)
    parser.add_argument("--interop-threads", type=int, default=4)
    parser.add_argument(
        "--torchlens-steps",
        default="",
        help="comma-separated updates to capture with TorchLens",
    )
    parser.add_argument(
        "--torchlens-output-dir",
        type=Path,
        help="portable TorchLens bundle directory; required with --torchlens-steps",
    )
    parser.add_argument(
        "--state-cache-every",
        type=int,
        default=0,
        help="write a CPU replay state every N completed updates (zero disables)",
    )
    parser.add_argument(
        "--state-cache-dir",
        type=Path,
        help="replay state directory; required when --state-cache-every is nonzero",
    )
    return parser.parse_args()


def integer_steps(raw: str) -> frozenset[int]:
    if not raw.strip():
        return frozenset()
    try:
        return frozenset(int(item.strip()) for item in raw.split(","))
    except ValueError as error:
        raise ValueError("trace steps must be comma-separated integers") from error


def mapping(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise TypeError(f"{label} is not a mapping")
    return cast(dict[str, object], value)


def tensor_mapping(value: object, label: str) -> dict[str, Tensor]:
    raw = mapping(value, label)
    if not all(isinstance(item, Tensor) for item in raw.values()):
        raise TypeError(f"{label} contains a non-tensor value")
    return cast(dict[str, Tensor], raw)


def scalar_integer(value: object, label: str) -> int:
    if not isinstance(value, int):
        raise TypeError(f"{label} is not an integer")
    return value


def ray_correct_probabilities(
    prediction: BytePrediction, targets: Tensor
) -> tuple[Tensor, Tensor]:
    if not isinstance(prediction, OrthogonalRayBitCoordinates):
        raise TypeError("trajectory trace requires orthogonal-ray predictions")
    predicted = prediction.radians.float()
    zero = prediction.zero_ray_radians.float()
    one = prediction.one_ray_radians.float()
    lane = torch.arange(8, device=targets.device, dtype=torch.int64)
    bits = torch.bitwise_and(
        torch.bitwise_right_shift(targets.to(torch.int64)[..., None], lane), 1
    )
    projections = torch.stack(
        (
            torch.cos(predicted - zero).square(),
            torch.cos(predicted - one).square(),
        ),
        dim=-1,
    )
    probabilities = projections / projections.sum(dim=-1, keepdim=True)
    correct = probabilities.gather(dim=-1, index=bits[..., None]).squeeze(-1)
    return correct, bits


def ray_bpb_by_lane(
    prediction: BytePrediction, targets: Tensor, epsilon: float = 0.0
) -> Tensor:
    correct, _bits = ray_correct_probabilities(prediction, targets)
    if not 0.0 <= epsilon < 0.5:
        raise ValueError("epsilon must lie in [0, 0.5)")
    if epsilon:
        correct = epsilon + (1.0 - 2.0 * epsilon) * correct
    nll = -torch.log(correct.clamp_min(torch.finfo(correct.dtype).tiny)).sum(dim=-1)
    return nll.mean(dim=-1) / math.log(2.0)


def tensor_float(value: Tensor) -> float:
    return float(value.detach().item())


def tensor_integer(value: Tensor) -> int:
    return int(value.detach().item())


def decoder_counterfactuals(
    prediction: BytePrediction, targets: Tensor
) -> dict[str, dict[str, float | int]]:
    if not isinstance(prediction, OrthogonalRayBitCoordinates):
        raise TypeError("decoder diagnostics require orthogonal-ray predictions")
    detached_prediction = OrthogonalRayBitCoordinates(
        prediction.radians.detach().float().requires_grad_(True),
        prediction.zero_ray_radians.detach().float(),
        prediction.one_ray_radians.detach().float(),
    )
    raw_correct, target_bits = ray_correct_probabilities(detached_prediction, targets)
    records: dict[str, dict[str, float | int]] = {}
    for label, epsilon in (("none", 0.0), ("2^-16", 2.0**-16), ("2^-12", 2.0**-12)):
        lane = ray_bpb_by_lane(detached_prediction, targets, epsilon)
        loss = lane.mean() * math.log(2.0)
        local_gradient = torch.autograd.grad(
            loss, detached_prediction.radians, retain_graph=True
        )[0]
        absolute_gradient = local_gradient.abs()
        flat_index = tensor_integer(absolute_gradient.argmax())
        bit = flat_index % 8
        token_offset = (flat_index // 8) % targets.shape[1]
        batch_lane = flat_index // (8 * targets.shape[1])
        records[label] = {
            "epsilon": epsilon,
            "bpb": tensor_float(lane.mean()),
            "maximum_lane_bpb": tensor_float(lane.max()),
            "maximum_lane": tensor_integer(lane.argmax()),
            "output_phase_gradient_norm": tensor_float(
                local_gradient.float().square().sum().sqrt()
            ),
            "output_phase_gradient_abs_max": tensor_float(absolute_gradient.max()),
            "maximum_gradient_lane": batch_lane,
            "maximum_gradient_token_offset": token_offset,
            "maximum_gradient_bit": bit,
            "maximum_gradient_target_bit": tensor_integer(
                target_bits[batch_lane, token_offset, bit]
            ),
            "maximum_gradient_raw_correct_probability": tensor_float(
                raw_correct[batch_lane, token_offset, bit]
            ),
        }
    return records


def text_excerpt(inputs: Tensor, final_target: Tensor, limit: int = 240) -> str:
    octets = bytes(cast(list[int], inputs.to(torch.uint8).tolist())) + bytes(
        (tensor_integer(final_target),)
    )
    return " ".join(octets.decode("utf-8", errors="replace").split())[:limit]


def corpus_observation(
    inputs: Tensor,
    targets: Tensor,
    positions: Tensor,
    documents: Tensor,
    prior_documents: Tensor | None,
    document_ids: list[str],
    per_lane_bpb: Tensor,
    focus_lanes: list[int],
) -> dict[str, object]:
    changed = (
        torch.zeros_like(documents, dtype=torch.bool)
        if prior_documents is None
        else documents.cpu() != prior_documents.cpu()
    )
    worst = cast(list[int], per_lane_bpb.argsort(descending=True)[:4].tolist())
    changed_lanes = cast(list[int], changed.nonzero().flatten().tolist())
    selected = list(dict.fromkeys(changed_lanes + focus_lanes + worst))
    return {
        "unique_document_count": documents.unique().numel(),
        "document_changed_lanes": changed_lanes,
        "selected_lanes": [
            {
                "lane": lane,
                "lane_bpb": tensor_float(per_lane_bpb[lane]),
                "document_index": tensor_integer(documents[lane]),
                "document_id": document_ids[tensor_integer(documents[lane])],
                "position_start": tensor_integer(positions[lane, 0]),
                "position_end": tensor_integer(positions[lane, -1]),
                "excerpt": text_excerpt(inputs[lane], targets[lane, -1]),
            }
            for lane in selected
        ],
    }


def geometry_gradient_statistics(model: nn.Module) -> dict[str, dict[str, float | int]]:
    totals: dict[ParameterGeometry, tuple[int, float, float]] = {}
    for item in classify_parameters(model):
        gradient = item.parameter.grad
        if gradient is None:
            continue
        values = gradient.detach().float()
        count, square_sum, maximum = totals.get(item.geometry, (0, 0.0, 0.0))
        totals[item.geometry] = (
            count + values.numel(),
            square_sum + float(values.square().sum()),
            max(maximum, float(values.abs().max())),
        )
    return {
        geometry.value: {
            "elements": count,
            "rms": math.sqrt(square_sum / count),
            "abs_max": maximum,
        }
        for geometry, (count, square_sum, maximum) in totals.items()
    }


def save_replay_state(
    destination: Path,
    step: int,
    model: PurePhaseByteLanguageModel,
    optimizer: torch.optim.Optimizer,
    sampler: DocumentRunSampler,
    checkpoint_metadata: dict[str, object],
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".partial")
    torch.save(
        {
            **checkpoint_metadata,
            "step": step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "sampler_state": sampler.state_dict(),
            "torch_rng": torch.get_rng_state(),
            "origin": "diagnostic eager CPU replay; not CUDA-bit-identical",
        },
        temporary,
    )
    temporary.replace(destination)


def torchlens_forward(
    model: PurePhaseByteLanguageModel,
    inputs: Tensor,
    positions: Tensor,
    documents: Tensor,
) -> tuple[BytePrediction, TorchLensTrace]:
    trace = cast(
        TorchLensTrace,
        tl.trace(
            model,
            (inputs, positions, documents),
            output_transform=identity_output,
            layers_to_save="all",
            save_grads=True,
            save_raw_activations=True,
            save_raw_gradients=True,
            backward_ready=True,
            verbose=False,
        ),
    )
    prediction = trace.raw_output
    if not isinstance(
        prediction,
        (OrthogonalRayBitCoordinates,),
    ):
        raise TypeError(
            f"TorchLens returned unsupported prediction type {type(prediction)!r}"
        )
    return prediction, trace


def main() -> None:
    args = arguments()
    if args.intraop_threads < 1 or args.interop_threads < 1:
        raise ValueError("CPU thread counts must be positive")
    torch.set_num_threads(args.intraop_threads)
    torch.set_num_interop_threads(args.interop_threads)
    checkpoint = mapping(
        torch.load(args.checkpoint, map_location="cpu", weights_only=False),
        "checkpoint",
    )
    if checkpoint.get("architecture_key") != SEQUENCE_HARMONIC_ARCHITECTURE_KEY:
        raise ValueError("checkpoint is not the sequence-harmonic architecture")
    first_step = scalar_integer(checkpoint.get("step"), "checkpoint step")
    if args.end_step <= first_step:
        raise ValueError("end step must follow the checkpoint")
    config = PurePhaseConfig(**cast(Any, mapping(checkpoint.get("config"), "config")))
    torchlens_steps = integer_steps(args.torchlens_steps)
    if torchlens_steps and args.torchlens_output_dir is None:
        raise ValueError("--torchlens-output-dir is required with --torchlens-steps")
    if args.state_cache_every < 0:
        raise ValueError("--state-cache-every cannot be negative")
    if args.state_cache_every and args.state_cache_dir is None:
        raise ValueError("--state-cache-dir is required with --state-cache-every")

    checkpoint_metadata = {
        key: value
        for key, value in checkpoint.items()
        if key not in {"step", "model", "optimizer", "sampler_state", "torch_rng"}
    }
    spans_sha3_256 = hashlib.sha3_256(args.spans.read_bytes()).hexdigest()
    corpus_manifest_path = args.corpus.with_name(f"{args.corpus.stem}_manifest.json")
    corpus_manifest: object = (
        json.loads(corpus_manifest_path.read_bytes())
        if corpus_manifest_path.is_file()
        else None
    )
    replay_binding = {
        "corpus_path": str(args.corpus.resolve()),
        "corpus_bytes": args.corpus.stat().st_size,
        "corpus_manifest": corpus_manifest,
        "spans_path": str(args.spans.resolve()),
        "spans_sha3_256": spans_sha3_256,
        "compute_dtype": args.compute_dtype,
        "intraop_threads": args.intraop_threads,
        "interop_threads": args.interop_threads,
    }
    checkpoint_metadata["diagnostic_replay_binding"] = replay_binding

    spans = parse_spans(args.spans)
    partitions = partition_corpus(
        spans,
        config.sequence_length,
        config.iid_validation_fraction,
        config.iid_validation_segments_per_document,
    )
    with args.corpus.open("rb") as stream:
        corpus_mapping = mmap.mmap(stream.fileno(), length=0, access=mmap.ACCESS_COPY)
    packed = PackedByteCorpus(
        torch.frombuffer(corpus_mapping, dtype=torch.uint8),
        "not_rehashed_for_update_trace",
        "checkpoint_bound_update_trace",
        corpus_mapping,
    )
    sampler = DocumentRunSampler(
        packed,
        partitions.train,
        "traced train",
        config.sequence_length,
        torch.device("cpu"),
        config.seed + 1,
    )
    sampler.load_state_dict(
        tensor_mapping(checkpoint.get("sampler_state"), "sampler state")
    )
    checkpoint_rng = checkpoint.get("torch_rng")
    if isinstance(checkpoint_rng, Tensor):
        torch.set_rng_state(checkpoint_rng.cpu())

    model = PurePhaseByteLanguageModel(config, len(spans)).to("cpu")
    model.load_state_dict(tensor_mapping(checkpoint.get("model"), "model state"))
    optimizer = torch.optim.AdamW(
        optimizer_parameter_groups(model, config.weight_decay),
        lr=config.learning_rate,
        betas=(0.9, 0.95),
        fused=False,
    )
    optimizer.load_state_dict(mapping(checkpoint.get("optimizer"), "optimizer state"))
    for group in optimizer.param_groups:
        group["fused"] = False
        group["foreach"] = False
        group["capturable"] = False

    started = time.perf_counter()
    print(
        json.dumps(
            {
                "event": "cpu_update_trace_start",
                "checkpoint_step": first_step,
                "end_step": args.end_step,
                **replay_binding,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    for step in range(first_step, args.end_step):
        completed = step + 1
        rate = learning_rate(config, step)
        for group in optimizer.param_groups:
            group["lr"] = rate
        prior_documents = (
            None
            if sampler.lane_segment is None
            else sampler.global_document[sampler.lane_segment].clone()
        )
        inputs, targets, positions, documents = sampler.sample(config.batch_size)
        optimizer.zero_grad(set_to_none=True)
        update_started = time.perf_counter()
        trace: TorchLensTrace | None = None
        with torch.autocast(
            "cpu",
            dtype=torch.bfloat16,
            enabled=args.compute_dtype == "bfloat16",
        ):
            if completed in torchlens_steps:
                prediction, trace = torchlens_forward(
                    model, inputs, positions, documents
                )
            else:
                prediction = cast(BytePrediction, model(inputs, positions, documents))
            measurement = measure_prediction(prediction, targets)
        per_lane_bpb = ray_bpb_by_lane(prediction, targets)
        counterfactuals = decoder_counterfactuals(prediction, targets)
        mechanism_before_update = model.diagnostic_metrics()
        if trace is None:
            measurement.loss.backward()
        else:
            trace.log_backward(measurement.loss)
        gradient_groups_before_clip = geometry_gradient_statistics(model)
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), config.grad_clip, error_if_nonfinite=True
        )
        gradient_groups_after_clip = geometry_gradient_statistics(model)
        trace_path: str | None = None
        if trace is not None:
            if args.torchlens_output_dir is None:
                raise AssertionError("validated TorchLens destination disappeared")
            destination = args.torchlens_output_dir / f"step-{completed:05d}"
            destination.parent.mkdir(parents=True, exist_ok=True)
            tl.save(
                trace,
                destination,
                include_outs=True,
                include_grads=True,
                include_activations=True,
                include_source=True,
                overwrite=True,
            )
            trace_path = str(destination.resolve())
        optimizer.step()
        model.project_parameters_()
        mechanism_after_update = model.diagnostic_metrics()
        if (
            args.state_cache_every
            and completed % args.state_cache_every == 0
            and args.state_cache_dir is not None
        ):
            save_replay_state(
                args.state_cache_dir / f"cpu-replay.step-{completed:05d}.pt",
                completed,
                model,
                optimizer,
                sampler,
                checkpoint_metadata,
            )
        elapsed = time.perf_counter() - update_started
        record: dict[str, object] = {
            "event": "cpu_update_trace",
            "step": completed,
            "bpb": tensor_float(measurement.metrics["bpb"]),
            "gradient_norm_before_clip": tensor_float(gradient_norm),
            "clip_multiplier": min(
                1.0, config.grad_clip / (tensor_float(gradient_norm) + 1.0e-6)
            ),
            "learning_rate": rate,
            "update_seconds": elapsed,
            "trace_seconds": time.perf_counter() - started,
            "lane_bpb": {
                "minimum": tensor_float(per_lane_bpb.min()),
                "median": tensor_float(per_lane_bpb.median()),
                "maximum": tensor_float(per_lane_bpb.max()),
                "maximum_lane": tensor_integer(per_lane_bpb.argmax()),
            },
            "decoder_counterfactual": counterfactuals,
            "corpus": corpus_observation(
                inputs,
                targets,
                positions,
                documents,
                prior_documents,
                [span.document_id for span in spans],
                per_lane_bpb,
                list(
                    {
                        int(values["maximum_gradient_lane"])
                        for values in counterfactuals.values()
                    }
                ),
            ),
            "gradient_by_geometry_before_clip": gradient_groups_before_clip,
            "gradient_by_geometry_after_clip": gradient_groups_after_clip,
            "mechanism_before_update": mechanism_before_update,
            "mechanism_after_update": mechanism_after_update,
            "torchlens_bundle": trace_path,
        }
        print(json.dumps(record, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
