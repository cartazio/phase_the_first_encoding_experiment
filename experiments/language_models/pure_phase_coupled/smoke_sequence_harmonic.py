#!/usr/bin/env python3
"""Exercise per-layer sequence phases and harmonic attention end to end.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import math
from typing import cast

import torch
from torch import Tensor

from phase_the_first.byte_language_model import (
    OrthogonalRayBitCoordinates,
    measure_prediction,
    shortest_arc_distance,
)
from phase_the_first.geometry import Phase, apply_integer_character_map, retract_phase
from phase_the_first.phase_scalar_hybrid import (
    ParameterGeometry,
    classify_parameters,
)
from phase_the_first.pure_phase_language_model import (
    PhaseReadoutFlavor,
    PurePhaseBlock,
    PurePhaseByteLanguageModel,
    PurePhaseConfig,
    ResidualOutputInitialization,
    TokenPhaseEncoding,
)


def _prediction_radians(prediction: object) -> Tensor:
    if not isinstance(prediction, OrthogonalRayBitCoordinates):
        raise TypeError("smoke requires the orthogonal-ray prediction parameterization")
    return prediction.radians


def _character_reduction(term_phase: Phase, depth: int) -> Phase:
    """Reduce any number of term characters to one in exactly ``depth`` maps."""
    if depth < 1:
        raise ValueError("character reduction depth must be positive")
    term_count = term_phase.radians.shape[-1]
    first_arity = max(2, term_count - depth + 1)
    first_arity = min(first_arity, term_count)
    first = torch.zeros(
        term_count - first_arity + 1,
        term_count,
        dtype=torch.int64,
        device=term_phase.radians.device,
    )
    first[0, :first_arity] = 1
    for output in range(1, first.shape[0]):
        first[output, first_arity + output - 1] = 1
    reduced = apply_integer_character_map(term_phase, first)
    maps_used = 1
    while reduced.radians.shape[-1] > 1:
        width = reduced.radians.shape[-1]
        combine = torch.zeros(
            width - 1,
            width,
            dtype=torch.int64,
            device=term_phase.radians.device,
        )
        combine[0, :2] = 1
        for output in range(1, width - 1):
            combine[output, output + 1] = 1
        reduced = apply_integer_character_map(reduced, combine)
        maps_used += 1
    identity = torch.ones((1, 1), dtype=torch.int64, device=term_phase.radians.device)
    while maps_used < depth:
        reduced = apply_integer_character_map(reduced, identity)
        maps_used += 1
    if maps_used != depth:
        raise AssertionError(f"requested depth {depth}, constructed {maps_used}")
    return reduced


def _check_character_decompositions(device: torch.device) -> None:
    float32_angle_tolerance = 5.0e-5
    theta = torch.linspace(-math.pi, math.pi, 257, device=device)[:, None]
    available_modes = (5, 7, 11, 13, 17)
    for term_count in (3, 4, 5):
        modes = torch.tensor(
            available_modes[:term_count], dtype=torch.float32, device=device
        )
        offsets = torch.linspace(-0.7, 0.9, term_count, device=device)
        terms = retract_phase(Phase(theta * modes[None, :] + offsets[None, :]))
        expected = retract_phase(Phase(theta * modes.sum() + offsets.sum())).radians
        for depth in range(1, 5):
            actual = _character_reduction(terms, depth).radians
            error = shortest_arc_distance(actual, expected).max().item()
            if error > float32_angle_tolerance:
                raise AssertionError(
                    f"{term_count}-term depth-{depth} character error {error}"
                )

    integer_modes = torch.tensor(((2, -3, 5),), dtype=torch.int64, device=device)
    sample = Phase(torch.randn(31, 3, device=device))
    shifted = Phase(sample.radians + math.tau * torch.tensor((1, -2, 4), device=device))
    original = apply_integer_character_map(sample, integer_modes).radians
    equivalent = apply_integer_character_map(shifted, integer_modes).radians
    quotient_error = shortest_arc_distance(original, equivalent).max().item()
    if quotient_error > float32_angle_tolerance:
        raise AssertionError(
            f"integer character map broke quotient by {quotient_error}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(1_847_293_651)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(1_847_293_651)
        torch.set_float32_matmul_precision("high")
    _check_character_decompositions(device)

    config = PurePhaseConfig(
        steps=1,
        batch_size=2,
        sequence_length=16,
        layers=2,
        phase_hidden_dimensions=64,
        token_encoding=TokenPhaseEncoding.CENTERED_ORTHOGONAL_BITS.value,
        readout_flavor=PhaseReadoutFlavor.FIXED_BIT_COORDINATES.value,
        residual_output_initialization=(
            ResidualOutputInitialization.DEPTH_SCALED_XAVIER.value
        ),
        per_layer_sequence_phase=True,
        sequence_phase_periods=(17, 67, 257, 1021),
        attention_score_harmonics=(2,),
        compile_model=args.compile,
    )
    raw_model = PurePhaseByteLanguageModel(config, document_count=3).to(device)
    classified = classify_parameters(raw_model)
    compact = [
        item
        for item in classified
        if item.geometry is ParameterGeometry.COMPACT_INTERVAL
    ]
    circular = [
        item for item in classified if item.geometry is ParameterGeometry.PHASE_ANGLE
    ]
    if not compact or not circular:
        raise AssertionError("spectral atoms lack compact or circular parameters")
    model: torch.nn.Module = raw_model
    if args.compile:
        model = cast(
            torch.nn.Module,
            torch.compile(
                raw_model, fullgraph=True, dynamic=False, mode="reduce-overhead"
            ),
        )

    tokens = torch.randint(0, 256, (2, 16), device=device)
    targets = torch.randint(0, 256, (2, 16), device=device)
    positions = torch.arange(16, device=device)[None, :].expand(2, -1)
    documents = torch.tensor((0, 2), device=device)

    prediction = model(tokens, positions, documents)
    measurement = measure_prediction(prediction, targets)
    if not bool(torch.isfinite(measurement.loss)):
        raise AssertionError("sequence-harmonic loss is not finite")
    initial_loss = measurement.loss.detach().float().item()
    measurement.loss.backward()
    optimizer = torch.optim.SGD(raw_model.parameters(), lr=1.0e-3)
    optimizer.step()
    raw_model.project_parameters_()
    optimizer.zero_grad(set_to_none=True)

    prediction = model(tokens, positions, documents)
    measurement = measure_prediction(prediction, targets)
    if not bool(torch.isfinite(measurement.loss)):
        raise AssertionError("post-bootstrap sequence-harmonic loss is not finite")
    measurement.loss.backward()

    for layer, block in enumerate(raw_model.blocks):
        block = cast(PurePhaseBlock, block)
        adapter = block.attention.sequence_phase_adapter
        atoms = block.attention.harmonic_score_atoms
        if adapter is None or adapter.phase_offsets.values.grad is None:
            raise AssertionError(f"layer {layer} sequence adapter has no gradient")
        if adapter.amplitudes.values.grad is None:
            raise AssertionError(f"layer {layer} sequence amplitude has no gradient")
        if atoms is None or atoms.amplitudes.values.grad is None:
            raise AssertionError(f"layer {layer} harmonic score has no gradient")
        if not bool(torch.isfinite(adapter.phase_offsets.values.grad).all()):
            raise AssertionError(f"layer {layer} sequence gradient is not finite")
        if not bool(torch.isfinite(adapter.amplitudes.values.grad).all()):
            raise AssertionError(
                f"layer {layer} sequence amplitude gradient is not finite"
            )
        if not bool(torch.isfinite(atoms.amplitudes.values.grad).all()):
            raise AssertionError(f"layer {layer} harmonic gradient is not finite")
        if not bool(adapter.phase_offsets.values.grad.ne(0).any()):
            raise AssertionError(f"layer {layer} sequence adapter gradient is zero")
        if not bool(adapter.amplitudes.values.grad.ne(0).any()):
            raise AssertionError(f"layer {layer} sequence amplitude gradient is zero")
        if not bool(atoms.amplitudes.values.grad.ne(0).any()):
            raise AssertionError(f"layer {layer} harmonic gradient is zero")
        if not bool(adapter.amplitudes.values.abs().le(1.0).all()):
            raise AssertionError(f"layer {layer} sequence amplitude escaped support")
        if not bool(atoms.amplitudes.values.abs().le(1.0).all()):
            raise AssertionError(f"layer {layer} harmonic amplitude escaped support")

    prefix = 9
    altered = tokens.clone()
    altered[:, prefix:] = torch.randint(
        0, 256, altered[:, prefix:].shape, device=device
    )
    with torch.no_grad():
        original_prefix = _prediction_radians(model(tokens, positions, documents))[
            :, :prefix
        ].clone()
        altered_prefix = _prediction_radians(model(altered, positions, documents))[
            :, :prefix
        ].clone()
    if not bool(torch.equal(original_prefix, altered_prefix)):
        maximum_error = (original_prefix - altered_prefix).abs().max().item()
        raise AssertionError(f"causality changed a prefix by {maximum_error}")

    print(
        {
            "device": str(device),
            "compiled": args.compile,
            "initial_loss": initial_loss,
            "post_bootstrap_loss": measurement.loss.detach().float().item(),
            "periods": config.sequence_phase_periods,
            "harmonics": config.attention_score_harmonics,
            "causal_prefix": prefix,
            "status": "ok",
        }
    )


if __name__ == "__main__":
    main()
