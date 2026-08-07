"""Runner for matched pure-phase treatments of the coupled phase router."""

from __future__ import annotations

import argparse
from pathlib import Path

from .coupled_language_model import CoupledConfig
from .coupled_training import TrainingArchitecture, run
from .phase_scalar_hybrid import InitializationFlavor
from .pure_phase_language_model import (
    ARCHITECTURE_KEY,
    ARCHITECTURE_SCHEMA_VERSION,
    FIXED_BIT_ARCHITECTURE_KEY,
    FIXED_BIT_ARCHITECTURE_SCHEMA_VERSION,
    JOINT_BYTE_DISTANCE_ARCHITECTURE_KEY,
    JOINT_BYTE_DISTANCE_ARCHITECTURE_SCHEMA_VERSION,
    ORTHOGONAL_RAY_ARCHITECTURE_KEY,
    ORTHOGONAL_RAY_ARCHITECTURE_SCHEMA_VERSION,
    SEQUENCE_HARMONIC_ARCHITECTURE_KEY,
    SEQUENCE_HARMONIC_ARCHITECTURE_SCHEMA_VERSION,
    SEQUENCE_HARMONIC_JOINT_BYTE_DISTANCE_ARCHITECTURE_KEY,
    SEQUENCE_HARMONIC_JOINT_BYTE_DISTANCE_ARCHITECTURE_SCHEMA_VERSION,
    PhaseReadoutFlavor,
    PurePhaseByteLanguageModel,
    PurePhaseConfig,
    ResidualOutputInitialization,
    TokenPhaseEncoding,
)


def build_model(
    config: CoupledConfig, document_count: int
) -> PurePhaseByteLanguageModel:
    if not isinstance(config, PurePhaseConfig):
        raise TypeError("pure-phase architecture requires PurePhaseConfig")
    return PurePhaseByteLanguageModel(config, document_count)


LEARNED_PROTOTYPE_ARCHITECTURE = TrainingArchitecture(
    ARCHITECTURE_KEY,
    ARCHITECTURE_SCHEMA_VERSION,
    build_model,
    "phase_router_oriented_payload_uncapped_rotations",
    "phase_observation_typed_swiglu_uncapped_rotations",
    "phase_prototype",
    Path(__file__).resolve().with_name("pure_phase_language_model.py"),
)

FIXED_BIT_ARCHITECTURE = TrainingArchitecture(
    FIXED_BIT_ARCHITECTURE_KEY,
    FIXED_BIT_ARCHITECTURE_SCHEMA_VERSION,
    build_model,
    "phase_router_oriented_payload_uncapped_rotations",
    "phase_observation_typed_swiglu_uncapped_rotations",
    "fixed_bit_phase_coordinates_short_arc_l1",
    Path(__file__).resolve().with_name("pure_phase_language_model.py"),
)

ORTHOGONAL_RAY_ARCHITECTURE = TrainingArchitecture(
    ORTHOGONAL_RAY_ARCHITECTURE_KEY,
    ORTHOGONAL_RAY_ARCHITECTURE_SCHEMA_VERSION,
    build_model,
    "phase_router_oriented_payload_uncapped_rotations",
    "phase_observation_typed_swiglu_uncapped_rotations",
    "centered_orthogonal_ray_squared_projection_byte_nll",
    Path(__file__).resolve().with_name("pure_phase_language_model.py"),
)

JOINT_BYTE_DISTANCE_ARCHITECTURE = TrainingArchitecture(
    JOINT_BYTE_DISTANCE_ARCHITECTURE_KEY,
    JOINT_BYTE_DISTANCE_ARCHITECTURE_SCHEMA_VERSION,
    build_model,
    "phase_router_oriented_payload_uncapped_rotations",
    "phase_observation_typed_swiglu_uncapped_rotations",
    "all_256_byte_arrangements_joint_projective_distance_softmax",
    Path(__file__).resolve().with_name("pure_phase_language_model.py"),
)

SEQUENCE_HARMONIC_ORTHOGONAL_RAY_ARCHITECTURE = TrainingArchitecture(
    SEQUENCE_HARMONIC_ARCHITECTURE_KEY,
    SEQUENCE_HARMONIC_ARCHITECTURE_SCHEMA_VERSION,
    build_model,
    "full_circle_coprime_sequence_and_relative_harmonic_spectral_atoms",
    "phase_observation_typed_swiglu_uncapped_rotations",
    "centered_orthogonal_ray_squared_projection_byte_nll",
    Path(__file__).resolve().with_name("pure_phase_language_model.py"),
)

SEQUENCE_HARMONIC_JOINT_BYTE_DISTANCE_ARCHITECTURE = TrainingArchitecture(
    SEQUENCE_HARMONIC_JOINT_BYTE_DISTANCE_ARCHITECTURE_KEY,
    SEQUENCE_HARMONIC_JOINT_BYTE_DISTANCE_ARCHITECTURE_SCHEMA_VERSION,
    build_model,
    "full_circle_coprime_sequence_and_relative_harmonic_spectral_atoms",
    "phase_observation_typed_swiglu_uncapped_rotations",
    "all_256_byte_arrangements_joint_projective_distance_softmax",
    Path(__file__).resolve().with_name("pure_phase_language_model.py"),
)

# Backward-compatible import name for the already-recorded learned-head runs.
ARCHITECTURE = LEARNED_PROTOTYPE_ARCHITECTURE


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--token-encoding",
        choices=tuple(encoding.value for encoding in TokenPhaseEncoding),
        required=True,
    )
    parser.add_argument(
        "--readout",
        choices=tuple(flavor.value for flavor in PhaseReadoutFlavor),
        default=PhaseReadoutFlavor.LEARNED_PROTOTYPES.value,
    )
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--per-layer-sequence-phase", action="store_true")
    parser.add_argument(
        "--sequence-phase-periods",
        default="17,67,257,1021",
        help="comma-separated full-circle sequence periods",
    )
    parser.add_argument(
        "--attention-score-harmonics",
        default="",
        help="comma-separated additional relative-angle harmonics above m=1",
    )
    parser.add_argument(
        "--residual-output-initialization",
        choices=tuple(flavor.value for flavor in ResidualOutputInitialization),
        default=ResidualOutputInitialization.UNSCALED_XAVIER.value,
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--sequence-length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=1_847_293_651)
    parser.add_argument("--eval-batches", type=int, default=16)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--training-heartbeat-interval", type=int, default=100)
    parser.add_argument("--validation-interval", type=int, default=1_000)
    parser.add_argument("--intermediates-per-doubling", type=int, default=3)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument(
        "--initialization",
        choices=tuple(flavor.value for flavor in InitializationFlavor),
        default=InitializationFlavor.WILD.value,
    )
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--spans", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tensorboard-dir", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--checkpoint-request",
        type=Path,
        help="checkpoint and consume this request file at the next heartbeat",
    )
    return parser.parse_args()


def _integer_tuple(raw: str, label: str) -> tuple[int, ...]:
    stripped = raw.strip()
    if not stripped:
        return ()
    try:
        values = tuple(int(value.strip()) for value in stripped.split(","))
    except ValueError as error:
        raise ValueError(f"{label} must be comma-separated integers") from error
    if any(value <= 0 for value in values):
        raise ValueError(f"{label} values must be positive")
    return values


def main() -> None:
    args = arguments()
    root = Path(__file__).resolve().parents[2]
    sequence_phase_periods = _integer_tuple(
        args.sequence_phase_periods, "sequence phase periods"
    )
    attention_score_harmonics = _integer_tuple(
        args.attention_score_harmonics, "attention score harmonics"
    )
    config = PurePhaseConfig(
        token_encoding=args.token_encoding,
        readout_flavor=args.readout,
        steps=args.steps,
        layers=args.layers,
        residual_output_initialization=args.residual_output_initialization,
        batch_size=args.batch_size,
        sequence_length=args.sequence_length,
        seed=args.seed,
        eval_batches=args.eval_batches,
        warmup_steps=args.warmup_steps,
        intermediates_per_doubling=args.intermediates_per_doubling,
        compile_model=not args.no_compile,
        initialization=args.initialization,
        per_layer_sequence_phase=args.per_layer_sequence_phase,
        sequence_phase_periods=sequence_phase_periods,
        attention_score_harmonics=attention_score_harmonics,
    )
    corpus = args.corpus or (
        root / "data" / "training_corpora" / "gitenberg_math_scifi_v1.bin"
    )
    spans = args.spans or (
        root / "data" / "training_corpora" / "gitenberg_math_scifi_v1_spans.tsv"
    )
    output = args.output or (
        root
        / "logs"
        / f"pure_phase_l{args.layers}_{args.token_encoding}_{args.readout}_10k.jsonl"
    )
    tensorboard = args.tensorboard_dir or root / "runs" / output.stem
    sequence_harmonic_treatment = args.per_layer_sequence_phase or bool(
        attention_score_harmonics
    )
    if sequence_harmonic_treatment:
        if args.readout != PhaseReadoutFlavor.JOINT_BYTE_ARRANGEMENT_DISTANCE.value:
            raise ValueError(
                "sequence-harmonic training requires joint byte distance readout"
            )
        if args.token_encoding != TokenPhaseEncoding.CENTERED_ORTHOGONAL_BITS.value:
            raise ValueError(
                "the first sequence-harmonic treatment requires centered orthogonal bits"
            )
        architecture = SEQUENCE_HARMONIC_JOINT_BYTE_DISTANCE_ARCHITECTURE
    elif args.readout == PhaseReadoutFlavor.JOINT_BYTE_ARRANGEMENT_DISTANCE.value:
        if args.token_encoding != TokenPhaseEncoding.CENTERED_ORTHOGONAL_BITS.value:
            raise ValueError(
                "joint byte distance readout requires centered orthogonal bits"
            )
        architecture = JOINT_BYTE_DISTANCE_ARCHITECTURE
    elif args.readout == PhaseReadoutFlavor.FIXED_BIT_COORDINATES.value:
        architecture = (
            ORTHOGONAL_RAY_ARCHITECTURE
            if args.token_encoding == TokenPhaseEncoding.CENTERED_ORTHOGONAL_BITS.value
            else FIXED_BIT_ARCHITECTURE
        )
    else:
        architecture = LEARNED_PROTOTYPE_ARCHITECTURE
    run(
        config,
        corpus,
        spans,
        output,
        tensorboard,
        args.resume,
        checkpoint_request_path=args.checkpoint_request,
        training_heartbeat_interval=args.training_heartbeat_interval,
        validation_interval=args.validation_interval,
        architecture=architecture,
    )


if __name__ == "__main__":
    main()
