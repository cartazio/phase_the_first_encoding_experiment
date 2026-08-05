# pyright: strict

"""Compare byte/context phase encodings and complex-polar transformer internals.

Author: Carter Schonwald

Provenance: semantic-path continuation of
``experiments/phase_token_transformer/contextual_phase_token_layouts---draft-v13.py``
at Git commit ``d262e56cc11c27d026ab212cede834b10e097c8c``. Earlier mechanisms and
recovery coordinates are indexed in ``experiments/HISTORY.md``.

The prose task pairs an exact 16-dimensional complex ETF byte code with 32
equal-energy context lanes. This live variant adds deterministic score-once corpus epochs,
seedless exhaustive evaluation, masked causal-context tails, explicit sampler
cursors, and candidate-inert schedule/transformer seeds. Exact window-local
sequence arrival remains separate from parent-local source provenance. Relative
attention consumes separately typed sequence and provenance phase distances;
paragraph CRT, line, and byte characters form a nested provenance product. A
tied phase-codebook head forecasts provenance eight bytes ahead as a categorical
posterior and its complex moment. Dormant, detached, and auxiliary arms
distinguish random emission, decodability, and representation shaping without
feeding predictions back into the model.

The older arbitrary paired-real transformer remains available beside a
complex-polar block with complex-linear mixing, Hermitian attention, an explicit
all-zero-angle reference gauge, and nonlinear radius/phase-evidence
cross-coupling. Lossless Cartesian complex values stay authoritative; polar
quantities are lawful observables and operations rather than a singular storage
chart near the cone apex.

The file also retains contextual positional layouts, the synthetic typed-coordinate
retrieval task, projective and magnitude controls, and their algebraic laws so new
architecture arms remain comparable to preserved evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import secrets
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal, cast
from zoneinfo import ZoneInfo

DETERMINISTIC_CUBLAS_WORKSPACE_CONFIG = ":4096:8"
_ = os.environ.setdefault(
    "CUBLAS_WORKSPACE_CONFIG", DETERMINISTIC_CUBLAS_WORKSPACE_CONFIG
)

import torch
from torch import Tensor, nn
from torch.nn import functional as F

TAU = 2.0 * math.pi
AUTHOR = "Carter Schonwald"
ARTIFACT_VERSION = 13

type ModelKind = Literal[
    "none",
    "random_rotate",
    "learned_relative",
    "phase_score",
    "phase_rotate",
    "phase_coupled",
    "phase_coupled_rotate",
]
type RelationKind = Literal["none", "random_rotate", "learned_relative", "phase"]
type TokenEmbeddingKind = Literal[
    "real",
    "phase_moments",
    "quadrant_bits",
    "etf16_context_control",
    "etf16_typed_context",
    "etf16_context32",
    "etf16_nested_context",
    "projective_phase_moments",
]
type PhaseLaneLayoutKind = Literal[
    "semantic_only", "global_position", "split_reference"
]
type MagnitudePowerMode = Literal["fixed", "learned"]
type BlockMagnitudeTransportKind = Literal[
    "tensor", "native_polar", "native_polar_matched", "zero_signal", "observed"
]
type TaskKind = Literal["retrieval", "prose"]
type StudyStage = Literal["smoke", "screen", "confirm"]
type CoordinateForecastMode = Literal[
    "none", "dormant_head", "detached_probe", "auxiliary_forecast"
]

STUDY_STAGE_KINDS: tuple[StudyStage, ...] = ("smoke", "screen", "confirm")
MINIMUM_SCIENTIFIC_UPDATES = 1_000
PROSE_VALIDATION_CHECKPOINTS: tuple[int, ...] = (100, 250, 500, 1_000)
COORDINATE_FORECAST_MODES: tuple[CoordinateForecastMode, ...] = (
    "dormant_head",
    "detached_probe",
    "auxiliary_forecast",
)
PROSE_SEQUENCE_RELATION_MODULI: tuple[int, ...] = (67, 71, 73, 79)
PARAGRAPH_CRT_MODULI: tuple[int, int] = (97, 101)
PARAGRAPH_CAPACITY = 97 * 101
LINE_LOCAL_MODULUS = 127
BYTE_LOCAL_MODULUS = 127
PROSE_PROVENANCE_RELATION_MODULI: tuple[int, ...] = (
    *PARAGRAPH_CRT_MODULI,
    LINE_LOCAL_MODULUS,
    BYTE_LOCAL_MODULUS,
)
PROSE_ATTENTION_RELATION_MODULI: tuple[int, ...] = (
    *PROSE_SEQUENCE_RELATION_MODULI,
    *PROSE_PROVENANCE_RELATION_MODULI,
)
PROSE_ATTENTION_RELATION_FACTORS: tuple[str, ...] = (
    "sequence_mod_67",
    "sequence_mod_71",
    "sequence_mod_73",
    "sequence_mod_79",
    "paragraph_mod_97",
    "paragraph_mod_101",
    "line_within_paragraph_mod_127",
    "byte_within_line_mod_127",
)
DEFAULT_FORECAST_HORIZON = 8
COORDINATE_CONTRACT_VERSION = 2
COORDINATE_CONTRACT_PATH = (
    "notes/coordinate_state_contract_v2_20260804T2011NYC_acb7a573dbcc.md"
)
COORDINATE_CONTRACT_SHA3_256 = (
    "acb7a573dbcc71956d7eec1b5d4c4c458057ff44588993c95a65254f1ded9107"
)
PROVENANCE_PARSER_VERSION = 1


@dataclass(frozen=True, slots=True)
class ProseStudy:
    stage: StudyStage
    optimizer_updates: int
    primary_update: int
    validation_updates: tuple[int, ...]

    @property
    def opens_test(self) -> bool:
        return self.stage == "confirm"

    def payload(self) -> dict[str, object]:
        return {
            "stage": self.stage,
            "optimizer_updates": self.optimizer_updates,
            "primary_update": self.primary_update,
            "validation_updates": self.validation_updates,
            "test_policy": "terminal_confirmation_only"
            if self.opens_test
            else "omitted",
        }


@dataclass(frozen=True, slots=True)
class ProseCandidateProgress:
    index: int
    count: int
    model: ModelKind
    token_embedding: str
    context_arm_id: str | None
    context_radial_gain_l2: float | None
    coordinate_forecast_mode: CoordinateForecastMode
    coordinate_forecast_horizon: int | None
    block_transport: str

    def payload(self) -> dict[str, object]:
        return {
            "candidate_index": self.index,
            "candidate_count": self.count,
            "model": self.model,
            "token_embedding": self.token_embedding,
            "context_arm_id": self.context_arm_id,
            "context_radial_gain_l2": self.context_radial_gain_l2,
            "coordinate_forecast_mode": self.coordinate_forecast_mode,
            "coordinate_forecast_horizon": self.coordinate_forecast_horizon,
            "block_transport": self.block_transport,
        }


@dataclass(frozen=True, slots=True)
class ProgressJournal:
    """Kill-resilient, line-oriented progress for long experiment grids."""

    path: Path | None
    experiment_root: str
    source_sha3_256: str

    @classmethod
    def create(
        cls, path: Path | None, experiment_root: str, source_sha3_256: str
    ) -> ProgressJournal:
        journal = cls(path, experiment_root, source_sha3_256)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb"):
                pass
            journal.emit("run_started", {})
        return journal

    def emit(self, event: str, payload: Mapping[str, object]) -> None:
        if self.path is None:
            return
        record: dict[str, object] = {
            "event": event,
            "observed_at": datetime.now(ZoneInfo("America/New_York")).isoformat(
                timespec="seconds"
            ),
            "experiment_root": self.experiment_root,
            "source_sha3_256": self.source_sha3_256,
            "payload": dict(payload),
        }
        encoded = (json.dumps(record, sort_keys=True) + "\n").encode("utf-8")
        with self.path.open("ab") as stream:
            _ = stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())


def resolve_prose_study(
    stage: StudyStage | None, requested_updates: int | None
) -> ProseStudy:
    resolved_stage: StudyStage = "screen" if stage is None else stage
    optimizer_updates = (
        MINIMUM_SCIENTIFIC_UPDATES if requested_updates is None else requested_updates
    )
    if optimizer_updates <= 0:
        raise ValueError("prose optimizer updates must be positive")
    if (
        resolved_stage in {"screen", "confirm"}
        and optimizer_updates < MINIMUM_SCIENTIFIC_UPDATES
    ):
        raise ValueError(
            f"{resolved_stage} requires at least {MINIMUM_SCIENTIFIC_UPDATES} "
            "updates; use smoke for plumbing"
        )
    checkpoints = [
        update for update in PROSE_VALIDATION_CHECKPOINTS if update < optimizer_updates
    ]
    checkpoints.append(optimizer_updates)
    return ProseStudy(
        stage=resolved_stage,
        optimizer_updates=optimizer_updates,
        primary_update=optimizer_updates,
        validation_updates=tuple(checkpoints),
    )


def validate_nested_scientific_design(
    study: ProseStudy,
    coordinate_forecast_modes: tuple[CoordinateForecastMode, ...],
    forecast_horizon: int,
    models: tuple[ModelKind, ...],
) -> None:
    """Prevent a partial grid from being mislabeled as the locked v12 screen."""
    if (
        study.stage == "screen"
        and coordinate_forecast_modes != COORDINATE_FORECAST_MODES
    ):
        raise ValueError(
            "nested scientific screen requires the ordered "
            "dormant/detached/auxiliary triad"
        )
    if (
        study.stage in {"screen", "confirm"}
        and forecast_horizon != DEFAULT_FORECAST_HORIZON
    ):
        raise ValueError(
            "nested screen/confirmation is locked to forecast horizon "
            f"H={DEFAULT_FORECAST_HORIZON}"
        )
    if study.stage in {"screen", "confirm"} and any(
        kind != "phase_coupled_rotate" for kind in models
    ):
        raise ValueError(
            "nested coordinate screen/confirmation is locked to "
            "phase_coupled_rotate; use a smoke study for rotary ablations"
        )


MODEL_KINDS: tuple[ModelKind, ...] = (
    "none",
    "random_rotate",
    "learned_relative",
    "phase_score",
    "phase_rotate",
    "phase_coupled",
    "phase_coupled_rotate",
)
PROSE_MODEL_KINDS: tuple[ModelKind, ...] = (
    "none",
    "random_rotate",
    "learned_relative",
    "phase_score",
    "phase_coupled",
)
TOKEN_EMBEDDING_KINDS: tuple[TokenEmbeddingKind, ...] = (
    "real",
    "phase_moments",
    "quadrant_bits",
    "etf16_context_control",
    "etf16_typed_context",
    "etf16_context32",
    "etf16_nested_context",
    "projective_phase_moments",
)
type ContextFactorName = Literal["position", "line", "paragraph", "flags"]

CONTEXT_FACTOR_ORDER: tuple[ContextFactorName, ...] = (
    "position",
    "line",
    "paragraph",
    "flags",
)
HIERARCHY_CONTEXT_FACTORS: tuple[ContextFactorName, ...] = (
    "position",
    "line",
    "paragraph",
)


@dataclass(frozen=True, slots=True)
class ContextFactorArm:
    position: bool
    line: bool
    paragraph: bool
    flags: bool

    @classmethod
    def from_id(cls, arm_id: str) -> ContextFactorArm:
        if len(arm_id) != 4 or any(bit not in "01" for bit in arm_id):
            raise ValueError(
                "context arm id must be four binary digits in "
                "position,line,paragraph,flags order"
            )
        return cls(*(bit == "1" for bit in arm_id))

    @property
    def arm_id(self) -> str:
        return "".join(
            "1" if active else "0"
            for active in (self.position, self.line, self.paragraph, self.flags)
        )

    def payload(self) -> dict[str, bool]:
        return {
            "position": self.position,
            "line": self.line,
            "paragraph": self.paragraph,
            "flags": self.flags,
        }

    def is_active(self, factor: ContextFactorName) -> bool:
        if factor == "position":
            return self.position
        if factor == "line":
            return self.line
        if factor == "paragraph":
            return self.paragraph
        return self.flags

    def lane_gate(self) -> tuple[float, ...]:
        return (
            (float(self.position),) * 8
            + (float(self.line),) * 4
            + (float(self.paragraph),) * 4
            + (float(self.flags),) * 8
            + (0.0,) * 8
        )


CONTEXT_FACTOR_ARMS: tuple[ContextFactorArm, ...] = tuple(
    ContextFactorArm.from_id(f"{bits:04b}") for bits in range(16)
)
ZERO_CONTEXT_ARM = ContextFactorArm.from_id("0000")
FULL_CONTEXT_ARM = ContextFactorArm.from_id("1111")


@dataclass(frozen=True, slots=True)
class FixedContextRadialGains:
    """Keep every context lane at the historical equal-energy radius."""

    @property
    def kind(self) -> Literal["fixed"]:
        return "fixed"


@dataclass(frozen=True, slots=True)
class LearnedContextRadialGains:
    """Learn positive factor radii with explicit squared-amplitude pressure."""

    l2_coefficient: float
    regularized_factors: tuple[ContextFactorName, ...] = HIERARCHY_CONTEXT_FACTORS

    def __post_init__(self) -> None:
        if not math.isfinite(self.l2_coefficient) or self.l2_coefficient < 0.0:
            raise ValueError("context radial-gain L2 must be finite and nonnegative")
        if not self.regularized_factors:
            raise ValueError("at least one context radial gain must be regularized")
        if len(set(self.regularized_factors)) != len(self.regularized_factors):
            raise ValueError("regularized context factors must be unique")

    @property
    def kind(self) -> Literal["learned_l2"]:
        return "learned_l2"


type ContextRadialGainSpec = FixedContextRadialGains | LearnedContextRadialGains
FIXED_CONTEXT_RADIAL_GAINS = FixedContextRadialGains()


def resolve_context_factor_arms(
    token_embedding: TokenEmbeddingKind,
    requested_arm_ids: tuple[str, ...] | None,
) -> tuple[ContextFactorArm, ...]:
    if token_embedding != "etf16_context32":
        if requested_arm_ids is not None:
            raise ValueError(
                "--context-arms requires --token-embedding etf16_context32"
            )
        return ()
    if requested_arm_ids is None or requested_arm_ids == ("all",):
        return CONTEXT_FACTOR_ARMS
    if "all" in requested_arm_ids:
        raise ValueError("context arm 'all' cannot be combined with explicit ids")
    arms = tuple(ContextFactorArm.from_id(arm_id) for arm_id in requested_arm_ids)
    if len({arm.arm_id for arm in arms}) != len(arms):
        raise ValueError("context arm ids must be unique")
    return arms


PROSE_CONTEXT_FLAG_NAMES: tuple[str, ...] = (
    "document_start",
    "line_start",
    "paragraph_start",
    "word_start",
    "after_sentence_terminal",
    "indentation",
    "utf8_continuation",
    "ascii_uppercase",
)
KNOWN_ETF_PATH = Path(
    "data/known_packings/"
    "game_of_sloanes_16x256_etf_v1_20260804T155542NYC_b4be358c1036.txt"
)
KNOWN_ETF_SHA3_256 = "b4be358c1036215b61023691da4ab5961189b26563493ce95057e6f8bfb11faf"
PHASE_LANE_LAYOUT_KINDS: tuple[PhaseLaneLayoutKind, ...] = (
    "semantic_only",
    "global_position",
    "split_reference",
)
BLOCK_MAGNITUDE_TRANSPORT_KINDS: tuple[BlockMagnitudeTransportKind, ...] = (
    "tensor",
    "native_polar",
    "native_polar_matched",
    "zero_signal",
    "observed",
)


def relation_kind_for(model_kind: ModelKind) -> RelationKind:
    if model_kind in {
        "phase_score",
        "phase_rotate",
        "phase_coupled",
        "phase_coupled_rotate",
    }:
        return "phase"
    return cast(RelationKind, model_kind)


def paired_real_to_complex(x: Tensor) -> Tensor:
    """Interpret adjacent real channels as complex values without copying."""
    if x.shape[-1] % 2:
        raise ValueError("paired-real tensor requires an even final dimension")
    return torch.view_as_complex(x.reshape(*x.shape[:-1], -1, 2).contiguous())


def complex_to_paired_real(z: Tensor) -> Tensor:
    """Flatten each complex final dimension back into adjacent real channels."""
    return torch.view_as_real(z).flatten(-2)


def floored_sqrt_from_squared_norm(squared_norm: Tensor, floor: float = 1e-8) -> Tensor:
    """Take a norm root with a finite zero subgradient.

    ``sqrt(x).clamp_min(floor)`` has a superficially safe forward value at
    ``x == 0`` but its backward path multiplies the clamp's zero derivative by
    the square root's infinite derivative, producing NaN.  Flooring the
    squared quantity first is forward-equivalent and makes the apex gradient
    well-defined.
    """
    if floor <= 0.0 or not math.isfinite(floor):
        raise ValueError("norm floor must be finite and positive")
    return squared_norm.clamp_min(floor * floor).sqrt()


def unit_complex(value: Tensor) -> Tensor:
    """Return an exact unit phasor, choosing the identity at complex zero."""
    if not torch.is_complex(value):
        raise TypeError("unit phasor conversion requires a complex tensor")
    return unit_complex_from_angle(torch.angle(value))


def unit_complex_from_angle(angle: Tensor) -> Tensor:
    """Construct a unit phasor directly from a real angle tensor."""
    if torch.is_complex(angle):
        raise TypeError("unit phasor angle must be real")
    return torch.polar(torch.ones_like(angle), angle)


def bounded_unitary_turn(raw_pair: Tensor) -> Tensor:
    """Map two real controls to a smooth, exact unitary scalar rotation."""
    if torch.is_complex(raw_pair) or raw_pair.shape[-1] != 2:
        raise TypeError("bounded unitary turn requires a final real pair")
    angle = math.pi * torch.tanh(raw_pair[..., 0]) * torch.sigmoid(raw_pair[..., 1])
    return unit_complex_from_angle(angle)


def seed_torch(seed: int) -> None:
    """Narrow an imprecisely typed PyTorch API at the effect boundary."""
    manual_seed = cast(Callable[[int], torch.Generator], torch.manual_seed)  # pyright: ignore[reportUnknownMemberType]
    _ = manual_seed(seed)


def configure_deterministic_runtime() -> None:
    """Fail on nondeterministic operators instead of silently weakening replay."""
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.set_deterministic_debug_mode("error")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def deterministic_runtime_payload() -> dict[str, object]:
    return {
        "algorithms_enabled": torch.are_deterministic_algorithms_enabled(),
        "warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "debug_mode": torch.get_deterministic_debug_mode(),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
    }


def backward_scalar(loss: Tensor) -> None:
    """Backpropagate one scalar loss through PyTorch's imprecise stub boundary."""
    if loss.ndim != 0:
        raise ValueError(f"expected scalar loss, got shape {tuple(loss.shape)}")
    backward = cast(Callable[[], None], loss.backward)  # pyright: ignore[reportUnknownMemberType]
    backward()


def step_optimizer(optimizer: torch.optim.Optimizer) -> None:
    """Take a closure-free optimizer step through PyTorch's stub boundary."""
    step = cast(Callable[[], object], optimizer.step)
    _ = step()


def synchronized_perf_counter(device: torch.device) -> float:
    """Read wall time only after queued work on the measured device completes."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def initialize_projection(module: nn.Module) -> None:
    if isinstance(module, (nn.Linear, nn.Embedding)):
        nn.init.normal_(module.weight, std=0.02)


def trainable_parameter_count(module: nn.Module) -> int:
    return sum(
        parameter.numel()
        for parameter in module.parameters()
        if parameter.requires_grad
    )


def phase_coupling_parameter_count(d_model: int, enabled: bool) -> int:
    """Count the shared complex phase-coupling law without constructing it."""
    if not enabled:
        return 0
    if d_model % 2:
        raise ValueError("phase coupling requires an even model width")
    complex_width = d_model // 2
    return 2 * complex_width * complex_width + 2 * complex_width


def paired_real_attention_parameter_count(
    config: ExperimentConfig,
    *,
    rotate_values: bool,
) -> int:
    """Count one paired-real coordinate-attention module."""
    d_model = config.d_model
    reference_selector_parameters = d_model * config.heads * config.relation_width
    relation_parameters = config.heads
    rotation_parameters = (
        d_model * config.relation_width + config.heads if rotate_values else 0
    )
    return (
        4 * d_model * d_model
        + reference_selector_parameters
        + relation_parameters
        + rotation_parameters
    )


def native_polar_attention_parameter_count(
    config: ExperimentConfig,
    attention_complex_width: int,
    *,
    rotate_values: bool,
) -> int:
    """Count complex q/k/v and output maps plus gauge/coordinate operators."""
    if attention_complex_width <= 0 or attention_complex_width % config.heads:
        raise ValueError("polar attention width must be positive and head-aligned")
    residual_complex_width = config.d_model // 2
    projections = 8 * residual_complex_width * attention_complex_width
    reference_selector = config.d_model * config.heads * config.relation_width
    relation_parameters = config.heads
    rotation_parameters = (
        2 * attention_complex_width * config.relation_width + config.heads
        if rotate_values
        else 0
    )
    return projections + reference_selector + relation_parameters + rotation_parameters


def paired_real_feed_forward_parameter_count(config: ExperimentConfig) -> int:
    hidden = config.ff_mult * config.d_model
    return 4 * hidden * config.d_model + 2 * hidden + config.d_model


def native_polar_feed_forward_parameter_slope(d_model: int) -> int:
    """Parameters contributed by one complex hidden channel in the polar MLP."""
    if d_model % 2:
        raise ValueError("native polar feed-forward requires an even model width")
    return 5 * d_model + 3


def paired_real_block_parameter_count(
    config: ExperimentConfig,
    *,
    nonlinear_phase: bool,
    rotate_values: bool,
) -> int:
    return (
        2 * config.d_model
        + phase_coupling_parameter_count(config.d_model, nonlinear_phase)
        + paired_real_attention_parameter_count(config, rotate_values=rotate_values)
        + paired_real_feed_forward_parameter_count(config)
    )


@dataclass(frozen=True)
class NativePolarWidths:
    residual_complex: int
    attention_complex: int
    feed_forward_complex: int

    def __post_init__(self) -> None:
        if (
            min(
                self.residual_complex,
                self.attention_complex,
                self.feed_forward_complex,
            )
            <= 0
        ):
            raise ValueError("native polar widths must be positive")


def native_polar_block_parameter_count(
    config: ExperimentConfig,
    widths: NativePolarWidths,
    *,
    nonlinear_phase: bool,
    rotate_values: bool,
) -> int:
    if widths.residual_complex != config.d_model // 2:
        raise ValueError("native residual width must match the model width")
    return (
        config.d_model
        + phase_coupling_parameter_count(config.d_model, nonlinear_phase)
        + native_polar_attention_parameter_count(
            config,
            widths.attention_complex,
            rotate_values=rotate_values,
        )
        + native_polar_feed_forward_parameter_slope(config.d_model)
        * widths.feed_forward_complex
    )


def exact_matched_native_polar_widths(
    config: ExperimentConfig,
    *,
    nonlinear_phase: bool,
    rotate_values: bool,
) -> NativePolarWidths:
    """Solve the positive head-aligned integer widths for exact block equality."""
    residual_width = config.d_model // 2
    target = paired_real_block_parameter_count(
        config,
        nonlinear_phase=nonlinear_phase,
        rotate_values=rotate_values,
    )
    slope = native_polar_feed_forward_parameter_slope(config.d_model)
    candidates: list[NativePolarWidths] = []
    for attention_width in range(config.heads, target + 1, config.heads):
        probe = NativePolarWidths(residual_width, attention_width, 1)
        fixed_with_one_hidden = native_polar_block_parameter_count(
            config,
            probe,
            nonlinear_phase=nonlinear_phase,
            rotate_values=rotate_values,
        )
        fixed = fixed_with_one_hidden - slope
        remainder = target - fixed
        if remainder <= 0:
            break
        feed_forward_width, residue = divmod(remainder, slope)
        if residue == 0 and feed_forward_width > 0:
            candidates.append(
                NativePolarWidths(
                    residual_width,
                    attention_width,
                    feed_forward_width,
                )
            )
    if not candidates:
        raise ValueError("no exact positive head-aligned native polar budget exists")
    legacy_attention = residual_width
    legacy_feed_forward = config.ff_mult * residual_width
    return min(
        candidates,
        key=lambda widths: (
            abs(math.log(widths.attention_complex / legacy_attention))
            + abs(math.log(widths.feed_forward_complex / legacy_feed_forward)),
            widths.attention_complex,
            widths.feed_forward_complex,
        ),
    )


@dataclass(frozen=True)
class ExperimentConfig:
    moduli: tuple[int, ...] = (11, 13, 17, 19)
    offsets: tuple[int, ...] = (-2, -1, 0, 1, 2)
    harmonics: int = 3
    vocab: int = 32
    memory: int = 16
    d_model: int = 96
    heads: int = 4
    layers: int = 3
    ff_mult: int = 3
    dropout: float = 0.0
    nested_parent_masks: bool = False

    @property
    def factors(self) -> int:
        return len(self.moduli)

    @property
    def relation_width(self) -> int:
        parent_mask_width = 2 if self.nested_parent_masks else 0
        return 2 * self.factors * self.harmonics + parent_mask_width


@dataclass(frozen=True)
class RealTokenCodecSpec:
    @property
    def kind(self) -> Literal["real"]:
        return "real"


@dataclass(frozen=True)
class PhaseMomentMeasureSpec:
    atoms: int = 3
    moments: int = 8
    identity_modulus: int = 257

    def __post_init__(self) -> None:
        if self.atoms < 1:
            raise ValueError("phase-moment measure requires at least one atom")
        if self.moments < 1:
            raise ValueError("phase-moment measure requires at least one moment")
        if self.identity_modulus < 2:
            raise ValueError("identity modulus must be at least two")


DEFAULT_PHASE_MOMENT_MEASURE_SPEC = PhaseMomentMeasureSpec()


@dataclass(frozen=True)
class PositionPhaseSpec:
    coordinate_index: int = 3
    modulus: int = 257

    def __post_init__(self) -> None:
        if self.coordinate_index < 0:
            raise ValueError("position coordinate index must be nonnegative")
        if self.modulus < 2:
            raise ValueError("position phase modulus must be at least two")


DEFAULT_POSITION_PHASE_SPEC = PositionPhaseSpec()


@dataclass(frozen=True)
class SemanticOnlyPhaseLayout:
    @property
    def kind(self) -> Literal["semantic_only"]:
        return "semantic_only"


@dataclass(frozen=True)
class GlobalPositionPhaseLayout:
    position: PositionPhaseSpec = DEFAULT_POSITION_PHASE_SPEC

    @property
    def kind(self) -> Literal["global_position"]:
        return "global_position"


@dataclass(frozen=True)
class SplitReferencePhaseLayout:
    position: PositionPhaseSpec = DEFAULT_POSITION_PHASE_SPEC

    @property
    def kind(self) -> Literal["split_reference"]:
        return "split_reference"


type PhaseLaneLayoutSpec = (
    SemanticOnlyPhaseLayout | GlobalPositionPhaseLayout | SplitReferencePhaseLayout
)
SEMANTIC_ONLY_PHASE_LAYOUT = SemanticOnlyPhaseLayout()


def phase_lane_layout_from_cli(kind: PhaseLaneLayoutKind) -> PhaseLaneLayoutSpec:
    if kind == "semantic_only":
        return SemanticOnlyPhaseLayout()
    if kind == "global_position":
        return GlobalPositionPhaseLayout()
    return SplitReferencePhaseLayout()


def position_phase_payload(spec: PositionPhaseSpec) -> dict[str, int]:
    return {
        "coordinate_index": spec.coordinate_index,
        "modulus": spec.modulus,
    }


def phase_lane_layout_payload(spec: PhaseLaneLayoutSpec) -> dict[str, object]:
    if isinstance(spec, SemanticOnlyPhaseLayout):
        return {"kind": spec.kind}
    return {"kind": spec.kind, "position": position_phase_payload(spec.position)}


@dataclass(frozen=True)
class PhaseMomentTokenCodecSpec:
    measure: PhaseMomentMeasureSpec = DEFAULT_PHASE_MOMENT_MEASURE_SPEC
    layout: PhaseLaneLayoutSpec = SEMANTIC_ONLY_PHASE_LAYOUT
    # Empirically conditioned for this experiment's d_model=96.  Keep explicit
    # rather than pretending this is a width-independent universal constant.
    initial_logit_scale: float = 8.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.initial_logit_scale) or self.initial_logit_scale <= 0:
            raise ValueError("initial logit scale must be finite and positive")

    @property
    def kind(self) -> Literal["phase_moments"]:
        return "phase_moments"


@dataclass(frozen=True)
class QuadrantBitTokenCodecSpec:
    layout: PhaseLaneLayoutSpec = SEMANTIC_ONLY_PHASE_LAYOUT
    initial_logit_scale: float = 8.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.initial_logit_scale) or self.initial_logit_scale <= 0:
            raise ValueError("initial logit scale must be finite and positive")

    @property
    def kind(self) -> Literal["quadrant_bits"]:
        return "quadrant_bits"


@dataclass(frozen=True)
class Etf16Context32TokenCodecSpec:
    arm: ContextFactorArm
    source_path: Path = KNOWN_ETF_PATH
    initial_logit_scale: float = 8.0
    radial_gains: ContextRadialGainSpec = FIXED_CONTEXT_RADIAL_GAINS

    def __post_init__(self) -> None:
        if not math.isfinite(self.initial_logit_scale) or self.initial_logit_scale <= 0:
            raise ValueError("initial logit scale must be finite and positive")

    @property
    def kind(self) -> Literal["etf16_context32"]:
        return "etf16_context32"


@dataclass(frozen=True)
class Etf16NestedContextTokenCodecSpec:
    """Exact byte ETF plus separated sequence and nested-provenance phases."""

    source_path: Path = KNOWN_ETF_PATH
    initial_logit_scale: float = 8.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.initial_logit_scale) or self.initial_logit_scale <= 0:
            raise ValueError("initial logit scale must be finite and positive")

    @property
    def kind(self) -> Literal["etf16_nested_context"]:
        return "etf16_nested_context"


@dataclass(frozen=True)
class FixedMagnitudePower:
    value: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.value):
            raise ValueError("fixed magnitude power must be finite")


@dataclass(frozen=True)
class LearnedMagnitudePower:
    initial_value: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.initial_value):
            raise ValueError("initial learned magnitude power must be finite")


type MagnitudePowerSpec = FixedMagnitudePower | LearnedMagnitudePower
DEFAULT_MAGNITUDE_POWER_SPEC = LearnedMagnitudePower()


@dataclass(frozen=True)
class ProjectivePhaseMomentTokenCodecSpec:
    measure: PhaseMomentMeasureSpec = DEFAULT_PHASE_MOMENT_MEASURE_SPEC
    layout: PhaseLaneLayoutSpec = SEMANTIC_ONLY_PHASE_LAYOUT
    initial_affinity_scale: float = 48.0
    magnitude_power: MagnitudePowerSpec = DEFAULT_MAGNITUDE_POWER_SPEC

    def __post_init__(self) -> None:
        if not math.isfinite(self.initial_affinity_scale):
            raise ValueError("initial affinity scale must be finite")
        if self.initial_affinity_scale <= 0:
            raise ValueError("initial affinity scale must be positive")

    @property
    def kind(self) -> Literal["projective_phase_moments"]:
        return "projective_phase_moments"


type TokenCodecSpec = (
    RealTokenCodecSpec
    | PhaseMomentTokenCodecSpec
    | QuadrantBitTokenCodecSpec
    | Etf16Context32TokenCodecSpec
    | Etf16NestedContextTokenCodecSpec
    | ProjectivePhaseMomentTokenCodecSpec
)
REAL_TOKEN_CODEC_SPEC = RealTokenCodecSpec()


@dataclass(frozen=True)
class TensorBlockTransport:
    @property
    def kind(self) -> Literal["tensor"]:
        return "tensor"


@dataclass(frozen=True)
class NativePolarBlockTransport:
    @property
    def kind(self) -> Literal["native_polar"]:
        return "native_polar"


@dataclass(frozen=True)
class ParameterMatchedNativePolarBlockTransport:
    """Native polar blocks matching each real block, final state, and total budget."""

    @property
    def kind(self) -> Literal["native_polar_matched"]:
        return "native_polar_matched"


@dataclass(frozen=True)
class ZeroSignalMagnitudeTransport:
    @property
    def kind(self) -> Literal["zero_signal"]:
        return "zero_signal"


@dataclass(frozen=True)
class ObservedMagnitudeTransport:
    @property
    def kind(self) -> Literal["observed"]:
        return "observed"


type BlockTransportSpec = (
    TensorBlockTransport
    | NativePolarBlockTransport
    | ParameterMatchedNativePolarBlockTransport
    | ZeroSignalMagnitudeTransport
    | ObservedMagnitudeTransport
)
TENSOR_BLOCK_TRANSPORT = TensorBlockTransport()


def block_transport_from_cli(kind: BlockMagnitudeTransportKind) -> BlockTransportSpec:
    if kind == "tensor":
        return TensorBlockTransport()
    if kind == "native_polar":
        return NativePolarBlockTransport()
    if kind == "native_polar_matched":
        return ParameterMatchedNativePolarBlockTransport()
    if kind == "zero_signal":
        return ZeroSignalMagnitudeTransport()
    return ObservedMagnitudeTransport()


def block_transport_payload(spec: BlockTransportSpec) -> dict[str, object]:
    payload: dict[str, object] = {"kind": spec.kind}
    if isinstance(spec, ParameterMatchedNativePolarBlockTransport):
        payload.update(
            {
                "reference": "paired_real_tensor",
                "law": "exact_per_block_final_state_and_total_trainable_budget",
            }
        )
    return payload


def codec_spec_from_cli(
    kind: TokenEmbeddingKind,
    context_arm: ContextFactorArm | None,
    context_radial_gains: ContextRadialGainSpec,
    phase_lane_layout: PhaseLaneLayoutSpec,
    phase_initial_logit_scale: float,
    projective_initial_affinity_scale: float,
    projective_magnitude_power_mode: MagnitudePowerMode,
    projective_magnitude_power: float,
) -> TokenCodecSpec:
    if kind == "real":
        if not isinstance(context_radial_gains, FixedContextRadialGains):
            raise ValueError("context radial gains require an ETF/context codec")
        if not isinstance(phase_lane_layout, SemanticOnlyPhaseLayout):
            raise ValueError("positional phase layouts require a phase token codec")
        return RealTokenCodecSpec()
    if kind == "phase_moments":
        if not isinstance(context_radial_gains, FixedContextRadialGains):
            raise ValueError("context radial gains require an ETF/context codec")
        return PhaseMomentTokenCodecSpec(
            layout=phase_lane_layout,
            initial_logit_scale=phase_initial_logit_scale,
        )
    if kind == "quadrant_bits":
        if not isinstance(context_radial_gains, FixedContextRadialGains):
            raise ValueError("context radial gains require an ETF/context codec")
        return QuadrantBitTokenCodecSpec(
            layout=phase_lane_layout,
            initial_logit_scale=phase_initial_logit_scale,
        )
    if kind in {
        "etf16_context_control",
        "etf16_typed_context",
        "etf16_context32",
    }:
        if not isinstance(phase_lane_layout, SemanticOnlyPhaseLayout):
            raise ValueError("ETF/context codec owns its typed contextual lane plan")
        if kind == "etf16_context32" and context_arm is None:
            raise ValueError("etf16_context32 requires an explicit context arm")
        return Etf16Context32TokenCodecSpec(
            arm=(
                ZERO_CONTEXT_ARM
                if kind == "etf16_context_control"
                else (
                    FULL_CONTEXT_ARM
                    if kind == "etf16_typed_context"
                    else cast(ContextFactorArm, context_arm)
                )
            ),
            initial_logit_scale=phase_initial_logit_scale,
            radial_gains=context_radial_gains,
        )
    if kind == "etf16_nested_context":
        if context_arm is not None:
            raise ValueError("nested context owns its complete lane plan")
        if not isinstance(context_radial_gains, FixedContextRadialGains):
            raise ValueError("nested context does not use the obsolete gain screen")
        if not isinstance(phase_lane_layout, SemanticOnlyPhaseLayout):
            raise ValueError("nested context owns its phase lane layout")
        return Etf16NestedContextTokenCodecSpec(
            initial_logit_scale=phase_initial_logit_scale
        )
    if context_arm is not None:
        raise ValueError(f"{kind} does not accept a context-factor arm")
    if not isinstance(context_radial_gains, FixedContextRadialGains):
        raise TypeError("context radial gains require an ETF/context codec")
    magnitude_power: MagnitudePowerSpec
    if projective_magnitude_power_mode == "fixed":
        magnitude_power = FixedMagnitudePower(projective_magnitude_power)
    else:
        magnitude_power = LearnedMagnitudePower(projective_magnitude_power)
    return ProjectivePhaseMomentTokenCodecSpec(
        layout=phase_lane_layout,
        initial_affinity_scale=projective_initial_affinity_scale,
        magnitude_power=magnitude_power,
    )


def phase_measure_payload(spec: PhaseMomentMeasureSpec) -> dict[str, object]:
    return {
        "atoms": spec.atoms,
        "moments": spec.moments,
        "identity_modulus": spec.identity_modulus,
    }


def context_radial_gain_payload(
    spec: ContextRadialGainSpec,
) -> dict[str, object]:
    if isinstance(spec, FixedContextRadialGains):
        return {"kind": spec.kind, "factor_gains": (1.0,) * 4}
    return {
        "kind": spec.kind,
        "initial_factor_gains": (1.0,) * 4,
        "l2_coefficient": spec.l2_coefficient,
        "regularized_factors": spec.regularized_factors,
        "penalty": "coefficient_times_mean_squared_active_radial_gain",
        "optimizer_weight_decay": 0.0,
    }


def token_codec_payload(spec: TokenCodecSpec) -> dict[str, object]:
    if isinstance(spec, RealTokenCodecSpec):
        return {"kind": spec.kind}
    if isinstance(spec, PhaseMomentTokenCodecSpec):
        return {
            "kind": spec.kind,
            "measure": phase_measure_payload(spec.measure),
            "phase_lane_layout": phase_lane_layout_payload(spec.layout),
            "initial_logit_scale": spec.initial_logit_scale,
        }
    if isinstance(spec, QuadrantBitTokenCodecSpec):
        return {
            "kind": spec.kind,
            "phase_lane_layout": phase_lane_layout_payload(spec.layout),
            "base_byte_phases": (0.0, math.pi / 2.0),
            "initial_logit_scale": spec.initial_logit_scale,
        }
    if isinstance(spec, Etf16Context32TokenCodecSpec):
        return {
            "kind": spec.kind,
            "context_arm_id": spec.arm.arm_id,
            "context_factors": spec.arm.payload(),
            "context_factor_order": CONTEXT_FACTOR_ORDER,
            "off_semantics": "zero_phase_same_radius",
            "semantic_complex_lanes": 16,
            "context_complex_lanes": 32,
            "context_lane_plan": {
                "position_harmonics": 8,
                "line_harmonics": 4,
                "paragraph_harmonics": 4,
                "flags": PROSE_CONTEXT_FLAG_NAMES,
                "reserved_constant_lanes": 8,
            },
            "source_path": str(spec.source_path),
            "source_sha3_256": KNOWN_ETF_SHA3_256,
            "initial_logit_scale": spec.initial_logit_scale,
            "context_radial_gains": context_radial_gain_payload(spec.radial_gains),
        }
    if isinstance(spec, Etf16NestedContextTokenCodecSpec):
        return {
            "kind": spec.kind,
            "semantic_complex_lanes": 16,
            "context_complex_lanes": 32,
            "context_lane_plan": {
                "sequence_arrival": 8,
                "paragraph_crt": {
                    "lanes": 4,
                    "moduli": PARAGRAPH_CRT_MODULI,
                    "harmonics_per_modulus": 2,
                },
                "line_within_paragraph": {
                    "lanes": 4,
                    "modulus": LINE_LOCAL_MODULUS,
                },
                "flags": PROSE_CONTEXT_FLAG_NAMES,
                "byte_within_line": {
                    "lanes": 8,
                    "modulus": BYTE_LOCAL_MODULUS,
                },
            },
            "source_path": str(spec.source_path),
            "source_sha3_256": KNOWN_ETF_SHA3_256,
            "initial_logit_scale": spec.initial_logit_scale,
            "distinguished_reference": "all_zero_angles",
            "attention_relation_plan": {
                "sequence_moduli": PROSE_SEQUENCE_RELATION_MODULI,
                "provenance_moduli": PROSE_PROVENANCE_RELATION_MODULI,
                "harmonics_per_modulus": "experiment_config",
                "semantics": "typed_product_of_sequence_and_parent_scoped_source_displacements",
                "parent_scopes": {
                    "paragraph": "single_document_rows",
                    "line": "same_paragraph_only",
                    "byte": "same_line_only",
                },
                "invalid_child_rotary": "identity_with_explicit_validity_bit",
                "invalid_child_relation_feature": "zero_with_explicit_validity_bit",
            },
        }
    return {
        "kind": spec.kind,
        "measure": phase_measure_payload(spec.measure),
        "phase_lane_layout": phase_lane_layout_payload(spec.layout),
        "initial_affinity_scale": spec.initial_affinity_scale,
        "magnitude_power": (
            {"mode": "fixed", "value": spec.magnitude_power.value}
            if isinstance(spec.magnitude_power, FixedMagnitudePower)
            else {
                "mode": "learned",
                "initial_value": spec.magnitude_power.initial_value,
            }
        ),
    }


@dataclass(frozen=True)
class CliArgs:
    task: TaskKind
    study_stage: StudyStage | None
    models: tuple[ModelKind, ...] | None
    steps: int | None
    batch_size: int | None
    eval_batches: int | None
    seq_len: int
    learning_rate: float
    token_embedding: TokenEmbeddingKind
    context_arm_ids: tuple[str, ...] | None
    context_radial_gain_l2: tuple[float, ...] | None
    coordinate_forecast_modes: tuple[CoordinateForecastMode, ...] | None
    forecast_horizon: int
    coordinate_loss_weight: float
    phase_lane_layouts: tuple[PhaseLaneLayoutKind, ...]
    phase_initial_logit_scale: float
    projective_initial_affinity_scale: float
    projective_magnitude_power_mode: MagnitudePowerMode
    projective_magnitude_power: float
    block_magnitude_transports: tuple[BlockMagnitudeTransportKind, ...]
    root: str | None
    device: str
    self_test: bool
    status_jsonl: Path | None
    out: Path
    corpus: Path
    ledger: Path


def config_payload(config: ExperimentConfig) -> dict[str, object]:
    return {
        "moduli": config.moduli,
        "offsets": config.offsets,
        "harmonics": config.harmonics,
        "vocab": config.vocab,
        "memory": config.memory,
        "d_model": config.d_model,
        "heads": config.heads,
        "layers": config.layers,
        "ff_mult": config.ff_mult,
        "dropout": config.dropout,
        "nested_parent_masks": config.nested_parent_masks,
    }


def fresh_root() -> str:
    return secrets.token_hex(32)


def derive_seed(root_hex: str, domain: str) -> int:
    root = bytes.fromhex(root_hex)
    digest = hashlib.sha3_256(
        b"phase-coordinate-transformer/v1\0" + domain.encode("utf-8") + b"\0" + root
    ).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


def prose_seed_payload(
    root: str,
    token_codec_kind: TokenEmbeddingKind,
) -> dict[str, int]:
    domains = {
        "codec_initialization": f"prose-codec/{token_codec_kind}",
        "transformer_initialization": "prose-v13/transformer/shared",
        "training_stochasticity": "prose-v13/training-operators/shared",
        "training_schedule_order": "prose-v13/schedule/order",
        "training_boundary_offsets": "prose-v13/schedule/boundary-offsets",
    }
    if token_codec_kind == "etf16_nested_context":
        domains["coordinate_forecast_initialization"] = (
            "prose-v13/coordinate-forecast/shared"
        )
    return {name: derive_seed(root, domain) for name, domain in domains.items()}


def make_generator(device: torch.device, seed: int) -> torch.Generator:
    generator = torch.Generator(device=device.type)
    generator.manual_seed(seed)
    return generator


def offset_combinations(config: ExperimentConfig) -> tuple[Tensor, Tensor]:
    """Return train/test offset tuples with every marginal value in both arms."""
    axes = [torch.tensor(config.offsets, dtype=torch.long) for _ in config.moduli]
    combos = torch.cartesian_prod(*axes)
    # A compositional holdout: no individual factor value is held out.  Only
    # their joint residue class is.  The asymmetric weights prevent the split
    # from collapsing to a simple sum-of-offsets parity rule.
    weights = torch.tensor((1, 2, 3, 5)[: config.factors], dtype=torch.long)
    signature = ((combos + 2) * weights).sum(dim=-1)
    held_out = signature.remainder(5).eq(0)
    train, test = combos[~held_out], combos[held_out]
    for axis in range(config.factors):
        for value in config.offsets:
            if (
                not (train[:, axis] == value).any()
                or not (test[:, axis] == value).any()
            ):
                raise AssertionError("offset split lost a marginal factor value")
    return train, test


@dataclass
class Batch:
    value_ids: Tensor
    coords: Tensor
    query_offsets: Tensor
    target: Tensor


def sample_batch(
    config: ExperimentConfig,
    combinations: Tensor,
    batch_size: int,
    device: torch.device,
    generator: torch.Generator,
) -> Batch:
    factors = config.factors
    moduli = torch.tensor(config.moduli, device=device)
    combo_ids = torch.randint(
        combinations.shape[0], (batch_size,), generator=generator, device=device
    )
    offsets = combinations.to(device)[combo_ids]
    anchor = torch.stack(
        [
            torch.randint(m, (batch_size,), generator=generator, device=device)
            for m in config.moduli
        ],
        dim=-1,
    )
    target_coord = (anchor + offsets).remainder(moduli)

    coords = torch.stack(
        [
            torch.randint(
                m,
                (batch_size, config.memory),
                generator=generator,
                device=device,
            )
            for m in config.moduli
        ],
        dim=-1,
    )
    target_slot = torch.randint(
        config.memory, (batch_size,), generator=generator, device=device
    )
    rows = torch.arange(batch_size, device=device)

    # Remove accidental duplicate target coordinates before inserting the one
    # authoritative record.  Perturbing factor zero is exact in its cyclic group.
    duplicate = coords.eq(target_coord[:, None, :]).all(dim=-1)
    coords[:, :, 0] = torch.where(
        duplicate,
        (coords[:, :, 0] + 1).remainder(config.moduli[0]),
        coords[:, :, 0],
    )
    coords[rows, target_slot] = target_coord

    values = torch.randint(
        config.vocab,
        (batch_size, config.memory),
        generator=generator,
        device=device,
    )
    target = values[rows, target_slot]
    query_marker = torch.full(
        (batch_size, 1), config.vocab, dtype=torch.long, device=device
    )
    value_ids = torch.cat((values, query_marker), dim=1)
    coords = torch.cat((coords, anchor[:, None, :]), dim=1)
    if coords.shape != (batch_size, config.memory + 1, factors):
        raise AssertionError(coords.shape)
    return Batch(value_ids, coords, offsets.remainder(moduli), target)


class RelationFeatures(nn.Module):
    """Typed relative-coordinate features for one experiment arm."""

    def __init__(self, config: ExperimentConfig, kind: RelationKind, seed: int) -> None:
        super().__init__()
        self.config = config
        self.kind = kind
        width_per_factor = 2 * config.harmonics
        if kind == "learned_relative":
            self.tables = nn.ModuleList(
                [nn.Embedding(modulus, width_per_factor) for modulus in config.moduli]
            )
            for table in self.tables:
                if not isinstance(table, nn.Embedding):
                    raise TypeError(f"expected Embedding, got {type(table)!r}")
                nn.init.normal_(
                    table.weight,
                    std=1.0 / math.sqrt(width_per_factor),
                )
        else:
            self.tables = nn.ModuleList()

        if kind == "random_rotate":
            generator = torch.Generator().manual_seed(seed)
            for factor, modulus in enumerate(config.moduli):
                angle = TAU * torch.rand(modulus, config.harmonics, generator=generator)
                self.register_buffer(
                    f"random_phase_{factor}", torch.polar(torch.ones_like(angle), angle)
                )

    @property
    def width(self) -> int:
        return self.config.relation_width

    def _phase_code(self, coords: Tensor) -> Tensor:
        pieces: list[Tensor] = []
        harmonic = torch.arange(
            1, self.config.harmonics + 1, device=coords.device, dtype=torch.float32
        )
        for factor, modulus in enumerate(self.config.moduli):
            if self.kind == "random_rotate":
                table = cast(Tensor, getattr(self, f"random_phase_{factor}"))
                pieces.append(table[coords[..., factor]])
            else:
                theta = TAU * coords[..., factor].float()[..., None] / modulus
                pieces.append(
                    torch.polar(torch.ones_like(theta * harmonic), theta * harmonic)
                )
        return torch.cat(pieces, dim=-1)

    def _values_and_parent_masks(
        self, coords: Tensor | AttentionCoordinates
    ) -> tuple[Tensor, tuple[Tensor, Tensor] | None]:
        if isinstance(coords, AttentionCoordinates):
            if not self.config.nested_parent_masks:
                raise TypeError("typed hierarchy requires nested parent masks")
            return coords.coordinate_tensor(), coords.pairwise_parent_masks()
        if self.config.nested_parent_masks:
            raise TypeError("nested relation features require AttentionCoordinates")
        return coords, None

    def _mask_parent_local_characters(
        self,
        relative: Tensor,
        parent_masks: tuple[Tensor, Tensor] | None,
        invalid_value: complex,
    ) -> Tensor:
        if parent_masks is None:
            return relative
        if self.config.moduli != PROSE_ATTENTION_RELATION_MODULI:
            raise ValueError("nested parent masks require the declared factor order")
        same_paragraph, same_line = parent_masks
        line_factor = len(PROSE_SEQUENCE_RELATION_MODULI) + len(PARAGRAPH_CRT_MODULI)
        line_start = line_factor * self.config.harmonics
        line_stop = line_start + self.config.harmonics
        byte_start = line_stop
        byte_stop = byte_start + self.config.harmonics
        masked = relative.clone()
        invalid = torch.as_tensor(
            invalid_value, device=relative.device, dtype=relative.dtype
        )
        masked[..., line_start:line_stop] = torch.where(
            same_paragraph[..., None],
            relative[..., line_start:line_stop],
            invalid,
        )
        masked[..., byte_start:byte_stop] = torch.where(
            same_line[..., None],
            relative[..., byte_start:byte_stop],
            invalid,
        )
        return masked

    def pairwise_rotary_phase(self, coords: Tensor | AttentionCoordinates) -> Tensor:
        if self.kind not in {"phase", "random_rotate"}:
            raise TypeError(f"{self.kind} has no unitary rotary phase")
        values, parent_masks = self._values_and_parent_masks(coords)
        code = self._phase_code(values)
        relative = code[:, None, :, :] * code[:, :, None, :].conj()
        return self._mask_parent_local_characters(relative, parent_masks, 1.0 + 0.0j)

    def absolute_phase_code(self, coords: Tensor) -> Tensor:
        if self.kind not in {"phase", "random_rotate"}:
            raise TypeError(f"{self.kind} has no unitary absolute phase code")
        return self._phase_code(coords)

    def forward(self, coords: Tensor | AttentionCoordinates) -> Tensor:
        # Output [B, query_position, key_position, relation_width].
        values, parent_masks = self._values_and_parent_masks(coords)
        if self.kind == "none":
            shape = (*values.shape[:2], values.shape[1], self.width)
            return torch.zeros(shape, device=values.device, dtype=torch.float32)
        if self.kind == "learned_relative":
            pieces: list[Tensor] = []
            for factor, modulus in enumerate(self.config.moduli):
                delta = (
                    values[:, None, :, factor] - values[:, :, None, factor]
                ).remainder(modulus)
                table = self.tables[factor]
                if not isinstance(table, nn.Embedding):
                    raise TypeError(f"expected Embedding, got {type(table)!r}")
                piece = table(delta)
                if parent_masks is not None:
                    same_paragraph, same_line = parent_masks
                    if factor == 6:
                        piece = torch.where(
                            same_paragraph[..., None], piece, torch.zeros_like(piece)
                        )
                    elif factor == 7:
                        piece = torch.where(
                            same_line[..., None], piece, torch.zeros_like(piece)
                        )
                pieces.append(piece)
            features = torch.cat(pieces, dim=-1)
        else:
            code = self._phase_code(values)
            relative = code[:, None, :, :] * code[:, :, None, :].conj()
            relative = self._mask_parent_local_characters(
                relative, parent_masks, 0.0 + 0.0j
            )
            features = complex_to_paired_real(relative)

        if parent_masks is None:
            return features
        same_paragraph, same_line = parent_masks
        validity = torch.stack((same_paragraph, same_line), dim=-1).to(features.dtype)
        return torch.cat((features, validity), dim=-1)


class CoordinateModulatedAttention(nn.Module):
    rotary_character_indices: Tensor | None

    def __init__(
        self,
        config: ExperimentConfig,
        relation: RelationFeatures,
        rotate_values: bool,
        causal: bool = False,
    ):
        super().__init__()
        if config.d_model % config.heads:
            raise ValueError("d_model must be divisible by heads")
        self.config = config
        self.relation = relation
        self.rotate_values = rotate_values
        self.causal = causal
        self.head_dim = config.d_model // config.heads
        if self.head_dim % 2:
            raise ValueError("head dimension must be even for complex value transport")
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.out = nn.Linear(config.d_model, config.d_model, bias=False)
        self.query_relation = nn.Linear(
            config.d_model, config.heads * relation.width, bias=False
        )
        self.relation_scale = nn.Parameter(torch.full((config.heads,), 0.25))
        if rotate_values:
            complex_dim = self.head_dim // 2
            character_count = config.factors * config.harmonics
            if config.heads * complex_dim < character_count:
                raise ValueError(
                    "full-coordinate rotary requires enough multi-head complex lanes"
                )
            rotary_indices = torch.arange(complex_dim)[None, :] * 2
            rotary_indices = (
                rotary_indices + torch.arange(config.heads)[:, None].remainder(2)
            ).remainder(character_count)
            if len({int(index) for index in rotary_indices.flatten()}) != (
                character_count
            ):
                raise ValueError("full-coordinate rotary omitted a phase character")
            self.register_buffer("rotary_character_indices", rotary_indices)
            self.rotation_basis = nn.Parameter(
                torch.randn(config.heads, relation.width, complex_dim, 2)
                / math.sqrt(relation.width)
            )
            self.rotation_mix = nn.Parameter(torch.full((config.heads,), -1.5))
        else:
            self.register_buffer("rotary_character_indices", None)
            self.register_parameter("rotation_basis", None)
            self.register_parameter("rotation_mix", None)

    def forward(self, x: Tensor, coords: Tensor | AttentionCoordinates) -> Tensor:
        batch, tokens, _ = x.shape
        heads, head_dim = self.config.heads, self.head_dim
        qkv = self.qkv(x).reshape(batch, tokens, 3, heads, head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = (z.transpose(1, 2) for z in (q, k, v))
        if self.rotate_values:
            indices = self.rotary_character_indices
            if indices is None:
                raise AssertionError("coordinate rotary lacks its character schedule")
            pairwise_phase = self.relation.pairwise_rotary_phase(coords).conj()
            expanded_phase = pairwise_phase[:, :, :, None, :].expand(
                -1, -1, -1, heads, -1
            )
            gather_indices = indices[None, None, None, :, :].expand(
                batch, tokens, tokens, -1, -1
            )
            rotary = expanded_phase.gather(-1, gather_indices).permute(0, 3, 1, 2, 4)
            q_complex = paired_real_to_complex(q)
            k_complex = paired_real_to_complex(k)
            pair_content = (
                q_complex[:, :, :, None, :] * k_complex[:, :, None, :, :].conj()
            )
            score = (pair_content * rotary).sum(dim=-1).real / math.sqrt(head_dim)
        else:
            score = torch.einsum("bhid,bhjd->bhij", q, k) / math.sqrt(head_dim)

        relative = self.relation(coords)
        selector = self.query_relation(x).reshape(
            batch, tokens, heads, self.relation.width
        )
        coord_score = torch.einsum("bihr,bijr->bhij", selector, relative)
        coord_score = coord_score / math.sqrt(self.relation.width)
        score = score + self.relation_scale[None, :, None, None] * coord_score

        if self.causal:
            forbidden = torch.triu(
                torch.ones(tokens, tokens, device=x.device, dtype=torch.bool),
                diagonal=1,
            )
        else:
            # Do not let a token solve retrieval by attending to itself.  This
            # is especially important for the final query marker.
            forbidden = torch.eye(tokens, device=x.device, dtype=torch.bool)
        score = score.masked_fill(forbidden[None, None, :, :], float("-inf"))
        attention = torch.softmax(score, dim=-1)

        if self.rotate_values:
            raw = torch.einsum("bijr,hrpc->bhijpc", relative, self.rotation_basis)
            rotation = bounded_unitary_turn(raw)
            v_complex = paired_real_to_complex(v)
            transported = rotation * v_complex[:, :, None, :, :]
            rotated = torch.einsum(
                "bhij,bhijp->bhip", attention.to(transported.dtype), transported
            )
            rotated_real = complex_to_paired_real(rotated)
            ordinary = torch.einsum("bhij,bhjd->bhid", attention, v)
            mix = torch.sigmoid(self.rotation_mix)[None, :, None, None]
            y = ordinary * (1.0 - mix) + rotated_real * mix
        else:
            y = torch.einsum("bhij,bhjd->bhid", attention, v)
        y = y.transpose(1, 2).reshape(batch, tokens, self.config.d_model)
        return self.out(y)


class PhaseCoupling(nn.Module):
    """Gauge-equivariant nonlinear phase interaction with exact radius retention.

    A bias-free complex-linear field transforms covariantly under a shared phase
    rotation.  ``imag(conj(unit(z)) * field)`` is therefore gauge-invariant and
    can drive a bounded learned rotation of each complex latent coordinate.
    """

    def __init__(self, d_model: int):
        super().__init__()
        if d_model % 2:
            raise ValueError("phase coupling requires an even model width")
        width = d_model // 2
        self.weight_re = nn.Parameter(torch.empty(width, width))
        self.weight_im = nn.Parameter(torch.empty(width, width))
        self.reset_parameters()
        self.log_strength = nn.Parameter(torch.full((width,), -1.5))
        self.max_turn = nn.Parameter(torch.full((width,), 0.25))

    def reset_parameters(self) -> None:
        width = self.weight_re.shape[0]
        nn.init.orthogonal_(self.weight_re)
        nn.init.normal_(self.weight_im, std=1.0 / math.sqrt(width))

    def forward(self, x: Tensor) -> Tensor:
        z = paired_real_to_complex(x)
        magnitude = z.abs()
        unit = z / magnitude.clamp_min(1e-6)
        field = torch.complex(
            unit.real @ self.weight_re.T - unit.imag @ self.weight_im.T,
            unit.real @ self.weight_im.T + unit.imag @ self.weight_re.T,
        )
        torque = (unit.conj() * field).imag
        delta = (
            math.pi
            * torch.tanh(self.max_turn)
            * torch.sigmoid(self.log_strength)
            * torch.tanh(torque)
        )
        rotated = z * torch.polar(torch.ones_like(delta), delta)
        return complex_to_paired_real(rotated)


class MagnitudeConditionedResidualScale(nn.Module):
    """Two identity-initialized residual scales conditioned on one scalar."""

    weight: nn.Parameter
    bias: nn.Parameter

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(2))
        self.bias = nn.Parameter(torch.zeros(2))

    def forward(self, log_rms_magnitude: Tensor, observe: bool) -> Tensor:
        if log_rms_magnitude.shape[-1] != 1:
            raise ValueError("residual scale requires one magnitude per token")
        signal = log_rms_magnitude if observe else torch.zeros_like(log_rms_magnitude)
        return 2.0 * torch.sigmoid(signal * self.weight + self.bias)

    def diagnostics(self) -> dict[str, list[float]]:
        return {
            "weight": [float(value) for value in self.weight.detach().cpu()],
            "bias": [float(value) for value in self.bias.detach().cpu()],
        }


@dataclass(frozen=True)
class PolarBlockTrace:
    input_log_rms: Tensor
    attention_residual_scale: Tensor
    post_attention_log_rms: Tensor
    feed_forward_residual_scale: Tensor
    output_log_rms: Tensor

    def payload(self) -> dict[str, object]:
        return {
            "input_log_rms": TensorDistribution.from_tensor(
                self.input_log_rms
            ).payload(),
            "attention_residual_scale": TensorDistribution.from_tensor(
                self.attention_residual_scale
            ).payload(),
            "post_attention_log_rms": TensorDistribution.from_tensor(
                self.post_attention_log_rms
            ).payload(),
            "feed_forward_residual_scale": TensorDistribution.from_tensor(
                self.feed_forward_residual_scale
            ).payload(),
            "output_log_rms": TensorDistribution.from_tensor(
                self.output_log_rms
            ).payload(),
        }


class Block(nn.Module):
    def __init__(
        self,
        config: ExperimentConfig,
        relation: RelationFeatures,
        rotate_values: bool,
        causal: bool = False,
        nonlinear_phase: bool = False,
        magnitude_conditioned_residuals: bool = False,
    ):
        super().__init__()
        self.norm1 = nn.RMSNorm(config.d_model)
        self.phase_coupling = PhaseCoupling(config.d_model) if nonlinear_phase else None
        self.attention = CoordinateModulatedAttention(
            config, relation, rotate_values, causal=causal
        )
        self.norm2 = nn.RMSNorm(config.d_model)
        hidden = config.ff_mult * config.d_model
        self.ff = nn.Sequential(
            nn.Linear(config.d_model, 2 * hidden),
            nn.SiLU(),
            nn.Linear(2 * hidden, config.d_model),
        )
        self.residual_scale = (
            MagnitudeConditionedResidualScale()
            if magnitude_conditioned_residuals
            else None
        )

    def forward(self, x: Tensor, coords: Tensor | AttentionCoordinates) -> Tensor:
        if self.phase_coupling is not None:
            x = self.phase_coupling(x)
        x = x + self.attention(self.norm1(x), coords)
        return x + self.ff(self.norm2(x))

    def forward_polar(
        self,
        state: PolarHiddenState,
        coords: Tensor | AttentionCoordinates,
        observe_magnitude: bool,
    ) -> PolarHiddenState:
        output, _ = self.forward_polar_with_trace(state, coords, observe_magnitude)
        return output

    def forward_polar_with_trace(
        self,
        state: PolarHiddenState,
        coords: Tensor | AttentionCoordinates,
        observe_magnitude: bool,
    ) -> tuple[PolarHiddenState, PolarBlockTrace]:
        if self.residual_scale is None:
            raise RuntimeError("polar block requires magnitude-conditioned residuals")
        x = state.to_paired_real()
        if self.phase_coupling is not None:
            x = self.phase_coupling(x)
        attention_scales = self.residual_scale(
            state.log_rms_magnitude, observe=observe_magnitude
        )
        x = x + attention_scales[..., 0:1] * self.attention(self.norm1(x), coords)
        attention_state = PolarHiddenState.from_paired_real(x)
        feed_forward_scales = self.residual_scale(
            attention_state.log_rms_magnitude, observe=observe_magnitude
        )
        x = x + feed_forward_scales[..., 1:2] * self.ff(self.norm2(x))
        output_state = PolarHiddenState.from_paired_real(x)
        trace = PolarBlockTrace(
            state.log_rms_magnitude,
            attention_scales[..., 0:1],
            attention_state.log_rms_magnitude,
            feed_forward_scales[..., 1:2],
            output_state.log_rms_magnitude,
        )
        return output_state, trace


class CoordinateTransformer(nn.Module):
    def __init__(self, config: ExperimentConfig, kind: ModelKind, seed: int) -> None:
        super().__init__()
        if kind not in MODEL_KINDS:
            raise ValueError(kind)
        relation_kind = relation_kind_for(kind)
        self.config = config
        self.kind = kind
        self.relation = RelationFeatures(config, relation_kind, seed)
        self.value_embedding = nn.Embedding(config.vocab + 1, config.d_model)
        self.type_embedding = nn.Embedding(2, config.d_model)
        self.offset_embeddings = nn.ModuleList(
            [nn.Embedding(modulus, config.d_model) for modulus in config.moduli]
        )
        rotate = kind in {"phase_rotate", "phase_coupled_rotate", "random_rotate"}
        nonlinear_phase = kind in {"phase_coupled", "phase_coupled_rotate"}
        self.blocks = nn.ModuleList(
            [
                Block(
                    config,
                    self.relation,
                    rotate,
                    nonlinear_phase=nonlinear_phase,
                )
                for _ in range(config.layers)
            ]
        )
        self.norm = nn.RMSNorm(config.d_model)
        self.head = nn.Linear(config.d_model, config.vocab, bias=False)
        self.apply(initialize_projection)

    def forward(self, batch: Batch) -> Tensor:
        token_types = torch.zeros_like(batch.value_ids)
        token_types[:, -1] = 1
        x = self.value_embedding(batch.value_ids) + self.type_embedding(token_types)
        query_instruction = sum(
            table(batch.query_offsets[:, factor])
            for factor, table in enumerate(self.offset_embeddings)
        )
        x = x.clone()
        x[:, -1] = x[:, -1] + query_instruction
        for block in self.blocks:
            x = block(x, batch.coords)
        return self.head(self.norm(x[:, -1]))


@dataclass(frozen=True, slots=True)
class SourceProvenance:
    """Parent-local source hierarchy; document identity stays categorical."""

    values: Tensor

    def __post_init__(self) -> None:
        if self.values.ndim < 1 or self.values.shape[-1] != 3:
            raise ValueError("source provenance requires (..., 3) hierarchy values")
        if bool(self.values.lt(0).any()):
            raise ValueError("source provenance ordinals must be nonnegative")

    @property
    def paragraph(self) -> Tensor:
        return self.values[..., 0]

    @property
    def line_within_paragraph(self) -> Tensor:
        return self.values[..., 1]

    @property
    def byte_within_line(self) -> Tensor:
        return self.values[..., 2]


def hierarchical_path_exact_masks(
    predicted: SourceProvenance, target: SourceProvenance
) -> tuple[Tensor, Tensor, Tensor]:
    """Exactness for paragraph, paragraph/line, and full provenance paths."""
    if predicted.values.shape != target.values.shape:
        raise ValueError("predicted/target provenance shape mismatch")
    paragraph_exact = predicted.paragraph.eq(target.paragraph)
    line_exact = paragraph_exact & predicted.line_within_paragraph.eq(
        target.line_within_paragraph
    )
    byte_exact = line_exact & predicted.byte_within_line.eq(target.byte_within_line)
    return paragraph_exact, line_exact, byte_exact


def hierarchical_innovation_masks(
    source: SourceProvenance,
    candidate: SourceProvenance,
    horizon: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Deviation from the same-parent, no-boundary H-step continuation."""
    if horizon <= 0:
        raise ValueError("innovation horizon must be positive")
    if source.values.shape != candidate.values.shape:
        raise ValueError("source/candidate provenance shape mismatch")
    paragraph_innovation = candidate.paragraph.ne(source.paragraph)
    line_innovation = paragraph_innovation | candidate.line_within_paragraph.ne(
        source.line_within_paragraph
    )
    byte_innovation = line_innovation | candidate.byte_within_line.ne(
        source.byte_within_line + horizon
    )
    return paragraph_innovation, line_innovation, byte_innovation


@dataclass(frozen=True, slots=True)
class SequenceArrival:
    """Runtime sequence position, explicitly not source provenance."""

    ordinal: Tensor
    relation_coordinates: Tensor

    def __post_init__(self) -> None:
        if self.relation_coordinates.shape[:-1] != self.ordinal.shape:
            raise ValueError("sequence ordinal/relation-coordinate shape mismatch")
        if self.relation_coordinates.shape[-1] != len(PROSE_SEQUENCE_RELATION_MODULI):
            raise ValueError("sequence arrival has the wrong relation arity")
        if bool(self.ordinal.lt(0).any()):
            raise ValueError("sequence arrival ordinals must be nonnegative")


@dataclass(frozen=True, slots=True)
class AttentionCoordinates:
    """Typed product; separation without withholding honest coordinate state."""

    sequence: SequenceArrival
    provenance: SourceProvenance

    def __post_init__(self) -> None:
        # The annotations reject swapped coordinates statically; retain a
        # runtime boundary for callers arriving through ``Any``/deserialization.
        if not isinstance(cast(object, self.sequence), SequenceArrival):
            raise TypeError("attention sequence must be SequenceArrival")
        if not isinstance(cast(object, self.provenance), SourceProvenance):
            raise TypeError("attention provenance must be SourceProvenance")
        if self.sequence.ordinal.shape != self.provenance.values.shape[:-1]:
            raise ValueError("sequence/provenance attention shape mismatch")
        if self.sequence.ordinal.ndim != 2:
            raise ValueError("attention coordinates require batched token sequences")

    def coordinate_tensor(self) -> Tensor:
        provenance_coordinates = torch.stack(
            (
                self.provenance.paragraph.remainder(PARAGRAPH_CRT_MODULI[0]),
                self.provenance.paragraph.remainder(PARAGRAPH_CRT_MODULI[1]),
                self.provenance.line_within_paragraph.remainder(LINE_LOCAL_MODULUS),
                self.provenance.byte_within_line.remainder(BYTE_LOCAL_MODULUS),
            ),
            dim=-1,
        )
        return torch.cat(
            (self.sequence.relation_coordinates, provenance_coordinates), dim=-1
        )

    def pairwise_parent_masks(self) -> tuple[Tensor, Tensor]:
        paragraph = self.provenance.paragraph
        line = self.provenance.line_within_paragraph
        same_paragraph = paragraph[:, :, None].eq(paragraph[:, None, :])
        same_line = same_paragraph & line[:, :, None].eq(line[:, None, :])
        return same_paragraph, same_line


@dataclass(frozen=True)
class ProseDocument:
    document_id: str
    tokens: Tensor
    coords: Tensor
    flags: Tensor
    provenance: SourceProvenance


@dataclass(frozen=True, slots=True)
class FileBinding:
    path: str
    sha3_256: str

    def payload(self) -> dict[str, str]:
        return {"path": self.path, "sha3_256": self.sha3_256}


def verified_coordinate_contract_payload() -> dict[str, object]:
    project_root = Path(__file__).resolve().parents[3]
    contract_path = project_root / COORDINATE_CONTRACT_PATH
    actual_sha3_256 = hashlib.sha3_256(contract_path.read_bytes()).hexdigest()
    if actual_sha3_256 != COORDINATE_CONTRACT_SHA3_256:
        raise ValueError(
            "coordinate contract hash mismatch: "
            f"{actual_sha3_256} != {COORDINATE_CONTRACT_SHA3_256}"
        )
    return {
        "version": COORDINATE_CONTRACT_VERSION,
        "path": COORDINATE_CONTRACT_PATH,
        "sha3_256": actual_sha3_256,
    }


@dataclass(frozen=True, slots=True)
class SplitDocumentIds:
    train: tuple[str, ...]
    validation: tuple[str, ...]
    test: tuple[str, ...]

    def payload(self) -> dict[str, tuple[str, ...]]:
        return {
            "train": self.train,
            "validation": self.validation,
            "test": self.test,
        }


@dataclass(frozen=True, slots=True)
class ProseCorpus:
    train: tuple[ProseDocument, ...]
    validation: tuple[ProseDocument, ...]
    test: tuple[ProseDocument, ...] | None
    corpus_binding: FileBinding
    ledger_binding: FileBinding
    split_document_ids: SplitDocumentIds


@dataclass(frozen=True, slots=True)
class ProvenanceInnovationAudit:
    horizon: int
    comparisons: int
    paragraph_innovations: int
    line_path_innovations: int
    byte_path_innovations: int

    def payload(self) -> dict[str, int | float]:
        denominator = float(self.comparisons)
        return {
            "horizon": self.horizon,
            "comparisons": self.comparisons,
            "paragraph_innovations": self.paragraph_innovations,
            "line_path_innovations": self.line_path_innovations,
            "byte_path_innovations": self.byte_path_innovations,
            "paragraph_innovation_rate": self.paragraph_innovations / denominator,
            "line_path_innovation_rate": self.line_path_innovations / denominator,
            "byte_path_innovation_rate": self.byte_path_innovations / denominator,
        }


def audit_provenance_innovation(
    documents: Sequence[ProseDocument], horizon: int
) -> ProvenanceInnovationAudit:
    if horizon <= 0:
        raise ValueError("innovation horizon must be positive")
    comparisons = 0
    paragraph_innovations = 0
    line_path_innovations = 0
    byte_path_innovations = 0
    for document in documents:
        if document.tokens.numel() <= horizon:
            continue
        source = SourceProvenance(document.provenance.values[:-horizon])
        target = SourceProvenance(document.provenance.values[horizon:])
        paragraph_mask, line_mask, byte_mask = hierarchical_innovation_masks(
            source, target, horizon
        )
        comparisons += source.paragraph.numel()
        paragraph_innovations += int(paragraph_mask.sum())
        line_path_innovations += int(line_mask.sum())
        byte_path_innovations += int(byte_mask.sum())
    if comparisons == 0:
        raise ValueError("no documents support the requested innovation horizon")
    return ProvenanceInnovationAudit(
        horizon,
        comparisons,
        paragraph_innovations,
        line_path_innovations,
        byte_path_innovations,
    )


@dataclass
class ProseBatch:
    tokens: Tensor
    targets: Tensor
    coords: Tensor
    flags: Tensor
    score_mask: Tensor
    source_provenance: SourceProvenance | None = None
    forecast_target_provenance: SourceProvenance | None = None
    sequence_arrival: SequenceArrival | None = None


def prose_batch_score_mask(batch: ProseBatch) -> Tensor:
    mask = batch.score_mask
    if mask.shape != batch.targets.shape or mask.dtype != torch.bool:
        raise ValueError("prose score mask must be boolean and target-shaped")
    if not bool(mask.any()):
        raise ValueError("prose score mask must select at least one token")
    return mask


def masked_token_mean(values: Tensor, mask: Tensor) -> Tensor:
    if values.shape != mask.shape:
        raise ValueError("masked token values and mask must have equal shapes")
    selected = values.masked_select(mask)
    if selected.numel() == 0:
        raise ValueError("masked token mean requires at least one value")
    return selected.mean()


def prose_byte_nll(logits: Tensor, batch: ProseBatch) -> Tensor:
    losses = F.cross_entropy(
        logits.flatten(0, 1), batch.targets.flatten(), reduction="none"
    ).reshape_as(batch.targets)
    return masked_token_mean(losses, prose_batch_score_mask(batch))


@dataclass(frozen=True)
class TokenEncodingInput:
    byte_ids: Tensor
    coordinates: Tensor
    flags: Tensor
    provenance: SourceProvenance | None = None
    sequence_arrival: SequenceArrival | None = None

    def __post_init__(self) -> None:
        if self.coordinates.shape[:-1] != self.byte_ids.shape:
            raise ValueError(
                "token/coordinate shape mismatch: "
                f"{self.byte_ids.shape} != {self.coordinates.shape[:-1]}"
            )
        expected_flag_shape = (*self.byte_ids.shape, len(PROSE_CONTEXT_FLAG_NAMES))
        if self.flags.shape != expected_flag_shape:
            raise ValueError(
                f"token/flag shape mismatch: {self.flags.shape} != "
                f"{expected_flag_shape}"
            )
        if (
            self.provenance is not None
            and self.provenance.values.shape[:-1] != self.byte_ids.shape
        ):
            raise ValueError("token/provenance shape mismatch")
        if (
            self.sequence_arrival is not None
            and self.sequence_arrival.ordinal.shape != self.byte_ids.shape
        ):
            raise ValueError("token/sequence-arrival shape mismatch")


@dataclass(frozen=True)
class ProseEvaluation:
    nats_per_byte: float
    byte_accuracy: float
    batch_nats_per_byte: tuple[float, ...]
    batch_scored_tokens: tuple[int, ...]

    @property
    def bits_per_byte(self) -> float:
        return self.nats_per_byte / math.log(2.0)

    def payload(self) -> dict[str, object]:
        return {
            "nats_per_byte": self.nats_per_byte,
            "bits_per_byte": self.bits_per_byte,
            "byte_accuracy": self.byte_accuracy,
            "batch_nats_per_byte": self.batch_nats_per_byte,
            "batch_scored_tokens": self.batch_scored_tokens,
            "batch_bits_per_byte": tuple(
                value / math.log(2.0) for value in self.batch_nats_per_byte
            ),
        }


@dataclass(frozen=True)
class ProvenanceAxisEvaluation:
    identity_scope: str
    nats: float
    exact_accuracy: float
    innovation_rate: float
    predicted_innovation_rate: float
    innovation_exact_accuracy: float | None
    continuation_exact_accuracy: float | None
    innovation_detection_precision: float | None
    innovation_detection_recall: float | None

    def payload(self) -> dict[str, object]:
        return {
            "identity_scope": self.identity_scope,
            "nats": self.nats,
            "bits": self.nats / math.log(2.0),
            "exact_accuracy": self.exact_accuracy,
            "innovation_rate": self.innovation_rate,
            "no_boundary_baseline_accuracy": 1.0 - self.innovation_rate,
            "predicted_innovation_rate": self.predicted_innovation_rate,
            "innovation_exact_accuracy": self.innovation_exact_accuracy,
            "continuation_exact_accuracy": self.continuation_exact_accuracy,
            "innovation_detection_precision": self.innovation_detection_precision,
            "innovation_detection_recall": self.innovation_detection_recall,
        }


@dataclass(frozen=True)
class ProvenanceForecastEvaluation:
    total_nats: float
    paragraph: ProvenanceAxisEvaluation
    line: ProvenanceAxisEvaluation
    byte: ProvenanceAxisEvaluation
    mean_posterior_entropy: float
    mean_emitted_lane_radius: float

    def payload(self) -> dict[str, object]:
        return {
            "total_nats": self.total_nats,
            "total_bits": self.total_nats / math.log(2.0),
            "paragraph_nats": self.paragraph.nats,
            "line_nats": self.line.nats,
            "byte_nats": self.byte.nats,
            "paragraph_exact_accuracy": self.paragraph.exact_accuracy,
            "line_accuracy": self.line.exact_accuracy,
            "byte_accuracy": self.byte.exact_accuracy,
            "paragraph_innovation_rate": self.paragraph.innovation_rate,
            "line_innovation_rate": self.line.innovation_rate,
            "byte_innovation_rate": self.byte.innovation_rate,
            "paragraph_no_boundary_baseline_accuracy": (
                1.0 - self.paragraph.innovation_rate
            ),
            "line_no_boundary_baseline_accuracy": 1.0 - self.line.innovation_rate,
            "byte_no_boundary_baseline_accuracy": 1.0 - self.byte.innovation_rate,
            "coordinate_axes": {
                "paragraph": self.paragraph.payload(),
                "line": self.line.payload(),
                "byte": self.byte.payload(),
            },
            "mean_posterior_entropy": self.mean_posterior_entropy,
            "mean_emitted_lane_radius": self.mean_emitted_lane_radius,
        }


@dataclass(frozen=True)
class ProsePanelEvaluation:
    byte: ProseEvaluation
    coordinate_forecast: ProvenanceForecastEvaluation | None


def prose_context_flags(tokens: Tensor) -> Tensor:
    """Derive honest token-local structure flags without target lookahead."""
    if tokens.ndim != 1:
        raise ValueError("prose flag extraction requires one document byte stream")
    previous = torch.cat((torch.zeros_like(tokens[:1]), tokens[:-1]))
    previous_previous = torch.cat((torch.zeros_like(tokens[:2]), tokens[:-2]))
    position = torch.arange(tokens.numel(), device=tokens.device)
    document_start = position.eq(0)
    line_start = document_start | previous.eq(10)
    paragraph_start = document_start | (line_start & previous_previous.eq(10))
    ascii_lower = tokens.ge(ord("a")) & tokens.le(ord("z"))
    ascii_upper = tokens.ge(ord("A")) & tokens.le(ord("Z"))
    ascii_digit = tokens.ge(ord("0")) & tokens.le(ord("9"))
    word_character = ascii_lower | ascii_upper | ascii_digit | tokens.eq(ord("_"))
    previous_lower = previous.ge(ord("a")) & previous.le(ord("z"))
    previous_upper = previous.ge(ord("A")) & previous.le(ord("Z"))
    previous_digit = previous.ge(ord("0")) & previous.le(ord("9"))
    previous_word = (
        previous_lower | previous_upper | previous_digit | previous.eq(ord("_"))
    )
    word_start = word_character & ~previous_word
    after_sentence_terminal = (
        previous.eq(ord(".")) | previous.eq(ord("!")) | previous.eq(ord("?"))
    )
    indentation = line_start & (tokens.eq(ord(" ")) | tokens.eq(ord("\t")))
    utf8_continuation = tokens.bitwise_and(0xC0).eq(0x80)
    return torch.stack(
        (
            document_start,
            line_start,
            paragraph_start,
            word_start,
            after_sentence_terminal,
            indentation,
            utf8_continuation,
            ascii_upper,
        ),
        dim=-1,
    ).to(torch.int32)


def source_provenance_from_flags(flags: Tensor) -> SourceProvenance:
    """Build parent-local hierarchy ordinals from honest source-local flags."""
    expected_shape = (flags.shape[0], len(PROSE_CONTEXT_FLAG_NAMES))
    if flags.ndim != 2 or flags.shape != expected_shape:
        raise ValueError(
            f"provenance flags have shape {flags.shape}, expected {expected_shape}"
        )
    line_start = flags[:, 1].bool()
    paragraph_start = flags[:, 2].bool()
    if not bool(line_start[0]) or not bool(paragraph_start[0]):
        raise ValueError("the first source byte must start a line and paragraph")
    paragraph = paragraph_start.long().cumsum(dim=0) - 1
    global_line = line_start.long().cumsum(dim=0) - 1
    zero = torch.zeros_like(global_line)
    paragraph_line_origin = torch.cummax(
        torch.where(paragraph_start, global_line, zero), dim=0
    )[0]
    line_local = global_line - paragraph_line_origin
    position = torch.arange(flags.shape[0], device=flags.device)
    last_line_start = torch.cummax(
        torch.where(line_start, position, torch.zeros_like(position)), dim=0
    )[0]
    byte_local = position - last_line_start
    if int(paragraph.max()) >= PARAGRAPH_CAPACITY:
        raise ValueError("document exceeds paragraph CRT capacity")
    if int(line_local.max()) >= LINE_LOCAL_MODULUS:
        raise ValueError("paragraph exceeds local line capacity")
    if int(byte_local.max()) >= BYTE_LOCAL_MODULUS:
        raise ValueError("line exceeds local byte capacity")
    return SourceProvenance(
        torch.stack((paragraph, line_local, byte_local), dim=-1).to(torch.int32)
    )


def load_prose_documents(
    corpus_path: Path,
    ledger_path: Path,
    config: ExperimentConfig,
    *,
    include_test: bool,
) -> ProseCorpus:
    """Load independently hashed body spans; never train on source delimiters."""
    corpus = corpus_path.read_bytes()
    ledger = ledger_path.read_bytes()
    records = [json.loads(line) for line in ledger.decode("utf-8").splitlines()]
    train_documents: list[ProseDocument] = []
    validation_documents: list[ProseDocument] = []
    test_documents: list[ProseDocument] = []
    split_ids: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    seen_document_ids: set[str] = set()
    for record in records:
        document_id = str(record["document_id"])
        split = str(record["corpus_split"])
        if split not in split_ids:
            raise ValueError(f"unknown corpus split {split!r}")
        if document_id in seen_document_ids:
            raise ValueError(f"duplicate document id {document_id}")
        seen_document_ids.add(document_id)
        split_ids[split].append(document_id)
        body = corpus[record["body_start"] : record["body_end"]]
        actual = hashlib.sha256(body).hexdigest()
        if actual != record["payload_sha256"]:
            raise RuntimeError(f"payload mismatch for {document_id}: {actual}")
        if split == "test" and not include_test:
            continue
        tokens = torch.frombuffer(bytearray(body), dtype=torch.uint8).long()
        flags = prose_context_flags(tokens)
        provenance = source_provenance_from_flags(flags)
        newline = tokens.eq(10)
        previous_newline = torch.cat((torch.zeros(1, dtype=torch.bool), newline[:-1]))
        paragraph = (newline & previous_newline).long().cumsum(dim=0)
        line = newline.long().cumsum(dim=0)
        position = torch.arange(tokens.numel(), dtype=torch.long)
        document_coordinate = int(document_id[:16], 16)
        coords = torch.stack(
            (
                torch.full_like(position, document_coordinate % config.moduli[0]),
                paragraph.remainder(config.moduli[1]),
                line.remainder(config.moduli[2]),
                position.remainder(config.moduli[3]),
            ),
            dim=-1,
        ).to(torch.int32)
        document = ProseDocument(document_id, tokens, coords, flags, provenance)
        if split == "train":
            train_documents.append(document)
        elif split == "val":
            validation_documents.append(document)
        else:
            test_documents.append(document)
    if not train_documents or not validation_documents or not split_ids["test"]:
        raise RuntimeError(
            "corpus requires nonempty train/val/test document splits: "
            f"{ {key: len(value) for key, value in split_ids.items()} }"
        )
    if include_test and not test_documents:
        raise RuntimeError("confirmation requested but no test documents were loaded")
    return ProseCorpus(
        train=tuple(train_documents),
        validation=tuple(validation_documents),
        test=tuple(test_documents) if include_test else None,
        corpus_binding=FileBinding(
            str(corpus_path), hashlib.sha3_256(corpus).hexdigest()
        ),
        ledger_binding=FileBinding(
            str(ledger_path), hashlib.sha3_256(ledger).hexdigest()
        ),
        split_document_ids=SplitDocumentIds(
            train=tuple(split_ids["train"]),
            validation=tuple(split_ids["val"]),
            test=tuple(split_ids["test"]),
        ),
    )


@dataclass(frozen=True, slots=True, order=True)
class ProseWindowRef:
    """One causal input row and the unique local positions it contributes."""

    document_index: int
    input_start: int
    score_start: int
    score_length: int


def prose_window_schedule_sha3_256(
    documents: Sequence[ProseDocument],
    refs: Sequence[ProseWindowRef],
    seq_len: int,
    forecast_horizon: int,
) -> str:
    digest = hashlib.sha3_256(b"phase-prose-window-schedule/v1\0")
    digest.update(seq_len.to_bytes(8, "little"))
    digest.update(forecast_horizon.to_bytes(8, "little"))
    for document_index, document in enumerate(documents):
        document_id = document.document_id.encode("utf-8")
        digest.update(document_index.to_bytes(8, "little"))
        digest.update(document.tokens.numel().to_bytes(8, "little"))
        digest.update(len(document_id).to_bytes(8, "little"))
        digest.update(document_id)
    digest.update(b"\0refs\0")
    for ref in refs:
        document_id = documents[ref.document_index].document_id.encode("utf-8")
        digest.update(ref.document_index.to_bytes(8, "little"))
        digest.update(len(document_id).to_bytes(8, "little"))
        digest.update(document_id)
        for value in (ref.input_start, ref.score_start, ref.score_length):
            digest.update(value.to_bytes(8, "little"))
    return digest.hexdigest()


def derive_bounded_schedule_value(seed: int, domain: str, bound: int) -> int:
    if seed < 0 or seed >= 1 << 63:
        raise ValueError("schedule seed must be a nonnegative 63-bit integer")
    if bound <= 0:
        raise ValueError("schedule bound must be positive")
    digest = hashlib.sha3_256(
        b"phase-prose-schedule-derivation/v1\0"
        + seed.to_bytes(8, "little")
        + b"\0"
        + domain.encode("utf-8")
    ).digest()
    return int.from_bytes(digest, "little") % bound


@dataclass(frozen=True, slots=True)
class ProseWindowLayout:
    """Materialize score-once causal rows without crossing documents."""

    documents: tuple[ProseDocument, ...]
    seq_len: int
    forecast_horizon: int
    device: torch.device

    def __init__(
        self,
        documents: Sequence[ProseDocument],
        seq_len: int,
        forecast_horizon: int,
        device: torch.device,
    ) -> None:
        if seq_len <= 0:
            raise ValueError("sequence length must be positive")
        if forecast_horizon <= 0:
            raise ValueError("forecast horizon must be positive")
        materialized_documents = tuple(documents)
        if not materialized_documents:
            raise ValueError("prose layout requires at least one document")
        lookahead = max(1, forecast_horizon)
        too_short = tuple(
            document.document_id
            for document in materialized_documents
            if document.tokens.numel() < seq_len + lookahead
        )
        if too_short:
            raise ValueError(
                "documents shorter than sequence plus lookahead: "
                + ", ".join(too_short)
            )
        object.__setattr__(self, "documents", materialized_documents)
        object.__setattr__(self, "seq_len", seq_len)
        object.__setattr__(self, "forecast_horizon", forecast_horizon)
        object.__setattr__(self, "device", device)

    @property
    def lookahead(self) -> int:
        return max(1, self.forecast_horizon)

    def valid_source_positions(self, document: ProseDocument) -> int:
        return document.tokens.numel() - self.lookahead

    def window_refs(
        self, boundary_offsets: Sequence[int]
    ) -> tuple[ProseWindowRef, ...]:
        offsets = tuple(boundary_offsets)
        if len(offsets) != len(self.documents):
            raise ValueError("one boundary offset is required per document")
        refs: list[ProseWindowRef] = []
        for document_index, (document, offset) in enumerate(
            zip(self.documents, offsets, strict=True)
        ):
            if offset < 0 or offset >= self.seq_len:
                raise ValueError(
                    f"boundary offset {offset} is outside [0, {self.seq_len})"
                )
            valid_positions = self.valid_source_positions(document)
            score_cursor = 0
            if offset:
                refs.append(ProseWindowRef(document_index, 0, 0, offset))
                score_cursor = offset
            while score_cursor + self.seq_len <= valid_positions:
                refs.append(
                    ProseWindowRef(
                        document_index,
                        score_cursor,
                        0,
                        self.seq_len,
                    )
                )
                score_cursor += self.seq_len
            if score_cursor < valid_positions:
                input_start = valid_positions - self.seq_len
                refs.append(
                    ProseWindowRef(
                        document_index,
                        input_start,
                        score_cursor - input_start,
                        valid_positions - score_cursor,
                    )
                )
        if sum(ref.score_length for ref in refs) != sum(
            self.valid_source_positions(document) for document in self.documents
        ):
            raise AssertionError(
                "packed schedule did not cover each source position once"
            )
        return tuple(refs)

    def materialize(self, refs: Sequence[ProseWindowRef]) -> ProseBatch:
        materialized_refs = tuple(refs)
        if not materialized_refs:
            raise ValueError("cannot materialize an empty prose batch")
        tokens: list[Tensor] = []
        targets: list[Tensor] = []
        coords: list[Tensor] = []
        flags: list[Tensor] = []
        source_provenance: list[Tensor] = []
        target_provenance: list[Tensor] = []
        score_masks: list[Tensor] = []
        for ref in materialized_refs:
            if ref.document_index < 0 or ref.document_index >= len(self.documents):
                raise ValueError("window reference has an invalid document index")
            document = self.documents[ref.document_index]
            start = ref.input_start
            if (
                start < 0
                or start + self.seq_len + self.lookahead > document.tokens.numel()
            ):
                raise ValueError("window reference exceeds its document")
            if (
                ref.score_start < 0
                or ref.score_length <= 0
                or ref.score_start + ref.score_length > self.seq_len
            ):
                raise ValueError("window reference has an invalid score interval")
            window = document.tokens[start : start + self.seq_len + 1]
            tokens.append(window[:-1])
            targets.append(window[1:])
            coords.append(document.coords[start : start + self.seq_len])
            flags.append(document.flags[start : start + self.seq_len])
            source_provenance.append(
                document.provenance.values[start : start + self.seq_len]
            )
            target_start = start + self.forecast_horizon
            target_provenance.append(
                document.provenance.values[target_start : target_start + self.seq_len]
            )
            score_mask = torch.zeros(self.seq_len, dtype=torch.bool)
            score_mask[ref.score_start : ref.score_start + ref.score_length] = True
            score_masks.append(score_mask)
        device_tokens = torch.stack(tokens).to(self.device, non_blocking=True)
        batch_size = len(materialized_refs)
        ordinal = torch.arange(self.seq_len, device=self.device).expand(batch_size, -1)
        relation_moduli = torch.tensor(
            PROSE_SEQUENCE_RELATION_MODULI, device=self.device
        )
        relation_coordinates = ordinal[..., None].remainder(relation_moduli)
        return ProseBatch(
            tokens=device_tokens,
            targets=torch.stack(targets).to(self.device, non_blocking=True),
            coords=torch.stack(coords).long().to(self.device, non_blocking=True),
            flags=torch.stack(flags).long().to(self.device, non_blocking=True),
            score_mask=torch.stack(score_masks).to(self.device, non_blocking=True),
            source_provenance=SourceProvenance(
                torch.stack(source_provenance).long().to(self.device, non_blocking=True)
            ),
            forecast_target_provenance=SourceProvenance(
                torch.stack(target_provenance).long().to(self.device, non_blocking=True)
            ),
            sequence_arrival=SequenceArrival(ordinal, relation_coordinates),
        )


@dataclass(frozen=True, slots=True)
class ProseEpochManifest:
    epoch: int
    boundary_offsets: tuple[int, ...]
    document_window_counts: tuple[int, ...]
    window_count: int
    scored_tokens: int
    schedule_sha3_256: str

    def payload(self, documents: Sequence[ProseDocument]) -> dict[str, object]:
        return {
            "epoch": self.epoch,
            "boundary_offsets": {
                document.document_id: offset
                for document, offset in zip(
                    documents, self.boundary_offsets, strict=True
                )
            },
            "document_window_counts": {
                document.document_id: count
                for document, count in zip(
                    documents, self.document_window_counts, strict=True
                )
            },
            "window_count": self.window_count,
            "scored_tokens": self.scored_tokens,
            "schedule_sha3_256": self.schedule_sha3_256,
        }


@dataclass(frozen=True, slots=True)
class ProseSamplerState:
    epoch: int
    cursor: int
    schedule_sha3_256: str

    def payload(self) -> dict[str, int | str]:
        return {
            "epoch": self.epoch,
            "cursor": self.cursor,
            "schedule_sha3_256": self.schedule_sha3_256,
        }


class EpochPermutationProseSampler:
    """Keyed epoch permutations with an explicit, replayable cursor."""

    layout: ProseWindowLayout
    order_seed: int
    boundary_offset_seed: int
    _epoch: int
    _cursor: int
    _window_refs: tuple[ProseWindowRef, ...]

    def __init__(
        self,
        layout: ProseWindowLayout,
        order_seed: int,
        boundary_offset_seed: int,
    ) -> None:
        for name, seed in (
            ("order", order_seed),
            ("boundary-offset", boundary_offset_seed),
        ):
            if seed < 0 or seed >= 1 << 63:
                raise ValueError(f"{name} seed must be a nonnegative 63-bit integer")
        self.layout = layout
        self.order_seed = order_seed
        self.boundary_offset_seed = boundary_offset_seed
        self._epoch = 0
        self._cursor = 0
        self._window_refs = self.epoch_window_refs(0)

    def boundary_offsets(self, epoch: int) -> tuple[int, ...]:
        if epoch < 0:
            raise ValueError("epoch must be nonnegative")
        return tuple(
            derive_bounded_schedule_value(
                self.boundary_offset_seed,
                f"epoch/{epoch}/document/{document.document_id}",
                self.layout.seq_len,
            )
            for document in self.layout.documents
        )

    def epoch_window_refs(self, epoch: int) -> tuple[ProseWindowRef, ...]:
        refs = self.layout.window_refs(self.boundary_offsets(epoch))

        def rank(ref: ProseWindowRef) -> tuple[bytes, ProseWindowRef]:
            document_id = self.layout.documents[ref.document_index].document_id
            digest = hashlib.sha3_256(
                b"phase-prose-epoch-order/v1\0"
                + self.order_seed.to_bytes(8, "little")
                + b"\0"
                + str(epoch).encode("ascii")
                + b"\0"
                + ref.document_index.to_bytes(8, "little")
                + document_id.encode("utf-8")
                + b"\0"
                + ref.input_start.to_bytes(8, "little")
                + ref.score_start.to_bytes(8, "little")
                + ref.score_length.to_bytes(8, "little")
            ).digest()
            return digest, ref

        return tuple(sorted(refs, key=rank))

    def epoch_manifest(self, epoch: int) -> ProseEpochManifest:
        offsets = self.boundary_offsets(epoch)
        refs = self.epoch_window_refs(epoch)
        document_window_counts = tuple(
            sum(ref.document_index == index for ref in refs)
            for index in range(len(self.layout.documents))
        )
        return ProseEpochManifest(
            epoch,
            offsets,
            document_window_counts,
            len(refs),
            sum(ref.score_length for ref in refs),
            prose_window_schedule_sha3_256(
                self.layout.documents,
                refs,
                self.layout.seq_len,
                self.layout.forecast_horizon,
            ),
        )

    def state(self) -> ProseSamplerState:
        return ProseSamplerState(
            self._epoch,
            self._cursor,
            self.epoch_manifest(self._epoch).schedule_sha3_256,
        )

    def restore(self, state: ProseSamplerState) -> None:
        if state.epoch < 0:
            raise ValueError("sampler epoch must be nonnegative")
        refs = self.epoch_window_refs(state.epoch)
        if state.cursor < 0 or state.cursor > len(refs):
            raise ValueError("sampler cursor is outside its epoch")
        expected_hash = self.epoch_manifest(state.epoch).schedule_sha3_256
        if state.schedule_sha3_256 != expected_hash:
            raise ValueError("sampler state belongs to a different epoch schedule")
        self._epoch = state.epoch
        self._cursor = state.cursor
        self._window_refs = refs

    def batch(self, batch_size: int) -> ProseBatch:
        if batch_size <= 0:
            raise ValueError("batch size must be positive")
        refs: list[ProseWindowRef] = []
        while len(refs) < batch_size:
            if self._cursor == len(self._window_refs):
                self._epoch += 1
                self._cursor = 0
                self._window_refs = self.epoch_window_refs(self._epoch)
            take = min(batch_size - len(refs), len(self._window_refs) - self._cursor)
            end = self._cursor + take
            refs.extend(self._window_refs[self._cursor : end])
            self._cursor = end
        return self.layout.materialize(refs)

    def payload(self) -> dict[str, object]:
        return {
            "kind": "score_once_epoch_permutation",
            "version": 1,
            "ordering": "sha3_256_key_rank",
            "boundary_phase": "per_epoch_per_document",
            "epoch_boundary_batch": "may_straddle_full_batch_no_drop",
            "state": self.state().payload(),
            "current_epoch": self.epoch_manifest(self._epoch).payload(
                self.layout.documents
            ),
            "encountered_epochs": tuple(
                self.epoch_manifest(epoch).payload(self.layout.documents)
                for epoch in range(self._epoch + 1)
            ),
        }


@dataclass(frozen=True, slots=True)
class FixedProsePanel:
    """Seedless canonical score-once evaluation schedule, streamed by batch."""

    layout: ProseWindowLayout
    batch_size: int
    window_refs: tuple[ProseWindowRef, ...]

    @classmethod
    def create(cls, layout: ProseWindowLayout, batch_size: int) -> FixedProsePanel:
        if batch_size <= 0:
            raise ValueError("evaluation batch size must be positive")
        refs = layout.window_refs((0,) * len(layout.documents))
        return cls(layout, batch_size, refs)

    @property
    def window_count(self) -> int:
        return len(self.window_refs)

    @property
    def scored_tokens(self) -> int:
        return sum(ref.score_length for ref in self.window_refs)

    @property
    def batch_count(self) -> int:
        return math.ceil(self.window_count / self.batch_size)

    @property
    def final_batch_size(self) -> int:
        return (self.window_count - 1) % self.batch_size + 1

    def __iter__(self) -> Iterator[ProseBatch]:
        for start in range(0, self.window_count, self.batch_size):
            yield self.layout.materialize(
                self.window_refs[start : start + self.batch_size]
            )

    def payload(self) -> dict[str, object]:
        document_window_counts = tuple(
            sum(ref.document_index == index for ref in self.window_refs)
            for index in range(len(self.layout.documents))
        )
        return {
            "kind": "fixed_score_once_packed",
            "version": 1,
            "boundary_offsets": {
                document.document_id: 0 for document in self.layout.documents
            },
            "document_window_counts": {
                document.document_id: count
                for document, count in zip(
                    self.layout.documents, document_window_counts, strict=True
                )
            },
            "sequence_length": self.layout.seq_len,
            "forecast_horizon": self.layout.forecast_horizon,
            "window_count": self.window_count,
            "scored_tokens": self.scored_tokens,
            "batch_count": self.batch_count,
            "batch_size": self.batch_size,
            "final_batch_size": self.final_batch_size,
            "tail_policy": "overlap_as_unscored_causal_context",
            "schedule_sha3_256": prose_window_schedule_sha3_256(
                self.layout.documents,
                self.window_refs,
                self.layout.seq_len,
                self.layout.forecast_horizon,
            ),
        }


@dataclass(frozen=True)
class TokenReadoutState:
    normalized_hidden: Tensor
    log_rms_magnitude: Tensor

    @classmethod
    def from_hidden(
        cls, raw_hidden: Tensor, normalized_hidden: Tensor
    ) -> TokenReadoutState:
        if raw_hidden.shape != normalized_hidden.shape:
            raise ValueError(
                f"readout shape mismatch: {raw_hidden.shape} != "
                f"{normalized_hidden.shape}"
            )
        rms = floored_sqrt_from_squared_norm(
            raw_hidden.square().mean(dim=-1, keepdim=True)
        )
        return cls(normalized_hidden, rms.log())


@dataclass(frozen=True)
class ProjectiveTokenState:
    """A unit complex ray representative with an attached common magnitude."""

    ray: Tensor
    log_magnitude: Tensor

    @classmethod
    def from_paired_real(
        cls, paired_real: Tensor, log_magnitude: Tensor | None = None
    ) -> ProjectiveTokenState:
        z = paired_real_to_complex(paired_real)
        magnitude = floored_sqrt_from_squared_norm(
            z.abs().square().sum(dim=-1, keepdim=True)
        )
        attached = magnitude.log() if log_magnitude is None else log_magnitude
        expected_shape = (*z.shape[:-1], 1)
        if attached.shape != expected_shape:
            raise ValueError(
                f"attached magnitude shape {attached.shape} != {expected_shape}"
            )
        return cls(z / magnitude, attached)

    def to_paired_real(self) -> Tensor:
        return complex_to_paired_real(self.ray * self.log_magnitude.exp())


@dataclass(frozen=True)
class PolarHiddenState:
    """Unit complex direction plus enough attached magnitude to reconstruct x."""

    ray: Tensor
    log_rms_magnitude: Tensor

    @classmethod
    def from_paired_real(cls, paired_real: Tensor) -> PolarHiddenState:
        z = paired_real_to_complex(paired_real)
        safe_l2_magnitude = floored_sqrt_from_squared_norm(
            z.abs().square().sum(dim=-1, keepdim=True)
        )
        real_width = paired_real.shape[-1]
        log_rms_magnitude = (safe_l2_magnitude / math.sqrt(real_width)).log()
        return cls(z / safe_l2_magnitude, log_rms_magnitude)

    def to_paired_real(self) -> Tensor:
        real_width = 2 * self.ray.shape[-1]
        l2_magnitude = self.log_rms_magnitude.exp() * math.sqrt(real_width)
        return complex_to_paired_real(self.ray * l2_magnitude)


@dataclass(frozen=True)
class TensorDistribution:
    mean: float
    standard_deviation: float
    minimum: float
    maximum: float

    @classmethod
    def from_tensor(cls, value: Tensor) -> TensorDistribution:
        detached = value.detach().float()
        return cls(
            float(detached.mean()),
            float(detached.std(unbiased=False)),
            float(detached.min()),
            float(detached.max()),
        )

    def payload(self) -> dict[str, float]:
        return {
            "mean": self.mean,
            "standard_deviation": self.standard_deviation,
            "minimum": self.minimum,
            "maximum": self.maximum,
        }


def fubini_study_affinity(
    hidden: ProjectiveTokenState, prototypes: ProjectiveTokenState
) -> Tensor:
    """Squared Hermitian affinity, invariant to either ray's global phase."""
    if prototypes.ray.ndim != 2:
        raise ValueError("prototype rays must have shape [vocab, complex_width]")
    if hidden.ray.shape[-1] != prototypes.ray.shape[-1]:
        raise ValueError("hidden and prototype complex widths differ")
    inner = torch.einsum("...d,vd->...v", hidden.ray.conj(), prototypes.ray)
    return inner.abs().square()


def apply_phase_lane_layout(
    base_embedding: Tensor,
    encoding_input: TokenEncodingInput,
    layout: PhaseLaneLayoutSpec,
) -> Tensor:
    """Apply a parameter-free positional U(1) action to complex token lanes."""
    if base_embedding.shape[:-1] != encoding_input.byte_ids.shape:
        raise ValueError("base embedding does not align with token ids")
    if isinstance(layout, SemanticOnlyPhaseLayout):
        return base_embedding
    position = layout.position
    if encoding_input.coordinates.shape[-1] <= position.coordinate_index:
        raise ValueError("position coordinate is absent from token context")
    z = paired_real_to_complex(base_embedding)
    angle = (
        TAU
        * encoding_input.coordinates[..., position.coordinate_index].to(z.real.dtype)
        / position.modulus
    )
    rotation = torch.polar(torch.ones_like(angle), angle)[..., None]
    if isinstance(layout, GlobalPositionPhaseLayout):
        transformed = z * rotation
    else:
        if z.shape[-1] % 2:
            raise ValueError("split-reference layout requires an even complex width")
        split = z.shape[-1] // 2
        transformed = torch.cat((z[..., :split], z[..., split:] * rotation), dim=-1)
    return complex_to_paired_real(transformed)


@dataclass(frozen=True, slots=True)
class PhaseApexPolicy:
    """Dtype-relative phase-inert core and smooth evidence annulus."""

    inner_epsilon_power: float = 1.0
    outer_epsilon_power: float = 0.5

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.inner_epsilon_power)
            or not math.isfinite(self.outer_epsilon_power)
            or self.inner_epsilon_power <= self.outer_epsilon_power
            or self.outer_epsilon_power <= 0
        ):
            raise ValueError("phase-evidence powers require inner > outer > zero")


DEFAULT_PHASE_APEX_POLICY = PhaseApexPolicy()


@dataclass(frozen=True, slots=True)
class ComplexPolarTensor:
    """Lossless complex value plus an additive phase-reliability envelope."""

    value: Tensor
    variation_radius: Tensor

    def __post_init__(self) -> None:
        if not torch.is_complex(self.value):
            raise TypeError("complex-polar state requires a complex tensor")
        if torch.is_complex(self.variation_radius):
            raise TypeError("complex-polar variation radius must be real")
        if self.value.shape != self.variation_radius.shape:
            raise ValueError(
                "complex-polar value/variation shape mismatch: "
                f"{self.value.shape} != {self.variation_radius.shape}"
            )

    @classmethod
    def from_complex(cls, value: Tensor) -> ComplexPolarTensor:
        if not torch.is_complex(value):
            raise TypeError("complex-polar state requires a complex tensor")
        return cls(value, value.abs())

    @classmethod
    def from_polar(cls, radius: Tensor, phase: Tensor) -> ComplexPolarTensor:
        if radius.shape != phase.shape:
            raise ValueError(f"polar shape mismatch: {radius.shape} != {phase.shape}")
        if torch.is_complex(radius) or torch.is_complex(phase):
            raise TypeError("polar radius and phase must be real tensors")
        return cls(torch.polar(radius, phase), radius)

    @classmethod
    def from_paired_real(cls, value: Tensor) -> ComplexPolarTensor:
        return cls.from_complex(paired_real_to_complex(value))

    @property
    def radius(self) -> Tensor:
        return self.value.abs()

    def diagnostic_phase(self) -> Tensor:
        """Return a detached chart angle; model code must use `phase_evidence`."""
        return torch.angle(self.value.detach())

    def to_complex(self) -> Tensor:
        return self.value

    def to_paired_real(self) -> Tensor:
        return complex_to_paired_real(self.value)

    def rotate(self, angle: Tensor) -> ComplexPolarTensor:
        try:
            return ComplexPolarTensor(
                self.value * unit_complex_from_angle(angle), self.variation_radius
            )
        except RuntimeError as error:
            raise ValueError("phase rotation does not broadcast over lanes") from error

    def scale(self, factor: Tensor) -> ComplexPolarTensor:
        """Real lane scaling; negative factors perform the exact half-turn."""
        try:
            return ComplexPolarTensor(
                self.value * factor, self.variation_radius * factor.abs()
            )
        except RuntimeError as error:
            raise ValueError("polar scale does not broadcast over lanes") from error

    def add(
        self,
        other: ComplexPolarTensor,
    ) -> ComplexPolarTensor:
        """Associative value/envelope addition without modifying the complex sum."""
        if self.value.shape != other.value.shape:
            raise ValueError(
                f"polar add shape mismatch: {self.value.shape} != {other.value.shape}"
            )
        return ComplexPolarTensor(
            self.value + other.value,
            self.variation_radius + other.variation_radius,
        )

    def phase_evidence(
        self, policy: PhaseApexPolicy = DEFAULT_PHASE_APEX_POLICY
    ) -> Tensor:
        """Equivariant evidence gated by cancellation reliability and lane radius."""
        radius = self.radius
        epsilon = torch.finfo(radius.dtype).eps
        inner_ratio = epsilon**policy.inner_epsilon_power
        outer_ratio = epsilon**policy.outer_epsilon_power
        reliability_ratio = torch.where(
            self.variation_radius > 0,
            radius / self.variation_radius.clamp_min(torch.finfo(radius.dtype).tiny),
            torch.zeros_like(radius),
        )
        envelope_mean_square = self.variation_radius.square().mean(dim=-1, keepdim=True)
        token_envelope_scale = torch.where(
            envelope_mean_square > 0,
            torch.sqrt(envelope_mean_square.clamp_min(torch.finfo(radius.dtype).tiny)),
            torch.zeros_like(envelope_mean_square),
        )
        radial_ratio = torch.where(
            token_envelope_scale > 0,
            radius / token_envelope_scale.clamp_min(torch.finfo(radius.dtype).tiny),
            torch.zeros_like(radius),
        )
        reliability_transition = (
            (reliability_ratio - inner_ratio) / (outer_ratio - inner_ratio)
        ).clamp(0.0, 1.0)
        radial_transition = (
            (radial_ratio - inner_ratio) / (outer_ratio - inner_ratio)
        ).clamp(0.0, 1.0)
        reliability_confidence = reliability_transition.pow(3) * (
            reliability_transition * (reliability_transition * 6.0 - 15.0) + 10.0
        )
        radial_confidence = radial_transition.pow(3) * (
            radial_transition * (radial_transition * 6.0 - 15.0) + 10.0
        )
        safe_evidence_scale = torch.where(
            token_envelope_scale > 0,
            token_envelope_scale,
            torch.ones_like(token_envelope_scale),
        )
        return (
            reliability_confidence
            * radial_confidence
            * self.value
            / safe_evidence_scale
        )


class ComplexLinear(nn.Module):
    """Bias-free complex-linear map; unlike paired-real Linear, it preserves i."""

    weight_real: nn.Parameter
    weight_imag: nn.Parameter

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.weight_real = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_imag = nn.Parameter(torch.empty(out_features, in_features))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.weight_real, std=0.02)
        nn.init.normal_(self.weight_imag, std=0.02)

    def forward(self, value: Tensor) -> Tensor:
        if not torch.is_complex(value):
            raise TypeError("ComplexLinear requires a complex tensor")
        return torch.complex(
            F.linear(value.real, self.weight_real)
            - F.linear(value.imag, self.weight_imag),
            F.linear(value.real, self.weight_imag)
            + F.linear(value.imag, self.weight_real),
        )

    def forward_state(self, state: ComplexPolarTensor) -> ComplexPolarTensor:
        """Apply the map and propagate a triangle-inequality magnitude envelope."""
        value = self(state.value)
        weight_magnitude = torch.complex(self.weight_real, self.weight_imag).abs()
        envelope = F.linear(state.variation_radius, weight_magnitude)
        return ComplexPolarTensor(value, envelope)


class PolarRMSNorm(nn.Module):
    """RMS normalization with one signed gain per complex lane."""

    gain: nn.Parameter

    def __init__(self, complex_width: int) -> None:
        super().__init__()
        self.gain = nn.Parameter(torch.ones(complex_width))

    def forward(self, state: ComplexPolarTensor) -> ComplexPolarTensor:
        real_rms = torch.sqrt(
            state.radius.square().sum(dim=-1, keepdim=True)
            / (2 * state.radius.shape[-1])
            + 1e-8
        )
        return state.scale(self.gain / real_rms)


class DiagonalUnitaryGauge(nn.Module):
    """Learned per-lane phase calibration with exact radius preservation."""

    phase_offset: nn.Parameter

    def __init__(self, complex_width: int) -> None:
        super().__init__()
        self.phase_offset = nn.Parameter(torch.zeros(complex_width))

    def forward(self, state: ComplexPolarTensor) -> ComplexPolarTensor:
        return state.rotate(self.phase_offset)


class PolarPhaseCoupling(nn.Module):
    """Gauge-equivariant nonlinear phase interaction retaining every radius."""

    def __init__(self, complex_width: int) -> None:
        super().__init__()
        self.field = ComplexLinear(complex_width, complex_width)
        self.log_strength = nn.Parameter(torch.full((complex_width,), -1.5))
        self.max_turn = nn.Parameter(torch.full((complex_width,), 0.25))

    def forward(self, state: ComplexPolarTensor) -> ComplexPolarTensor:
        phase_signal = state.phase_evidence()
        field = self.field(phase_signal)
        torque = (phase_signal.conj() * field).imag
        delta = (
            math.pi
            * torch.tanh(self.max_turn)
            * torch.sigmoid(self.log_strength)
            * torch.tanh(torque)
        )
        return state.rotate(delta)


class ReferenceGaugeReadout(nn.Module):
    """Real features measured in the explicitly chosen complex coordinate frame."""

    def __init__(self, complex_width: int, out_features: int) -> None:
        super().__init__()
        self.weight_real = nn.Parameter(torch.empty(out_features, complex_width))
        self.weight_imag = nn.Parameter(torch.empty(out_features, complex_width))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.weight_real, std=0.02)
        nn.init.normal_(self.weight_imag, std=0.02)

    def forward(self, state: ComplexPolarTensor) -> Tensor:
        value = state.to_complex()
        return F.linear(value.real, self.weight_real) + F.linear(
            value.imag, self.weight_imag
        )

    def forward_phase(self, state: ComplexPolarTensor) -> Tensor:
        """Read phase relative to the distinguished all-zero angle tuple."""
        phase_signal = state.phase_evidence()
        return F.linear(phase_signal.real, self.weight_real) + F.linear(
            phase_signal.imag, self.weight_imag
        )


class PolarNativeAttention(nn.Module):
    """Hermitian attention whose values and projections stay complex-linear."""

    rotation_basis: nn.Parameter | None
    rotation_mix: nn.Parameter | None
    rotary_character_indices: Tensor | None

    def __init__(
        self,
        config: ExperimentConfig,
        relation: RelationFeatures,
        attention_complex_width: int,
        rotate_values: bool,
        causal: bool,
    ) -> None:
        super().__init__()
        residual_complex_width = config.d_model // 2
        if attention_complex_width <= 0 or attention_complex_width % config.heads:
            raise ValueError(
                "complex attention width must be positive and head-aligned"
            )
        self.config = config
        self.relation = relation
        self.rotate_values = rotate_values
        self.causal = causal
        self.attention_complex_width = attention_complex_width
        self.head_width = attention_complex_width // config.heads
        self.qkv = ComplexLinear(residual_complex_width, 3 * attention_complex_width)
        self.out = ComplexLinear(attention_complex_width, residual_complex_width)
        self.reference_gauge_selector = ReferenceGaugeReadout(
            residual_complex_width, config.heads * relation.width
        )
        self.relation_scale = nn.Parameter(torch.full((config.heads,), 0.25))
        if rotate_values:
            character_count = config.factors * config.harmonics
            if config.heads * self.head_width < character_count:
                raise ValueError(
                    "full-coordinate rotary requires enough native complex lanes"
                )
            rotary_indices = torch.arange(self.head_width)[None, :] * 2
            rotary_indices = (
                rotary_indices + torch.arange(config.heads)[:, None].remainder(2)
            ).remainder(character_count)
            if len({int(index) for index in rotary_indices.flatten()}) != (
                character_count
            ):
                raise ValueError("native full-coordinate rotary omitted a character")
            self.register_buffer("rotary_character_indices", rotary_indices)
            self.rotation_basis = nn.Parameter(
                torch.randn(config.heads, relation.width, self.head_width, 2)
                / math.sqrt(relation.width)
            )
            self.rotation_mix = nn.Parameter(torch.full((config.heads,), -1.5))
        else:
            self.register_buffer("rotary_character_indices", None)
            self.register_parameter("rotation_basis", None)
            self.register_parameter("rotation_mix", None)

    def forward(
        self,
        state: ComplexPolarTensor,
        coords: Tensor | AttentionCoordinates,
    ) -> ComplexPolarTensor:
        value = state.to_complex()
        batch, tokens, _ = value.shape
        heads = self.config.heads
        qkv_state = self.qkv.forward_state(state)
        qkv = qkv_state.value.reshape(batch, tokens, 3, heads, self.head_width)
        qkv_envelope = qkv_state.variation_radius.reshape(
            batch, tokens, 3, heads, self.head_width
        )
        query, key, transported_value = qkv.unbind(dim=2)
        _, _, transported_envelope = qkv_envelope.unbind(dim=2)
        query, key, transported_value = (
            item.transpose(1, 2) for item in (query, key, transported_value)
        )
        transported_envelope = transported_envelope.transpose(1, 2)
        if self.rotate_values:
            indices = self.rotary_character_indices
            if indices is None:
                raise AssertionError("native coordinate rotary lacks its schedule")
            pairwise_phase = self.relation.pairwise_rotary_phase(coords)
            expanded_phase = pairwise_phase[:, :, :, None, :].expand(
                -1, -1, -1, heads, -1
            )
            gather_indices = indices[None, None, None, :, :].expand(
                batch, tokens, tokens, -1, -1
            )
            rotary = expanded_phase.gather(-1, gather_indices).permute(0, 3, 1, 2, 4)
            pair_content = query[:, :, :, None, :].conj() * key[:, :, None, :, :]
            score = (pair_content * rotary).sum(dim=-1).real / math.sqrt(
                2 * self.head_width
            )
        else:
            score = torch.einsum("bhid,bhjd->bhij", query.conj(), key).real / math.sqrt(
                2 * self.head_width
            )

        relative = self.relation(coords)
        selector = self.reference_gauge_selector(state).reshape(
            batch, tokens, heads, self.relation.width
        )
        coordinate_score = torch.einsum("bihr,bijr->bhij", selector, relative)
        score = score + self.relation_scale[None, :, None, None] * (
            coordinate_score / math.sqrt(self.relation.width)
        )
        if self.causal:
            forbidden = torch.triu(
                torch.ones(tokens, tokens, device=value.device, dtype=torch.bool),
                diagonal=1,
            )
        else:
            forbidden = torch.eye(tokens, device=value.device, dtype=torch.bool)
        score = score.masked_fill(forbidden[None, None, :, :], float("-inf"))
        attention = torch.softmax(score, dim=-1)

        ordinary = torch.einsum(
            "bhij,bhjd->bhid", attention.to(transported_value.dtype), transported_value
        )
        ordinary_envelope = torch.einsum(
            "bhij,bhjd->bhid", attention, transported_envelope
        )
        mixed = ordinary
        mixed_envelope = ordinary_envelope
        if self.rotate_values:
            if self.rotation_basis is None or self.rotation_mix is None:
                raise RuntimeError("rotating polar attention lacks rotation parameters")
            raw_rotation = torch.einsum(
                "bijr,hrpc->bhijpc", relative, self.rotation_basis
            )
            rotation = bounded_unitary_turn(raw_rotation)
            rotated_values = rotation * transported_value[:, :, None, :, :]
            rotated = torch.einsum(
                "bhij,bhijp->bhip",
                attention.to(rotated_values.dtype),
                rotated_values,
            )
            mix = torch.sigmoid(self.rotation_mix)[None, :, None, None]
            mixed = ordinary * (1.0 - mix) + rotated * mix
            mixed_envelope = ordinary_envelope
        output = mixed.transpose(1, 2).reshape(
            batch, tokens, self.attention_complex_width
        )
        output_envelope = mixed_envelope.transpose(1, 2).reshape(
            batch, tokens, self.attention_complex_width
        )
        return self.out.forward_state(ComplexPolarTensor(output, output_envelope))


class PolarRadialPhaseFeedForward(nn.Module):
    """Polar MLP with explicit radius/phase cross-coupled nonlinearities."""

    def __init__(self, complex_width: int, hidden_width: int) -> None:
        super().__init__()
        if hidden_width <= 0:
            raise ValueError("polar feed-forward hidden width must be positive")
        self.hidden_width = hidden_width
        self.content = ComplexLinear(complex_width, hidden_width)
        self.phase_field = ComplexLinear(complex_width, hidden_width)
        self.radius_gate = nn.Linear(complex_width, hidden_width)
        self.radius_turn_gate = nn.Linear(complex_width, hidden_width)
        self.reference_phase_gate = ReferenceGaugeReadout(complex_width, hidden_width)
        self.max_turn = nn.Parameter(torch.full((hidden_width,), 0.25))
        self.out = ComplexLinear(hidden_width, complex_width)

    def forward(self, state: ComplexPolarTensor) -> ComplexPolarTensor:
        content = self.content.forward_state(state)
        content_phase = content.phase_evidence()
        field = self.phase_field(state.phase_evidence())
        torque = (content_phase.conj() * field).imag
        radius_features = torch.log1p(state.radius)
        radius_turn = torch.sigmoid(self.radius_turn_gate(radius_features))
        delta = math.pi * torch.tanh(self.max_turn) * radius_turn * torch.tanh(torque)
        radial_gate = torch.sigmoid(
            self.radius_gate(radius_features)
            + self.reference_phase_gate.forward_phase(state)
        )
        activated = content.scale(radial_gate).rotate(delta)
        return self.out.forward_state(activated)


class PolarNativeBlock(nn.Module):
    """Transformer block whose architectural state is polar throughout."""

    def __init__(
        self,
        config: ExperimentConfig,
        relation: RelationFeatures,
        rotate_values: bool,
        causal: bool,
        nonlinear_phase: bool,
        attention_complex_width: int,
        feed_forward_hidden_width: int,
    ) -> None:
        super().__init__()
        complex_width = config.d_model // 2
        self.phase_coupling = (
            PolarPhaseCoupling(complex_width) if nonlinear_phase else None
        )
        self.norm1 = PolarRMSNorm(complex_width)
        self.attention = PolarNativeAttention(
            config,
            relation,
            attention_complex_width,
            rotate_values,
            causal=causal,
        )
        self.norm2 = PolarRMSNorm(complex_width)
        self.feed_forward = PolarRadialPhaseFeedForward(
            complex_width, feed_forward_hidden_width
        )

    def forward(
        self,
        state: ComplexPolarTensor,
        coords: Tensor | AttentionCoordinates,
    ) -> ComplexPolarTensor:
        if self.phase_coupling is not None:
            state = self.phase_coupling(state)
        state = state.add(self.attention(self.norm1(state), coords))
        return state.add(self.feed_forward(self.norm2(state)))


class TokenCodec(nn.Module, ABC):
    """A tied token encoder/decoder owned as one registered PyTorch module."""

    @abstractmethod
    def forward(self, encoding_input: TokenEncodingInput) -> ComplexPolarTensor:
        raise NotImplementedError

    @abstractmethod
    def decode(self, readout: TokenReadoutState) -> Tensor:
        raise NotImplementedError

    @abstractmethod
    def diagnostics(self) -> dict[str, float]:
        raise NotImplementedError


class RealTiedTokenCodec(TokenCodec):
    def __init__(self, vocab: int, d_model: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab, d_model)

    def forward(self, encoding_input: TokenEncodingInput) -> ComplexPolarTensor:
        return ComplexPolarTensor.from_paired_real(
            self.embedding(encoding_input.byte_ids)
        )

    def decode(self, readout: TokenReadoutState) -> Tensor:
        return F.linear(readout.normalized_hidden, self.embedding.weight)

    def diagnostics(self) -> dict[str, float]:
        return {}


class PhaseMomentMeasure(nn.Module):
    """A trainable sparse measure observed through consecutive phase moments.

    Each token owns ``atoms`` latent addresses.  Atom zero is anchored to the
    exact token identity in C_257; the remaining addresses, mixture weights,
    and real value payloads are learned.  The emitted d_model-vector is the
    paired-real flattening of

        M[k,c] = sum_a weight[a] payload[a,c] exp(i k theta[a]).

    This constrains all harmonics to describe one shared sparse latent object
    instead of storing unrelated real coordinates.
    """

    identity_angle: Tensor
    learned_angles: nn.Parameter | None

    def __init__(
        self,
        vocab: int,
        d_model: int,
        spec: PhaseMomentMeasureSpec,
    ) -> None:
        super().__init__()
        if d_model % (2 * spec.moments):
            raise ValueError("d_model must be divisible by two times the moment count")
        self.spec = spec
        self.vocab = vocab
        self.d_model = d_model
        self.atoms = spec.atoms
        self.moments = spec.moments
        self.value_channels = d_model // (2 * spec.moments)
        identity_angle = (
            TAU * torch.arange(vocab, dtype=torch.float32) / spec.identity_modulus
        )
        self.register_buffer("identity_angle", identity_angle[:, None])
        if spec.atoms > 1:
            learned = torch.empty(vocab, spec.atoms - 1)
            nn.init.uniform_(learned, -math.pi, math.pi)
            self.learned_angles = nn.Parameter(learned)
        else:
            self.learned_angles = None
        self.atom_logits = nn.Parameter(torch.zeros(vocab, spec.atoms))
        with torch.no_grad():
            self.atom_logits[:, 0] = 1.0
        self.payload = nn.Parameter(
            torch.randn(vocab, spec.atoms, self.value_channels)
            / math.sqrt(self.value_channels)
        )

    def angles(self) -> Tensor:
        if self.learned_angles is None:
            return self.identity_angle
        return torch.cat((self.identity_angle, self.learned_angles), dim=-1)

    def complex_moments(self, address_shift: Tensor | float = 0.0) -> Tensor:
        angle = self.angles() + torch.as_tensor(
            address_shift, device=self.identity_angle.device
        )
        harmonic = torch.arange(self.moments, device=angle.device, dtype=angle.dtype)
        phase = torch.polar(
            torch.ones(*angle.shape, self.moments, device=angle.device),
            angle[..., None] * harmonic,
        )
        weight = torch.softmax(self.atom_logits, dim=-1)
        return torch.einsum(
            "va,vak,vac->vkc",
            weight.to(phase.dtype),
            phase,
            self.payload.to(phase.dtype),
        )

    def table(self, address_shift: Tensor | float = 0.0) -> Tensor:
        return torch.view_as_real(self.complex_moments(address_shift)).flatten(-3)

    def forward(self, tokens: Tensor) -> Tensor:
        return self.table()[tokens]


class PhaseMomentTokenCodec(TokenCodec):
    def __init__(
        self, vocab: int, d_model: int, spec: PhaseMomentTokenCodecSpec
    ) -> None:
        super().__init__()
        self.spec = spec
        self.measure = PhaseMomentMeasure(vocab, d_model, spec.measure)
        self.logit_scale = nn.Parameter(
            torch.tensor(math.log(spec.initial_logit_scale))
        )

    def forward(self, encoding_input: TokenEncodingInput) -> ComplexPolarTensor:
        base = self.measure(encoding_input.byte_ids)
        return ComplexPolarTensor.from_paired_real(
            apply_phase_lane_layout(base, encoding_input, self.spec.layout)
        )

    def decode(self, readout: TokenReadoutState) -> Tensor:
        prototypes = F.normalize(self.measure.table(), dim=-1)
        normalized_hidden = F.normalize(readout.normalized_hidden, dim=-1)
        scale = self.logit_scale.exp().clamp(max=100.0)
        return scale * normalized_hidden @ prototypes.T

    def diagnostics(self) -> dict[str, float]:
        return {"final_logit_scale": float(self.logit_scale.exp().detach())}


class QuadrantBitTokenCodec(TokenCodec):
    """Encode every byte bit as either 1 or i, replicated across complex lanes.

    The byte phases are confined to [0, pi/2].  A positional layout may then
    apply an unconstrained unitary rotation; clamping the resulting latent
    phase would destroy the group action.
    """

    prototype_table: Tensor

    def __init__(
        self, vocab: int, d_model: int, spec: QuadrantBitTokenCodecSpec
    ) -> None:
        super().__init__()
        if vocab != 256:
            raise ValueError("quadrant-bit codec requires the complete byte alphabet")
        complex_width = d_model // 2
        if d_model % 2 or complex_width % 8:
            raise ValueError("quadrant-bit width must contain whole eight-bit replicas")
        if isinstance(spec.layout, SplitReferencePhaseLayout) and complex_width % 16:
            raise ValueError(
                "split-reference quadrant bits require whole-byte replicas in each half"
            )
        self.spec = spec
        byte_ids = torch.arange(vocab, dtype=torch.long)[:, None]
        bit_indices = torch.arange(8, dtype=torch.long)[None, :]
        bits = ((byte_ids >> bit_indices) & 1).to(torch.float32)
        unit_bits = torch.complex(1.0 - bits, bits)
        replicas = complex_width // 8
        table = complex_to_paired_real(unit_bits.repeat(1, replicas))
        self.register_buffer("prototype_table", table)
        self.logit_scale = nn.Parameter(
            torch.tensor(math.log(spec.initial_logit_scale))
        )

    def forward(self, encoding_input: TokenEncodingInput) -> ComplexPolarTensor:
        base = self.prototype_table[encoding_input.byte_ids]
        return ComplexPolarTensor.from_paired_real(
            apply_phase_lane_layout(base, encoding_input, self.spec.layout)
        )

    def decode(self, readout: TokenReadoutState) -> Tensor:
        prototypes = F.normalize(self.prototype_table, dim=-1)
        normalized_hidden = F.normalize(readout.normalized_hidden, dim=-1)
        scale = self.logit_scale.exp().clamp(max=100.0)
        return scale * normalized_hidden @ prototypes.T

    def diagnostics(self) -> dict[str, float]:
        return {"final_logit_scale": float(self.logit_scale.exp().detach())}


def load_etf16_codebook(path: Path, vocab: int) -> Tensor:
    if vocab != 256:
        raise ValueError("ETF16 codebook requires the complete byte alphabet")
    source = path.read_bytes()
    actual_sha3 = hashlib.sha3_256(source).hexdigest()
    if actual_sha3 != KNOWN_ETF_SHA3_256:
        raise RuntimeError(f"known ETF source hash mismatch: {actual_sha3}")
    source_dimension = 16
    values = tuple(float(value) for value in source.decode("utf-8").splitlines())
    expected_values = 2 * vocab * source_dimension
    if len(values) != expected_values:
        raise ValueError(
            f"known ETF has {len(values)} scalars; expected {expected_values}"
        )
    flat = torch.tensor(values, dtype=torch.float32)
    component_count = vocab * source_dimension
    real = flat[:component_count].reshape(vocab, source_dimension)
    imaginary = flat[component_count:].reshape(vocab, source_dimension)
    codebook = torch.complex(real, imaginary)
    norm = codebook.abs().square().sum(dim=-1, keepdim=True).sqrt()
    normalized = codebook / norm
    gram = normalized.conj() @ normalized.T
    mask = ~torch.eye(vocab, dtype=torch.bool)
    squared_affinity_error = float((gram.abs().square()[mask] - 1.0 / 17.0).abs().max())
    if squared_affinity_error > 2e-5:
        raise ValueError(
            f"known ETF violates its 1/17 affinity law by {squared_affinity_error}"
        )
    return normalized


class Etf16Context32TokenCodec(TokenCodec):
    """Exact byte ETF plus equal-energy, heterogeneous context phase lanes."""

    semantic_codebook: Tensor
    decode_prototypes: Tensor
    context_log_radial_gains: nn.Parameter | None

    def __init__(
        self, vocab: int, d_model: int, spec: Etf16Context32TokenCodecSpec
    ) -> None:
        super().__init__()
        if d_model != 96:
            raise ValueError("ETF16/context32 codec requires 48 complex lanes")
        self.spec = spec
        semantic = load_etf16_codebook(spec.source_path, vocab)
        self.register_buffer("semantic_codebook", semantic)
        zero_context = torch.zeros(vocab, 32, dtype=semantic.dtype)
        decode_complex = torch.cat((semantic, zero_context), dim=-1)
        self.register_buffer(
            "decode_prototypes", complex_to_paired_real(decode_complex)
        )
        self.logit_scale = nn.Parameter(
            torch.tensor(math.log(spec.initial_logit_scale))
        )
        if isinstance(spec.radial_gains, LearnedContextRadialGains):
            self.context_log_radial_gains = nn.Parameter(torch.zeros(4))
        else:
            self.register_parameter("context_log_radial_gains", None)

    def active_factor_mask(self) -> Tensor:
        return torch.tensor(
            tuple(self.spec.arm.is_active(factor) for factor in CONTEXT_FACTOR_ORDER),
            device=self.semantic_codebook.device,
            dtype=self.semantic_codebook.real.dtype,
        )

    def factor_radial_gains(self) -> Tensor:
        parameter = self.context_log_radial_gains
        if parameter is None:
            return torch.ones(
                4,
                device=self.semantic_codebook.device,
                dtype=self.semantic_codebook.real.dtype,
            )
        learned = parameter.exp()
        active = self.active_factor_mask()
        return 1.0 + active * (learned - 1.0)

    def radial_gain_penalty(self) -> Tensor | None:
        spec = self.spec.radial_gains
        parameter = self.context_log_radial_gains
        if not isinstance(spec, LearnedContextRadialGains):
            return None
        if parameter is None:
            raise AssertionError("learned context gains lack their parameter")
        active = self.active_factor_mask().bool()
        selected = torch.tensor(
            tuple(
                factor in spec.regularized_factors for factor in CONTEXT_FACTOR_ORDER
            ),
            device=parameter.device,
            dtype=torch.bool,
        )
        penalized = active & selected
        if not bool(penalized.any()):
            return parameter.sum() * 0.0
        active_gains = parameter.exp()[penalized]
        return spec.l2_coefficient * active_gains.square().mean()

    def context_code(self, encoding_input: TokenEncodingInput) -> Tensor:
        shape = (*encoding_input.byte_ids.shape, 32)
        if encoding_input.coordinates.shape[-1] < 4:
            raise ValueError("typed context requires paragraph, line, and position")
        dtype = self.semantic_codebook.real.dtype
        position = encoding_input.coordinates[..., 3].to(dtype)
        line = encoding_input.coordinates[..., 2].to(dtype)
        paragraph = encoding_input.coordinates[..., 1].to(dtype)
        position_harmonics = torch.arange(1, 9, device=position.device, dtype=dtype)
        line_harmonics = torch.arange(1, 5, device=line.device, dtype=dtype)
        paragraph_harmonics = torch.arange(1, 5, device=paragraph.device, dtype=dtype)
        angles = torch.cat(
            (
                TAU * position[..., None] * position_harmonics / 257.0,
                TAU * line[..., None] * line_harmonics / 193.0,
                TAU * paragraph[..., None] * paragraph_harmonics / 97.0,
                (math.pi / 2.0) * encoding_input.flags.to(dtype),
                torch.zeros(*position.shape, 8, device=position.device, dtype=dtype),
            ),
            dim=-1,
        )
        if angles.shape != shape:
            raise AssertionError(
                f"context lane plan produced {angles.shape} != {shape}"
            )
        gate = torch.tensor(
            self.spec.arm.lane_gate(), device=angles.device, dtype=angles.dtype
        )
        angles = angles * gate
        factor_gains = self.factor_radial_gains()
        lane_gains = torch.cat(
            (
                factor_gains[0].expand(8),
                factor_gains[1].expand(4),
                factor_gains[2].expand(4),
                factor_gains[3].expand(8),
                torch.ones(8, device=angles.device, dtype=angles.dtype),
            )
        )
        return (
            torch.polar(torch.ones_like(angles), angles)
            * lane_gains.to(angles.device)
            / math.sqrt(32.0)
        )

    def forward(self, encoding_input: TokenEncodingInput) -> ComplexPolarTensor:
        semantic = self.semantic_codebook[encoding_input.byte_ids]
        context = self.context_code(encoding_input)
        code = torch.cat((semantic, context), dim=-1) / math.sqrt(2.0)
        return ComplexPolarTensor.from_complex(code)

    def decode(self, readout: TokenReadoutState) -> Tensor:
        prototypes = F.normalize(self.decode_prototypes, dim=-1)
        normalized_hidden = F.normalize(readout.normalized_hidden, dim=-1)
        scale = self.logit_scale.exp().clamp(max=100.0)
        return scale * normalized_hidden @ prototypes.T

    def diagnostics(self) -> dict[str, float]:
        diagnostics = {"final_logit_scale": float(self.logit_scale.exp().detach())}
        gains = self.factor_radial_gains().detach()
        diagnostics.update(
            {
                f"final_{factor}_radial_gain": float(gains[index])
                for index, factor in enumerate(CONTEXT_FACTOR_ORDER)
            }
        )
        return diagnostics


def phase_characters(values: Tensor, modulus: int, harmonics: int) -> Tensor:
    """Zero-anchored unitary characters for integer half-open phase cells."""
    if modulus <= 1 or harmonics <= 0:
        raise ValueError("phase-character modulus and harmonic count must be positive")
    dtype = (
        torch.float32
        if values.dtype not in {torch.float32, torch.float64}
        else values.dtype
    )
    frequencies = torch.arange(1, harmonics + 1, device=values.device, dtype=dtype)
    angles = TAU * values.to(dtype)[..., None] * frequencies / float(modulus)
    return torch.polar(torch.ones_like(angles), angles)


class Etf16NestedContextTokenCodec(TokenCodec):
    """ETF bytes plus independent sequence and nested provenance phase banks."""

    semantic_codebook: Tensor
    decode_prototypes: Tensor
    paragraph_97_codebook: Tensor
    paragraph_101_codebook: Tensor
    line_codebook: Tensor
    byte_codebook: Tensor

    def __init__(
        self, vocab: int, d_model: int, spec: Etf16NestedContextTokenCodecSpec
    ) -> None:
        super().__init__()
        if d_model != 96:
            raise ValueError("ETF16/nested-context codec requires 48 complex lanes")
        self.spec = spec
        semantic = load_etf16_codebook(spec.source_path, vocab)
        self.register_buffer("semantic_codebook", semantic)
        zero_context = torch.zeros(vocab, 32, dtype=semantic.dtype)
        self.register_buffer(
            "decode_prototypes",
            complex_to_paired_real(torch.cat((semantic, zero_context), dim=-1)),
        )
        self.register_buffer(
            "paragraph_97_codebook",
            phase_characters(
                torch.arange(PARAGRAPH_CRT_MODULI[0]),
                PARAGRAPH_CRT_MODULI[0],
                2,
            ),
        )
        self.register_buffer(
            "paragraph_101_codebook",
            phase_characters(
                torch.arange(PARAGRAPH_CRT_MODULI[1]),
                PARAGRAPH_CRT_MODULI[1],
                2,
            ),
        )
        self.register_buffer(
            "line_codebook",
            phase_characters(torch.arange(LINE_LOCAL_MODULUS), LINE_LOCAL_MODULUS, 4),
        )
        self.register_buffer(
            "byte_codebook",
            phase_characters(torch.arange(BYTE_LOCAL_MODULUS), BYTE_LOCAL_MODULUS, 8),
        )
        self.logit_scale = nn.Parameter(
            torch.tensor(math.log(spec.initial_logit_scale))
        )

    def provenance_codebooks(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        return (
            self.paragraph_97_codebook,
            self.paragraph_101_codebook,
            self.line_codebook,
            self.byte_codebook,
        )

    def context_code(self, encoding_input: TokenEncodingInput) -> Tensor:
        provenance = encoding_input.provenance
        sequence = encoding_input.sequence_arrival
        if provenance is None or sequence is None:
            raise ValueError("nested context requires provenance and sequence arrival")
        sequence_banks = tuple(
            phase_characters(sequence.ordinal, modulus, 2)
            for modulus in PROSE_SEQUENCE_RELATION_MODULI
        )
        paragraph_banks = (
            self.paragraph_97_codebook[
                provenance.paragraph.remainder(PARAGRAPH_CRT_MODULI[0])
            ],
            self.paragraph_101_codebook[
                provenance.paragraph.remainder(PARAGRAPH_CRT_MODULI[1])
            ],
        )
        line_bank = self.line_codebook[
            provenance.line_within_paragraph.remainder(LINE_LOCAL_MODULUS)
        ]
        flag_angles = (math.pi / 2.0) * encoding_input.flags.to(
            self.semantic_codebook.real.dtype
        )
        flag_bank = torch.polar(torch.ones_like(flag_angles), flag_angles)
        byte_bank = self.byte_codebook[
            provenance.byte_within_line.remainder(BYTE_LOCAL_MODULUS)
        ]
        context = torch.cat(
            (*sequence_banks, *paragraph_banks, line_bank, flag_bank, byte_bank),
            dim=-1,
        )
        expected_shape = (*encoding_input.byte_ids.shape, 32)
        if context.shape != expected_shape:
            raise AssertionError(
                f"nested context produced {context.shape} != {expected_shape}"
            )
        return context / math.sqrt(32.0)

    def forward(self, encoding_input: TokenEncodingInput) -> ComplexPolarTensor:
        semantic = self.semantic_codebook[encoding_input.byte_ids]
        context = self.context_code(encoding_input)
        return ComplexPolarTensor.from_complex(
            torch.cat((semantic, context), dim=-1) / math.sqrt(2.0)
        )

    def decode(self, readout: TokenReadoutState) -> Tensor:
        prototypes = F.normalize(self.decode_prototypes, dim=-1)
        normalized_hidden = F.normalize(readout.normalized_hidden, dim=-1)
        return (
            self.logit_scale.exp().clamp(max=100.0) * normalized_hidden @ prototypes.T
        )

    def diagnostics(self) -> dict[str, float]:
        return {"final_logit_scale": float(self.logit_scale.exp().detach())}


class ProjectivePhaseMomentTokenCodec(TokenCodec):
    def __init__(
        self,
        vocab: int,
        d_model: int,
        spec: ProjectivePhaseMomentTokenCodecSpec,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.measure = PhaseMomentMeasure(vocab, d_model, spec.measure)
        self.log_affinity_scale = nn.Parameter(
            torch.tensor(math.log(spec.initial_affinity_scale))
        )
        magnitude_power = spec.magnitude_power
        initial_power = (
            magnitude_power.value
            if isinstance(magnitude_power, FixedMagnitudePower)
            else magnitude_power.initial_value
        )
        self.magnitude_power = nn.Parameter(
            torch.tensor(initial_power),
            requires_grad=isinstance(magnitude_power, LearnedMagnitudePower),
        )

    def forward(self, encoding_input: TokenEncodingInput) -> ComplexPolarTensor:
        base = self.measure(encoding_input.byte_ids)
        return ComplexPolarTensor.from_paired_real(
            apply_phase_lane_layout(base, encoding_input, self.spec.layout)
        )

    def decode(self, readout: TokenReadoutState) -> Tensor:
        hidden = ProjectiveTokenState.from_paired_real(
            readout.normalized_hidden, readout.log_rms_magnitude
        )
        prototypes = ProjectiveTokenState.from_paired_real(self.measure.table())
        affinity = fubini_study_affinity(hidden, prototypes)
        log_magnitude_gate = (self.magnitude_power * hidden.log_magnitude).clamp(
            min=-4.0, max=4.0
        )
        affinity_scale = self.log_affinity_scale.exp().clamp(max=10_000.0)
        return affinity_scale * log_magnitude_gate.exp() * affinity

    def diagnostics(self) -> dict[str, float]:
        return {
            "final_affinity_scale": float(self.log_affinity_scale.exp().detach()),
            "final_magnitude_power": float(self.magnitude_power.detach()),
        }


@dataclass(frozen=True)
class ProvenanceForecast:
    paragraph_97_logits: Tensor
    paragraph_101_logits: Tensor
    line_logits: Tensor
    byte_logits: Tensor
    paragraph_97_moment: Tensor
    paragraph_101_moment: Tensor
    line_moment: Tensor
    byte_moment: Tensor


@dataclass(frozen=True)
class CoordinateForecastLoss:
    paragraph: Tensor
    line: Tensor
    byte: Tensor
    total: Tensor


def provenance_forecast_loss(
    forecast: ProvenanceForecast,
    target: SourceProvenance,
    score_mask: Tensor | None = None,
) -> CoordinateForecastLoss:
    mask = (
        torch.ones_like(target.paragraph, dtype=torch.bool)
        if score_mask is None
        else score_mask
    )
    if mask.shape != target.paragraph.shape or mask.dtype != torch.bool:
        raise ValueError("forecast score mask must be boolean and target-shaped")

    def residue_loss(logits: Tensor, values: Tensor, modulus: int) -> Tensor:
        losses = F.cross_entropy(
            logits.flatten(0, -2),
            values.remainder(modulus).flatten(),
            reduction="none",
        ).reshape_as(values)
        return masked_token_mean(losses, mask)

    paragraph_97 = residue_loss(
        forecast.paragraph_97_logits, target.paragraph, PARAGRAPH_CRT_MODULI[0]
    )
    paragraph_101 = residue_loss(
        forecast.paragraph_101_logits, target.paragraph, PARAGRAPH_CRT_MODULI[1]
    )
    paragraph = (paragraph_97 + paragraph_101) / 2.0
    line = residue_loss(
        forecast.line_logits, target.line_within_paragraph, LINE_LOCAL_MODULUS
    )
    byte = residue_loss(
        forecast.byte_logits, target.byte_within_line, BYTE_LOCAL_MODULUS
    )
    total = (paragraph + line + byte) / 3.0
    return CoordinateForecastLoss(paragraph, line, byte, total)


class NestedProvenanceForecaster(nn.Module):
    """Tied phase-codebook posterior over an H-step provenance cell."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.query = nn.Linear(d_model, 32, bias=True)
        self.log_temperatures = nn.Parameter(torch.zeros(4))
        self.apply(initialize_projection)

    def _bank(
        self, query: Tensor, codebook: Tensor, temperature: Tensor
    ) -> tuple[Tensor, Tensor]:
        query_norm = floored_sqrt_from_squared_norm(
            query.abs().square().sum(dim=-1, keepdim=True)
        )
        safe_query = query / query_norm
        logits = (
            temperature.exp().clamp(max=100.0)
            * torch.einsum("...k,mk->...m", safe_query, codebook.conj()).real
            / math.sqrt(query.shape[-1])
        )
        probabilities = logits.softmax(dim=-1).to(codebook.dtype)
        return logits, probabilities @ codebook

    def forward(
        self,
        hidden: Tensor,
        codebooks: tuple[Tensor, Tensor, Tensor, Tensor],
    ) -> ProvenanceForecast:
        paragraph_97_codebook, paragraph_101_codebook, line_codebook, byte_codebook = (
            codebooks
        )
        complex_query = paired_real_to_complex(self.query(hidden))
        paragraph_97_query, paragraph_101_query, line_query, byte_query = torch.split(
            complex_query, [2, 2, 4, 8], dim=-1
        )
        paragraph_97_logits, paragraph_97_moment = self._bank(
            paragraph_97_query, paragraph_97_codebook, self.log_temperatures[0]
        )
        paragraph_101_logits, paragraph_101_moment = self._bank(
            paragraph_101_query, paragraph_101_codebook, self.log_temperatures[1]
        )
        line_logits, line_moment = self._bank(
            line_query, line_codebook, self.log_temperatures[2]
        )
        byte_logits, byte_moment = self._bank(
            byte_query, byte_codebook, self.log_temperatures[3]
        )
        return ProvenanceForecast(
            paragraph_97_logits,
            paragraph_101_logits,
            line_logits,
            byte_logits,
            paragraph_97_moment,
            paragraph_101_moment,
            line_moment,
            byte_moment,
        )


def derive_named_initialization_seed(root_seed: int, module_name: str) -> int:
    if root_seed < 0 or root_seed >= 1 << 63:
        raise ValueError("initialization root must be a nonnegative 63-bit integer")
    digest = hashlib.sha3_256(
        b"phase-transformer-named-initialization/v1\0"
        + root_seed.to_bytes(8, "little")
        + b"\0"
        + module_name.encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


def initialize_named_backbone_modules(
    root: nn.Module, root_seed: int, prefix: str
) -> None:
    """Make common module initialization independent of optional neighbors."""
    named_modules = cast(Iterator[tuple[str, nn.Module]], root.named_modules())
    for name, module in named_modules:
        if not name:
            continue
        seed_torch(derive_named_initialization_seed(root_seed, f"{prefix}.{name}"))
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.reset_parameters()
            initialize_projection(module)
        elif isinstance(module, (PhaseCoupling, ComplexLinear, ReferenceGaugeReadout)):
            module.reset_parameters()
        elif isinstance(module, (CoordinateModulatedAttention, PolarNativeAttention)):
            rotation_basis = module.rotation_basis
            if rotation_basis is not None:
                nn.init.normal_(
                    rotation_basis,
                    std=1.0 / math.sqrt(module.relation.width),
                )


class CausalByteTransformer(nn.Module):
    """Small causal transformer with typed coordinate operators in every layer."""

    token_codec: TokenCodec

    def __init__(
        self,
        config: ExperimentConfig,
        kind: ModelKind,
        codec_seed: int,
        transformer_seed: int,
        token_codec_spec: TokenCodecSpec = REAL_TOKEN_CODEC_SPEC,
        block_transport_spec: BlockTransportSpec = TENSOR_BLOCK_TRANSPORT,
        coordinate_forecast_mode: CoordinateForecastMode = "none",
        forecast_seed: int | None = None,
    ) -> None:
        super().__init__()
        if kind not in MODEL_KINDS:
            raise ValueError(kind)
        relation_kind = relation_kind_for(kind)
        self.config = config
        self.kind = kind
        self.token_codec_spec = token_codec_spec
        self.block_transport_spec = block_transport_spec
        self.coordinate_forecast_mode = coordinate_forecast_mode
        nested_context = isinstance(token_codec_spec, Etf16NestedContextTokenCodecSpec)
        if nested_context != (coordinate_forecast_mode != "none"):
            raise ValueError(
                "nested context and coordinate forecast mode must be selected together"
            )
        if nested_context and not isinstance(
            block_transport_spec, TensorBlockTransport
        ):
            raise ValueError(
                "v12 nested forecast initially supports tensor blocks only"
            )
        if nested_context and forecast_seed is None:
            raise ValueError("nested forecast requires an independently derived seed")
        seed_torch(codec_seed)
        if isinstance(token_codec_spec, RealTokenCodecSpec):
            self.token_codec = RealTiedTokenCodec(256, config.d_model)
        elif isinstance(token_codec_spec, PhaseMomentTokenCodecSpec):
            self.token_codec = PhaseMomentTokenCodec(
                256, config.d_model, token_codec_spec
            )
        elif isinstance(token_codec_spec, QuadrantBitTokenCodecSpec):
            self.token_codec = QuadrantBitTokenCodec(
                256, config.d_model, token_codec_spec
            )
        elif isinstance(token_codec_spec, Etf16Context32TokenCodecSpec):
            self.token_codec = Etf16Context32TokenCodec(
                256, config.d_model, token_codec_spec
            )
        elif isinstance(token_codec_spec, Etf16NestedContextTokenCodecSpec):
            self.token_codec = Etf16NestedContextTokenCodec(
                256, config.d_model, token_codec_spec
            )
        else:
            self.token_codec = ProjectivePhaseMomentTokenCodec(
                256, config.d_model, token_codec_spec
            )
        self.token_codec.apply(initialize_projection)
        seed_torch(transformer_seed)
        self.relation = RelationFeatures(config, relation_kind, transformer_seed)
        rotate = kind in {"phase_rotate", "phase_coupled_rotate", "random_rotate"}
        nonlinear_phase = kind in {"phase_coupled", "phase_coupled_rotate"}
        if isinstance(
            block_transport_spec,
            (
                NativePolarBlockTransport,
                ParameterMatchedNativePolarBlockTransport,
            ),
        ):
            if isinstance(
                block_transport_spec, ParameterMatchedNativePolarBlockTransport
            ):
                native_widths = exact_matched_native_polar_widths(
                    config,
                    nonlinear_phase=nonlinear_phase,
                    rotate_values=rotate,
                )
            else:
                residual_complex_width = config.d_model // 2
                native_widths = NativePolarWidths(
                    residual_complex_width,
                    residual_complex_width,
                    config.ff_mult * residual_complex_width,
                )
            self.native_widths: NativePolarWidths | None = native_widths
            self.blocks = nn.ModuleList(
                [
                    PolarNativeBlock(
                        config,
                        self.relation,
                        rotate,
                        causal=True,
                        nonlinear_phase=nonlinear_phase,
                        attention_complex_width=native_widths.attention_complex,
                        feed_forward_hidden_width=(native_widths.feed_forward_complex),
                    )
                    for _ in range(config.layers)
                ]
            )
            self.norm = nn.Identity()
            self.polar_norm: PolarRMSNorm | None = PolarRMSNorm(config.d_model // 2)
            self.final_gauge: DiagonalUnitaryGauge | None = (
                DiagonalUnitaryGauge(config.d_model // 2)
                if isinstance(
                    block_transport_spec,
                    ParameterMatchedNativePolarBlockTransport,
                )
                else None
            )
        else:
            self.native_widths = None
            magnitude_transport = not isinstance(
                block_transport_spec, TensorBlockTransport
            )
            self.blocks = nn.ModuleList(
                [
                    Block(
                        config,
                        self.relation,
                        rotate,
                        causal=True,
                        nonlinear_phase=nonlinear_phase,
                        magnitude_conditioned_residuals=magnitude_transport,
                    )
                    for _ in range(config.layers)
                ]
            )
            self.norm = nn.RMSNorm(config.d_model)
            self.polar_norm = None
            self.final_gauge = None
        initialize_named_backbone_modules(self.relation, transformer_seed, "relation")
        initialize_named_backbone_modules(self.blocks, transformer_seed, "blocks")
        if nested_context:
            seed_torch(cast(int, forecast_seed))
            self.provenance_forecaster: NestedProvenanceForecaster | None = (
                NestedProvenanceForecaster(config.d_model)
            )
        else:
            self.provenance_forecaster = None

    def _encoding_and_relation(
        self, batch: ProseBatch
    ) -> tuple[TokenEncodingInput, Tensor | AttentionCoordinates]:
        if isinstance(self.token_codec, Etf16NestedContextTokenCodec):
            if batch.source_provenance is None or batch.sequence_arrival is None:
                raise ValueError("nested model received a legacy prose batch")
            return (
                TokenEncodingInput(
                    batch.tokens,
                    batch.coords,
                    batch.flags,
                    batch.source_provenance,
                    batch.sequence_arrival,
                ),
                AttentionCoordinates(batch.sequence_arrival, batch.source_provenance),
            )
        return TokenEncodingInput(batch.tokens, batch.coords, batch.flags), batch.coords

    def forward(self, batch: ProseBatch) -> Tensor:
        if self.provenance_forecaster is not None:
            logits, _ = self.forward_with_coordinate_forecast(batch)
            return logits
        encoding_input, relation_coordinates = self._encoding_and_relation(batch)
        if isinstance(self.block_transport_spec, TensorBlockTransport):
            state = self.token_codec(encoding_input)
            for block in self.blocks:
                if not isinstance(block, Block):
                    raise TypeError("causal transformer contains a non-Block module")
                x = block(state.to_paired_real(), relation_coordinates)
                state = ComplexPolarTensor.from_paired_real(x)
            x = state.to_paired_real()
        elif isinstance(
            self.block_transport_spec,
            (
                NativePolarBlockTransport,
                ParameterMatchedNativePolarBlockTransport,
            ),
        ):
            state = self.token_codec(encoding_input)
            for block in self.blocks:
                if not isinstance(block, PolarNativeBlock):
                    raise TypeError(
                        "native polar transformer contains a non-polar block"
                    )
                state = block(state, relation_coordinates)
            if self.polar_norm is None:
                raise RuntimeError("native polar transformer lacks its final norm")
            normalized_state = self.polar_norm(state)
            if self.final_gauge is not None:
                normalized_state = self.final_gauge(normalized_state)
            readout = TokenReadoutState.from_hidden(
                state.to_paired_real(), normalized_state.to_paired_real()
            )
            return self.token_codec.decode(readout)
        else:
            logits, _ = self.forward_with_block_traces(batch)
            return logits
        readout = TokenReadoutState.from_hidden(x, self.norm(x))
        return self.token_codec.decode(readout)

    def forward_with_coordinate_forecast(
        self, batch: ProseBatch
    ) -> tuple[Tensor, ProvenanceForecast]:
        forecaster = self.provenance_forecaster
        if forecaster is None:
            raise TypeError("model has no provenance forecaster")
        if not isinstance(self.block_transport_spec, TensorBlockTransport):
            raise TypeError("nested provenance forecast requires tensor transport")
        encoding_input, relation_coordinates = self._encoding_and_relation(batch)
        state = self.token_codec(encoding_input)
        forecast: ProvenanceForecast | None = None
        for layer, block in enumerate(self.blocks):
            if not isinstance(block, Block):
                raise TypeError("causal transformer contains a non-Block module")
            hidden = block(state.to_paired_real(), relation_coordinates)
            state = ComplexPolarTensor.from_paired_real(hidden)
            if layer == 0:
                forecast_hidden = (
                    hidden
                    if self.coordinate_forecast_mode == "auxiliary_forecast"
                    else hidden.detach()
                )
                if not isinstance(self.token_codec, Etf16NestedContextTokenCodec):
                    raise AssertionError("provenance forecaster lacks its tied codec")
                forecast = forecaster(
                    forecast_hidden, self.token_codec.provenance_codebooks()
                )
        if forecast is None:
            raise AssertionError("provenance forecast requires at least one block")
        paired = state.to_paired_real()
        readout = TokenReadoutState.from_hidden(paired, self.norm(paired))
        return self.token_codec.decode(readout), forecast

    def forward_with_block_traces(
        self, batch: ProseBatch
    ) -> tuple[Tensor, tuple[PolarBlockTrace, ...]]:
        if isinstance(
            self.block_transport_spec,
            (
                TensorBlockTransport,
                NativePolarBlockTransport,
                ParameterMatchedNativePolarBlockTransport,
            ),
        ):
            raise TypeError(f"{self.block_transport_spec.kind} has no magnitude trace")
        encoding_input, relation_coordinates = self._encoding_and_relation(batch)
        token_state = self.token_codec(encoding_input)
        state = PolarHiddenState.from_paired_real(token_state.to_paired_real())
        observe = isinstance(self.block_transport_spec, ObservedMagnitudeTransport)
        traces: list[PolarBlockTrace] = []
        for block in self.blocks:
            if not isinstance(block, Block):
                raise TypeError("causal transformer contains a non-Block module")
            state, trace = block.forward_polar_with_trace(
                state, relation_coordinates, observe
            )
            traces.append(trace)
        x = state.to_paired_real()
        readout = TokenReadoutState.from_hidden(x, self.norm(x))
        return self.token_codec.decode(readout), tuple(traces)

    def block_transport_diagnostics(self) -> list[dict[str, object]]:
        diagnostics: list[dict[str, object]] = []
        for layer, block in enumerate(self.blocks):
            if isinstance(block, PolarNativeBlock):
                diagnostics.append(
                    {
                        "layer": layer,
                        "attention_complex_width": (
                            block.attention.attention_complex_width
                        ),
                        "feed_forward_hidden_complex_width": (
                            block.feed_forward.hidden_width
                        ),
                    }
                )
                continue
            if not isinstance(block, Block):
                raise TypeError("causal transformer contains an unknown block module")
            if block.residual_scale is not None:
                diagnostics.append(
                    {"layer": layer, **block.residual_scale.diagnostics()}
                )
        return diagnostics


@torch.no_grad()
def evaluate(
    model: CoordinateTransformer,
    config: ExperimentConfig,
    combinations: Tensor,
    batches: int,
    batch_size: int,
    device: torch.device,
    seed: int,
) -> dict[str, float]:
    model.eval()
    generator = make_generator(device, seed)
    total = 0
    correct = 0
    losses: list[float] = []
    for _ in range(batches):
        batch = sample_batch(config, combinations, batch_size, device, generator)
        logits = model(batch)
        losses.append(float(F.cross_entropy(logits, batch.target)))
        correct += int(logits.argmax(dim=-1).eq(batch.target).sum())
        total += batch_size
    return {"loss": sum(losses) / len(losses), "accuracy": correct / total}


def train_model(
    kind: ModelKind,
    config: ExperimentConfig,
    train_combos: Tensor,
    test_combos: Tensor,
    root: str,
    device: torch.device,
    steps: int,
    batch_size: int,
    eval_batches: int,
) -> dict[str, object]:
    init_seed = derive_seed(root, f"model/{kind}")
    seed_torch(init_seed)
    model = CoordinateTransformer(config, kind, init_seed).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    train_generator = make_generator(device, derive_seed(root, "paired/train-batches"))
    initial = evaluate(
        model,
        config,
        test_combos,
        max(2, eval_batches // 4),
        batch_size,
        device,
        derive_seed(root, "paired/initial-eval"),
    )
    curve: list[dict[str, int | float]] = []
    training_seconds = 0.0
    for step in range(1, steps + 1):
        step_started = synchronized_perf_counter(device)
        model.train()
        batch = sample_batch(config, train_combos, batch_size, device, train_generator)
        logits = model(batch)
        loss = F.cross_entropy(logits, batch.target)
        optimizer.zero_grad(set_to_none=True)
        backward_scalar(loss)
        grad_norm = float(nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        if not math.isfinite(grad_norm):
            raise FloatingPointError(f"{kind}: non-finite gradient at step {step}")
        step_optimizer(optimizer)
        training_seconds += synchronized_perf_counter(device) - step_started
        if step == 1 or step % 25 == 0 or step == steps:
            curve.append(
                {
                    "step": step,
                    "train_loss": float(loss.detach()),
                    "gradient_norm": grad_norm,
                }
            )
    elapsed = training_seconds
    train_eval = evaluate(
        model,
        config,
        train_combos,
        eval_batches,
        batch_size,
        device,
        derive_seed(root, "paired/train-eval"),
    )
    heldout_eval = evaluate(
        model,
        config,
        test_combos,
        eval_batches,
        batch_size,
        device,
        derive_seed(root, "paired/heldout-eval"),
    )
    return {
        "model": kind,
        "parameters": trainable_parameter_count(model),
        "steps": steps,
        "seconds": elapsed,
        "steps_per_second": steps / elapsed,
        "initial_heldout": initial,
        "train": train_eval,
        "heldout_combinations": heldout_eval,
        "curve": curve,
    }


@dataclass(slots=True)
class _ProvenanceForecastAccumulator:
    forecast_horizon: int
    loss_sums: Tensor
    correct: Tensor
    innovations: Tensor
    innovation_correct: Tensor
    continuation_correct: Tensor
    predicted_innovations: Tensor
    innovation_true_positives: Tensor
    entropy_sum: float
    lane_radius_sum: float
    lane_radius_count: int
    token_count: int

    @classmethod
    def create(cls, forecast_horizon: int) -> _ProvenanceForecastAccumulator:
        if forecast_horizon < 1:
            raise ValueError("forecast horizon must be positive")
        return cls(
            forecast_horizon=forecast_horizon,
            loss_sums=torch.zeros(4, dtype=torch.float64),
            correct=torch.zeros(3, dtype=torch.float64),
            innovations=torch.zeros(3, dtype=torch.float64),
            innovation_correct=torch.zeros(3, dtype=torch.float64),
            continuation_correct=torch.zeros(3, dtype=torch.float64),
            predicted_innovations=torch.zeros(3, dtype=torch.float64),
            innovation_true_positives=torch.zeros(3, dtype=torch.float64),
            entropy_sum=0.0,
            lane_radius_sum=0.0,
            lane_radius_count=0,
            token_count=0,
        )

    def add(
        self,
        forecast: ProvenanceForecast,
        target: SourceProvenance,
        source: SourceProvenance,
        score_mask: Tensor,
    ) -> None:
        losses = provenance_forecast_loss(forecast, target, score_mask)
        count = int(score_mask.sum())
        self.loss_sums += (
            torch.tensor(
                (
                    float(losses.total),
                    float(losses.paragraph),
                    float(losses.line),
                    float(losses.byte),
                ),
                dtype=torch.float64,
            )
            * count
        )
        paragraph_97 = forecast.paragraph_97_logits.argmax(dim=-1)
        paragraph_101 = forecast.paragraph_101_logits.argmax(dim=-1)
        paragraph_prediction = paragraph_97 + PARAGRAPH_CRT_MODULI[0] * (
            (paragraph_101 - paragraph_97) * 25
        ).remainder(PARAGRAPH_CRT_MODULI[1])
        predicted = SourceProvenance(
            torch.stack(
                (
                    paragraph_prediction,
                    forecast.line_logits.argmax(dim=-1),
                    forecast.byte_logits.argmax(dim=-1),
                ),
                dim=-1,
            )
        )
        exact_masks = hierarchical_path_exact_masks(predicted, target)
        innovation_masks = hierarchical_innovation_masks(
            source, target, self.forecast_horizon
        )
        predicted_innovation_masks = hierarchical_innovation_masks(
            source, predicted, self.forecast_horizon
        )
        for axis, (exact, innovation, predicted_innovation) in enumerate(
            zip(
                exact_masks,
                innovation_masks,
                predicted_innovation_masks,
                strict=True,
            )
        ):
            self.correct[axis] += int((exact & score_mask).sum())
            self.innovations[axis] += int((innovation & score_mask).sum())
            self.innovation_correct[axis] += int(
                (exact & innovation & score_mask).sum()
            )
            self.continuation_correct[axis] += int(
                (exact & ~innovation & score_mask).sum()
            )
            self.predicted_innovations[axis] += int(
                (predicted_innovation & score_mask).sum()
            )
            self.innovation_true_positives[axis] += int(
                (predicted_innovation & innovation & score_mask).sum()
            )
        banks = (
            (forecast.paragraph_97_logits, forecast.paragraph_97_moment),
            (forecast.paragraph_101_logits, forecast.paragraph_101_moment),
            (forecast.line_logits, forecast.line_moment),
            (forecast.byte_logits, forecast.byte_moment),
        )
        for logits, moment in banks:
            probabilities = logits.softmax(dim=-1)
            self.entropy_sum += float(
                (-(probabilities * probabilities.clamp_min(1e-12).log()).sum(dim=-1))
                .masked_select(score_mask)
                .sum()
            )
            selected_moments = moment.abs()[score_mask]
            self.lane_radius_sum += float(selected_moments.sum())
            self.lane_radius_count += selected_moments.numel()
        self.token_count += count

    def finish(self) -> ProvenanceForecastEvaluation:
        if self.token_count < 1 or self.lane_radius_count < 1:
            raise ValueError("forecast evaluation requires scored tokens")
        denominator = float(self.token_count)

        def optional_ratio(
            numerator: Tensor, denominator_value: Tensor | float
        ) -> float | None:
            denominator_float = float(denominator_value)
            return (
                None
                if denominator_float == 0.0
                else float(numerator) / denominator_float
            )

        def axis_evaluation(axis: int, nats: float) -> ProvenanceAxisEvaluation:
            innovation_count = self.innovations[axis]
            continuation_count = denominator - float(innovation_count)
            identity_scope = (
                "paragraph",
                "paragraph/line",
                "paragraph/line/byte",
            )[axis]
            return ProvenanceAxisEvaluation(
                identity_scope=identity_scope,
                nats=nats,
                exact_accuracy=float(self.correct[axis] / denominator),
                innovation_rate=float(innovation_count / denominator),
                predicted_innovation_rate=float(
                    self.predicted_innovations[axis] / denominator
                ),
                innovation_exact_accuracy=optional_ratio(
                    self.innovation_correct[axis], innovation_count
                ),
                continuation_exact_accuracy=optional_ratio(
                    self.continuation_correct[axis], continuation_count
                ),
                innovation_detection_precision=optional_ratio(
                    self.innovation_true_positives[axis],
                    self.predicted_innovations[axis],
                ),
                innovation_detection_recall=optional_ratio(
                    self.innovation_true_positives[axis], innovation_count
                ),
            )

        return ProvenanceForecastEvaluation(
            total_nats=float(self.loss_sums[0] / denominator),
            paragraph=axis_evaluation(0, float(self.loss_sums[1] / denominator)),
            line=axis_evaluation(1, float(self.loss_sums[2] / denominator)),
            byte=axis_evaluation(2, float(self.loss_sums[3] / denominator)),
            mean_posterior_entropy=self.entropy_sum / (4.0 * denominator),
            mean_emitted_lane_radius=(self.lane_radius_sum / self.lane_radius_count),
        )


@torch.no_grad()
def evaluate_prose(
    model: CausalByteTransformer,
    panel: FixedProsePanel,
    forecast_horizon: int | None = None,
) -> ProsePanelEvaluation:
    model.eval()
    if forecast_horizon is not None:
        if forecast_horizon != panel.layout.forecast_horizon:
            raise ValueError("evaluation and panel forecast horizons differ")
        if model.provenance_forecaster is None:
            raise ValueError("forecast evaluation requires a provenance forecaster")
    forecast_accumulator = (
        None
        if forecast_horizon is None
        else _ProvenanceForecastAccumulator.create(forecast_horizon)
    )
    total_loss = 0.0
    total_tokens = 0
    correct = 0
    batch_losses: list[float] = []
    batch_scored_tokens: list[int] = []
    for batch in panel:
        mask = prose_batch_score_mask(batch)
        if forecast_accumulator is None:
            logits = model(batch)
        else:
            target = batch.forecast_target_provenance
            source = batch.source_provenance
            if target is None or source is None:
                raise ValueError("forecast evaluation requires typed provenance")
            logits, forecast = model.forward_with_coordinate_forecast(batch)
            forecast_accumulator.add(forecast, target, source, mask)
        loss = prose_byte_nll(logits, batch)
        token_count = int(mask.sum())
        batch_loss = float(loss)
        batch_losses.append(batch_loss)
        batch_scored_tokens.append(token_count)
        total_loss += batch_loss * token_count
        total_tokens += token_count
        correct += int((logits.argmax(dim=-1).eq(batch.targets) & mask).sum())
    if total_tokens < 1:
        raise ValueError("prose evaluation requires scored tokens")
    return ProsePanelEvaluation(
        byte=ProseEvaluation(
            total_loss / total_tokens,
            correct / total_tokens,
            tuple(batch_losses),
            tuple(batch_scored_tokens),
        ),
        coordinate_forecast=(
            None if forecast_accumulator is None else forecast_accumulator.finish()
        ),
    )


@dataclass(frozen=True, slots=True)
class ProseGradientNorms:
    backbone: float
    coordinate_head: float

    @property
    def combined(self) -> float:
        return math.hypot(self.backbone, self.coordinate_head)


def split_forecaster_parameters(
    model: CausalByteTransformer,
) -> tuple[tuple[nn.Parameter, ...], tuple[nn.Parameter, ...]]:
    forecaster = model.provenance_forecaster
    coordinate_head = () if forecaster is None else tuple(forecaster.parameters())
    coordinate_ids = {id(parameter) for parameter in coordinate_head}
    backbone = tuple(
        parameter
        for parameter in model.parameters()
        if id(parameter) not in coordinate_ids
    )
    return backbone, coordinate_head


def clip_prose_gradients(
    model: CausalByteTransformer, max_norm: float = 1.0
) -> ProseGradientNorms:
    """Keep an observational probe out of the backbone's clip coefficient."""
    if not math.isfinite(max_norm) or max_norm <= 0.0:
        raise ValueError("gradient clip norm must be finite and positive")
    backbone, coordinate_head = split_forecaster_parameters(model)
    backbone_norm = float(nn.utils.clip_grad_norm_(backbone, max_norm))
    coordinate_norm = (
        0.0
        if not coordinate_head
        else float(nn.utils.clip_grad_norm_(coordinate_head, max_norm))
    )
    return ProseGradientNorms(backbone_norm, coordinate_norm)


def train_prose_model(
    kind: ModelKind,
    config: ExperimentConfig,
    documents: ProseCorpus,
    study: ProseStudy,
    root: str,
    device: torch.device,
    batch_size: int,
    seq_len: int,
    learning_rate: float,
    token_codec_spec: TokenCodecSpec,
    block_transport_spec: BlockTransportSpec,
    progress: ProgressJournal,
    candidate: ProseCandidateProgress,
    coordinate_loss_weight: float,
) -> dict[str, object]:
    seeds = prose_seed_payload(root, token_codec_spec.kind)
    model = CausalByteTransformer(
        config,
        kind,
        seeds["codec_initialization"],
        seeds["transformer_initialization"],
        token_codec_spec,
        block_transport_spec,
        candidate.coordinate_forecast_mode,
        seeds.get("coordinate_forecast_initialization"),
    ).to(device)
    forecast_horizon = candidate.coordinate_forecast_horizon or 1
    evaluation_forecast_horizon = (
        forecast_horizon if candidate.coordinate_forecast_mode != "none" else None
    )
    context_gain_parameter = (
        model.token_codec.context_log_radial_gains
        if isinstance(model.token_codec, Etf16Context32TokenCodec)
        else None
    )
    backbone_parameters, coordinate_head_parameters = split_forecaster_parameters(model)
    if coordinate_head_parameters:
        if context_gain_parameter is not None:
            raise ValueError(
                "nested coordinate forecast cannot use legacy gain learning"
            )
        optimizer = torch.optim.AdamW(
            (
                {"params": backbone_parameters, "weight_decay": 1e-4},
                {"params": coordinate_head_parameters, "weight_decay": 1e-4},
            ),
            lr=learning_rate,
        )
    elif context_gain_parameter is None:
        optimizer = torch.optim.AdamW(
            backbone_parameters, lr=learning_rate, weight_decay=1e-4
        )
    else:
        ordinarily_decayed = tuple(
            parameter
            for parameter in model.parameters()
            if parameter is not context_gain_parameter
        )
        optimizer = torch.optim.AdamW(
            (
                {"params": ordinarily_decayed, "weight_decay": 1e-4},
                {"params": (context_gain_parameter,), "weight_decay": 0.0},
            ),
            lr=learning_rate,
        )
    train_layout = ProseWindowLayout(documents.train, seq_len, forecast_horizon, device)
    train_sampler = EpochPermutationProseSampler(
        train_layout,
        seeds["training_schedule_order"],
        seeds["training_boundary_offsets"],
    )
    validation_panel = FixedProsePanel.create(
        ProseWindowLayout(documents.validation, seq_len, forecast_horizon, device),
        batch_size,
    )
    initial_evaluation = evaluate_prose(
        model, validation_panel, evaluation_forecast_horizon
    )
    initial = initial_evaluation.byte
    initial_forecast = initial_evaluation.coordinate_forecast
    progress.emit(
        "initial_validation",
        {
            **candidate.payload(),
            "evaluation": initial.payload(),
            "coordinate_forecast": (
                None if initial_forecast is None else initial_forecast.payload()
            ),
        },
    )
    curve: list[dict[str, int | float]] = []
    validation_curve: list[dict[str, object]] = []
    primary_validation: ProseEvaluation | None = None
    primary_forecast: ProvenanceForecastEvaluation | None = None
    checkpoint_set = frozenset(study.validation_updates)
    training_transport_trace: list[dict[str, object]] = []
    training_seconds = 0.0
    seed_torch(seeds["training_stochasticity"])
    for step in range(1, study.optimizer_updates + 1):
        step_started = synchronized_perf_counter(device)
        model.train()
        batch = train_sampler.batch(batch_size)
        layer_trace_payload: tuple[dict[str, object], ...] = ()
        coordinate_loss: CoordinateForecastLoss | None = None
        if candidate.coordinate_forecast_mode != "none":
            logits, forecast = model.forward_with_coordinate_forecast(batch)
            if batch.forecast_target_provenance is None:
                raise AssertionError("forecast batch lacks its H-step target")
            coordinate_loss = provenance_forecast_loss(
                forecast,
                batch.forecast_target_provenance,
                prose_batch_score_mask(batch),
            )
        elif isinstance(
            block_transport_spec,
            (
                TensorBlockTransport,
                NativePolarBlockTransport,
                ParameterMatchedNativePolarBlockTransport,
            ),
        ):
            logits = model(batch)
        else:
            logits, block_traces = model.forward_with_block_traces(batch)
            layer_trace_payload = tuple(trace.payload() for trace in block_traces)
        byte_nll = prose_byte_nll(logits, batch)
        context_gain_penalty = (
            model.token_codec.radial_gain_penalty()
            if isinstance(model.token_codec, Etf16Context32TokenCodec)
            else None
        )
        objective = (
            byte_nll
            if context_gain_penalty is None
            else byte_nll + context_gain_penalty
        )
        if (
            coordinate_loss is not None
            and candidate.coordinate_forecast_mode != "dormant_head"
        ):
            objective = objective + coordinate_loss_weight * coordinate_loss.total
        optimizer.zero_grad(set_to_none=True)
        backward_scalar(objective)
        gradient_norms = clip_prose_gradients(model)
        if not math.isfinite(gradient_norms.combined):
            raise FloatingPointError(
                f"{kind}: non-finite prose gradient at step {step}"
            )
        if layer_trace_payload:
            training_transport_trace.append(
                {
                    "step": step,
                    "gradient_norm": gradient_norms.combined,
                    "backbone_gradient_norm": gradient_norms.backbone,
                    "coordinate_head_gradient_norm": (gradient_norms.coordinate_head),
                    "layers": layer_trace_payload,
                }
            )
        step_optimizer(optimizer)
        training_seconds += synchronized_perf_counter(device) - step_started
        if step == 1 or step % 25 == 0 or step == study.optimizer_updates:
            train_nats_per_byte = float(byte_nll.detach())
            curve_record: dict[str, int | float] = {
                "step": step,
                "train_nats_per_byte": train_nats_per_byte,
                "train_bits_per_byte": train_nats_per_byte / math.log(2.0),
                "training_objective": float(objective.detach()),
                "context_gain_penalty": (
                    0.0
                    if context_gain_penalty is None
                    else float(context_gain_penalty.detach())
                ),
                "coordinate_forecast_nats": (
                    0.0
                    if coordinate_loss is None
                    else float(coordinate_loss.total.detach())
                ),
                "coordinate_forecast_weighted_objective": (
                    0.0
                    if coordinate_loss is None
                    or candidate.coordinate_forecast_mode == "dormant_head"
                    else coordinate_loss_weight * float(coordinate_loss.total.detach())
                ),
                "gradient_norm": gradient_norms.combined,
                "backbone_gradient_norm": gradient_norms.backbone,
                "coordinate_head_gradient_norm": gradient_norms.coordinate_head,
            }
            if isinstance(model.token_codec, Etf16Context32TokenCodec):
                radial_gains = model.token_codec.factor_radial_gains().detach()
                curve_record.update(
                    {
                        f"{factor}_radial_gain": float(radial_gains[index])
                        for index, factor in enumerate(CONTEXT_FACTOR_ORDER)
                    }
                )
            curve.append(curve_record)
            progress.emit(
                "training_update",
                {
                    **candidate.payload(),
                    **curve_record,
                    "synchronized_training_update_seconds": training_seconds,
                    "synchronized_training_updates_per_second": (
                        step / training_seconds
                    ),
                },
            )
        if step in checkpoint_set:
            checkpoint_panel_evaluation = evaluate_prose(
                model, validation_panel, evaluation_forecast_horizon
            )
            checkpoint_evaluation = checkpoint_panel_evaluation.byte
            checkpoint_forecast = checkpoint_panel_evaluation.coordinate_forecast
            validation_curve.append(
                {
                    "step": step,
                    "evaluation": checkpoint_evaluation.payload(),
                    "coordinate_forecast": (
                        None
                        if checkpoint_forecast is None
                        else checkpoint_forecast.payload()
                    ),
                }
            )
            progress.emit(
                "validation_checkpoint",
                {
                    **candidate.payload(),
                    "step": step,
                    "evaluation": checkpoint_evaluation.payload(),
                    "coordinate_forecast": (
                        None
                        if checkpoint_forecast is None
                        else checkpoint_forecast.payload()
                    ),
                },
            )
            if step == study.primary_update:
                primary_validation = checkpoint_evaluation
                primary_forecast = checkpoint_forecast
    if primary_validation is None:
        raise AssertionError("primary validation checkpoint was not evaluated")
    train_panel = FixedProsePanel.create(
        ProseWindowLayout(documents.train, seq_len, forecast_horizon, device),
        batch_size,
    )
    train_panel_evaluation = evaluate_prose(
        model, train_panel, evaluation_forecast_horizon
    )
    train_eval = train_panel_evaluation.byte
    train_forecast = train_panel_evaluation.coordinate_forecast
    test_eval: ProseEvaluation | None = None
    test_forecast: ProvenanceForecastEvaluation | None = None
    test_panel: FixedProsePanel | None = None
    if study.opens_test:
        if documents.test is None:
            raise AssertionError("confirmation corpus omitted test documents")
        test_panel = FixedProsePanel.create(
            ProseWindowLayout(documents.test, seq_len, forecast_horizon, device),
            batch_size,
        )
        test_panel_evaluation = evaluate_prose(
            model, test_panel, evaluation_forecast_horizon
        )
        test_eval = test_panel_evaluation.byte
        test_forecast = test_panel_evaluation.coordinate_forecast
    elif documents.test is not None:
        raise AssertionError("non-confirmation corpus materialized test documents")
    result: dict[str, object] = {
        "model": kind,
        "study": study.payload(),
        "seeds": seeds,
        "token_embedding": token_codec_spec.kind,
        "coordinate_forecast_mode": candidate.coordinate_forecast_mode,
        "coordinate_forecast_horizon": candidate.coordinate_forecast_horizon,
        "coordinate_loss_weight": (
            coordinate_loss_weight
            if candidate.coordinate_forecast_mode != "none"
            else None
        ),
        "token_codec": token_codec_payload(token_codec_spec),
        "token_codec_diagnostics": model.token_codec.diagnostics(),
        "block_transport": block_transport_payload(block_transport_spec),
        "block_transport_diagnostics": model.block_transport_diagnostics(),
        "training_block_transport_trace": training_transport_trace,
        "training_schedule": train_sampler.payload(),
        "evaluation_schedules": {
            "initial_and_validation": validation_panel.payload(),
            "terminal_train": train_panel.payload(),
        },
        "parameters": trainable_parameter_count(model),
        "optimizer": {
            "kind": "AdamW",
            "learning_rate": learning_rate,
            "ordinary_weight_decay": 1e-4,
            "context_radial_gain_weight_decay": (
                None if context_gain_parameter is None else 0.0
            ),
            "coordinate_head_weight_decay": (
                1e-4 if coordinate_head_parameters else None
            ),
            "betas": optimizer.defaults["betas"],
            "epsilon": optimizer.defaults["eps"],
            "backbone_gradient_clip_norm": 1.0,
            "coordinate_head_gradient_clip_norm": (
                1.0 if coordinate_head_parameters else None
            ),
            "clip_group_separation": (
                "prevents_observational_probe_from_rescaling_backbone"
                if coordinate_head_parameters
                else None
            ),
        },
        "steps": study.optimizer_updates,
        "synchronized_training_update_seconds": training_seconds,
        "synchronized_training_updates_per_second": (
            study.optimizer_updates / training_seconds
        ),
        "timing_protocol": "device_synchronized_each_update_excludes_evaluation",
        "initial_validation": initial.payload(),
        "initial_coordinate_forecast": (
            None if initial_forecast is None else initial_forecast.payload()
        ),
        "train": train_eval.payload(),
        "train_coordinate_forecast": (
            None if train_forecast is None else train_forecast.payload()
        ),
        "validation": primary_validation.payload(),
        "validation_coordinate_forecast": (
            None if primary_forecast is None else primary_forecast.payload()
        ),
        "validation_curve": validation_curve,
        "curve": curve,
    }
    if test_eval is not None:
        result["test"] = test_eval.payload()
        result["test_coordinate_forecast"] = (
            None if test_forecast is None else test_forecast.payload()
        )
    if test_panel is not None:
        cast(dict[str, object], result["evaluation_schedules"])["test"] = (
            test_panel.payload()
        )
    return result


def self_test_nested_coordinate_laws(device: torch.device) -> dict[str, float | bool]:
    parser_tokens = torch.tensor(list(b"A\nB\n\nC\nD"), dtype=torch.long)
    parser_flags = prose_context_flags(parser_tokens)
    parser_provenance = source_provenance_from_flags(parser_flags)
    expected = torch.tensor(
        (
            (0, 0, 0),
            (0, 0, 1),
            (0, 1, 0),
            (0, 1, 1),
            (0, 2, 0),
            (1, 0, 0),
            (1, 0, 1),
            (1, 1, 0),
        ),
        dtype=torch.int32,
    )
    if not torch.equal(parser_provenance.values.cpu(), expected):
        raise AssertionError(
            f"nested parser boundary ownership failed: {parser_provenance.values}"
        )
    reset_provenance = source_provenance_from_flags(
        prose_context_flags(torch.tensor(list(b"Z"), dtype=torch.long))
    )
    if not torch.equal(reset_provenance.values, torch.zeros(1, 3, dtype=torch.int32)):
        raise AssertionError("new document did not reset parent-local provenance")
    paragraph_97_residues = tuple(97 % modulus for modulus in PARAGRAPH_CRT_MODULI)
    if paragraph_97_residues != (0, 97):
        raise AssertionError("paragraph CRT residue convention changed")

    identity_source = SourceProvenance(
        torch.tensor(
            ((0, 5, 3), (0, 5, 3), (0, 5, 3), (0, 5, 3)),
            dtype=torch.long,
        )
    )
    identity_candidate = SourceProvenance(
        torch.tensor(
            ((1, 5, 11), (0, 6, 11), (0, 5, 11), (0, 5, 9)),
            dtype=torch.long,
        )
    )
    identity_innovations = hierarchical_innovation_masks(
        identity_source, identity_candidate, DEFAULT_FORECAST_HORIZON
    )
    expected_identity_innovations = (
        torch.tensor((True, False, False, False)),
        torch.tensor((True, True, False, False)),
        torch.tensor((True, True, False, True)),
    )
    if not all(
        torch.equal(actual, expected)
        for actual, expected in zip(
            identity_innovations, expected_identity_innovations, strict=True
        )
    ):
        raise AssertionError("hierarchical innovation merged equal child ordinals")
    identity_prediction = SourceProvenance(
        torch.tensor(
            ((0, 5, 11), (0, 6, 11), (0, 5, 11), (0, 5, 9)),
            dtype=torch.long,
        )
    )
    identity_exactness = hierarchical_path_exact_masks(
        identity_prediction, identity_candidate
    )
    expected_identity_exactness = tuple(
        torch.tensor((False, True, True, True)) for _ in range(3)
    )
    if not all(
        torch.equal(actual, expected)
        for actual, expected in zip(
            identity_exactness, expected_identity_exactness, strict=True
        )
    ):
        raise AssertionError("hierarchical exactness ignored a parent mismatch")

    document_tokens = torch.arange(64, dtype=torch.long)
    document_flags = prose_context_flags(document_tokens)
    document_provenance = source_provenance_from_flags(document_flags)
    document = ProseDocument(
        "nested-law-probe",
        document_tokens,
        torch.zeros(64, 4, dtype=torch.int32),
        document_flags,
        document_provenance,
    )
    nested_layout = ProseWindowLayout((document,), 8, DEFAULT_FORECAST_HORIZON, device)
    batch = EpochPermutationProseSampler(
        nested_layout, order_seed=7321, boundary_offset_seed=991
    ).batch(2)
    paired_batch = EpochPermutationProseSampler(
        nested_layout, order_seed=7321, boundary_offset_seed=991
    ).batch(2)
    if batch.source_provenance is None or batch.forecast_target_provenance is None:
        raise AssertionError("nested sampler omitted provenance")
    if batch.sequence_arrival is None:
        raise AssertionError("nested sampler omitted sequence arrival")
    try:
        _ = AttentionCoordinates(
            cast(SequenceArrival, batch.source_provenance),
            cast(SourceProvenance, batch.sequence_arrival),
        )
    except TypeError:
        pass
    else:
        raise AssertionError("attention coordinates accepted swapped newtypes")
    for row in range(batch.tokens.shape[0]):
        start = int(batch.tokens[row, 0])
        if not torch.equal(
            batch.source_provenance.values[row].cpu(),
            document.provenance.values[start : start + 8],
        ):
            raise AssertionError("source provenance crop is misaligned")
        if not torch.equal(
            batch.forecast_target_provenance.values[row].cpu(),
            document.provenance.values[
                start + DEFAULT_FORECAST_HORIZON : start + DEFAULT_FORECAST_HORIZON + 8
            ],
        ):
            raise AssertionError("H-step provenance target is misaligned")
    expected_ordinal = torch.arange(8, device=device).expand(2, -1)
    if not torch.equal(batch.sequence_arrival.ordinal, expected_ordinal):
        raise AssertionError("sampled sequence arrival did not reset to zero")
    expected_relations = expected_ordinal[..., None].remainder(
        torch.tensor(PROSE_SEQUENCE_RELATION_MODULI, device=device)
    )
    if not torch.equal(batch.sequence_arrival.relation_coordinates, expected_relations):
        raise AssertionError("sequence relation residues are incorrect")
    if paired_batch.source_provenance is None or paired_batch.sequence_arrival is None:
        raise AssertionError("paired sampler omitted typed coordinates")
    if paired_batch.forecast_target_provenance is None:
        raise AssertionError("paired sampler omitted its forecast target")
    sampler_pairs = (
        (batch.tokens, paired_batch.tokens),
        (batch.targets, paired_batch.targets),
        (batch.coords, paired_batch.coords),
        (batch.flags, paired_batch.flags),
        (batch.source_provenance.values, paired_batch.source_provenance.values),
        (
            batch.forecast_target_provenance.values,
            paired_batch.forecast_target_provenance.values,
        ),
        (batch.sequence_arrival.ordinal, paired_batch.sequence_arrival.ordinal),
        (
            batch.sequence_arrival.relation_coordinates,
            paired_batch.sequence_arrival.relation_coordinates,
        ),
    )
    if not all(torch.equal(left, right) for left, right in sampler_pairs):
        raise AssertionError("equal sampler roots produced different nested draws")

    nested_spec = Etf16NestedContextTokenCodecSpec()
    codec = Etf16NestedContextTokenCodec(256, 96, nested_spec).to(device)
    encoding = TokenEncodingInput(
        batch.tokens,
        batch.coords,
        batch.flags,
        batch.source_provenance,
        batch.sequence_arrival,
    )
    base_context = codec.context_code(encoding)
    changed_values = batch.source_provenance.values.clone()
    changed_values[..., 0] += 1
    paragraph_context = codec.context_code(
        TokenEncodingInput(
            batch.tokens,
            batch.coords,
            batch.flags,
            SourceProvenance(changed_values),
            batch.sequence_arrival,
        )
    )
    paragraph_change = (base_context - paragraph_context).abs()
    if (
        float(paragraph_change[..., :8].max()) != 0.0
        or float(paragraph_change[..., 12:].max()) != 0.0
    ):
        raise AssertionError("paragraph provenance escaped its lane bank")
    if float(paragraph_change[..., 8:12].max()) == 0.0:
        raise AssertionError("paragraph provenance did not change its lane bank")
    shifted_ordinal = batch.sequence_arrival.ordinal + 1
    shifted_sequence = SequenceArrival(
        shifted_ordinal,
        shifted_ordinal[..., None].remainder(
            torch.tensor(PROSE_SEQUENCE_RELATION_MODULI, device=device)
        ),
    )
    sequence_context = codec.context_code(
        TokenEncodingInput(
            batch.tokens,
            batch.coords,
            batch.flags,
            batch.source_provenance,
            shifted_sequence,
        )
    )
    sequence_change = (base_context - sequence_context).abs()
    if (
        float(sequence_change[..., :8].max()) == 0.0
        or float(sequence_change[..., 8:].max()) != 0.0
    ):
        raise AssertionError("sequence arrival escaped its independent lane bank")

    nested_config = ExperimentConfig(
        moduli=PROSE_ATTENTION_RELATION_MODULI,
        vocab=256,
        memory=8,
        d_model=96,
        heads=4,
        layers=2,
        nested_parent_masks=True,
    )
    models: dict[CoordinateForecastMode, CausalByteTransformer] = {}
    for mode in COORDINATE_FORECAST_MODES:
        models[mode] = CausalByteTransformer(
            nested_config,
            "phase_coupled_rotate",
            1101,
            1102,
            nested_spec,
            TENSOR_BLOCK_TRANSPORT,
            mode,
            1103,
        ).to(device)
    for mode, model in models.items():
        direct_logits = model(batch)
        forecast_logits, _ = model.forward_with_coordinate_forecast(batch)
        if not torch.equal(direct_logits, forecast_logits):
            raise AssertionError(
                f"{mode} byte logits changed on the forecast-returning path"
            )
    base_attention_coordinates = AttentionCoordinates(
        batch.sequence_arrival, batch.source_provenance
    ).coordinate_tensor()
    changed_attention_coordinates = AttentionCoordinates(
        batch.sequence_arrival, SourceProvenance(changed_values)
    ).coordinate_tensor()
    sequence_factor_count = len(PROSE_SEQUENCE_RELATION_MODULI)
    if not torch.equal(
        base_attention_coordinates[..., :sequence_factor_count],
        changed_attention_coordinates[..., :sequence_factor_count],
    ):
        raise AssertionError("provenance changed sequence-distance coordinates")
    if torch.equal(
        base_attention_coordinates[..., sequence_factor_count:],
        changed_attention_coordinates[..., sequence_factor_count:],
    ):
        raise AssertionError("attention omitted provenance distances")
    shifted_attention_coordinates = AttentionCoordinates(
        shifted_sequence, batch.source_provenance
    ).coordinate_tensor()
    if torch.equal(
        base_attention_coordinates[..., :sequence_factor_count],
        shifted_attention_coordinates[..., :sequence_factor_count],
    ):
        raise AssertionError("attention omitted sequence distances")
    if not torch.equal(
        base_attention_coordinates[..., sequence_factor_count:],
        shifted_attention_coordinates[..., sequence_factor_count:],
    ):
        raise AssertionError("sequence changed provenance-distance coordinates")
    expected_character_count = (
        len(PROSE_ATTENTION_RELATION_MODULI) * nested_config.harmonics
    )
    for mode, model in models.items():
        for layer, block in enumerate(model.blocks):
            if not isinstance(block, Block):
                raise TypeError("nested rotary law requires tensor blocks")
            rotary_indices = block.attention.rotary_character_indices
            if rotary_indices is None:
                raise AssertionError(
                    f"{mode} layer {layer} omitted coordinate rotary phases"
                )
            if {int(index) for index in rotary_indices.flatten()} != set(
                range(expected_character_count)
            ):
                raise AssertionError(
                    f"{mode} layer {layer} omitted a coordinate character"
                )
    first_block = models["dormant_head"].blocks[0]
    if not isinstance(first_block, Block):
        raise TypeError("nested rotary law requires a tensor block")
    base_attention_state = AttentionCoordinates(
        batch.sequence_arrival, batch.source_provenance
    )
    pairwise_rotary_phase = first_block.attention.relation.pairwise_rotary_phase(
        base_attention_state
    )
    rotary_radius_error = float((pairwise_rotary_phase.abs() - 1.0).abs().max())
    if rotary_radius_error > 2.0 * torch.finfo(torch.float32).eps:
        raise AssertionError(
            f"full-coordinate rotary changed radii by {rotary_radius_error}"
        )
    parser_ordinal = torch.arange(parser_tokens.numel(), device=device)[None, :]
    parser_sequence = SequenceArrival(
        parser_ordinal,
        parser_ordinal[..., None].remainder(
            torch.tensor(PROSE_SEQUENCE_RELATION_MODULI, device=device)
        ),
    )
    parser_attention = AttentionCoordinates(
        parser_sequence,
        SourceProvenance(parser_provenance.values[None, ...].long().to(device)),
    )
    same_paragraph, same_line = parser_attention.pairwise_parent_masks()
    parser_rotary = first_block.attention.relation.pairwise_rotary_phase(
        parser_attention
    )
    line_start = 6 * nested_config.harmonics
    line_stop = line_start + nested_config.harmonics
    byte_start = line_stop
    byte_stop = byte_start + nested_config.harmonics
    identity_line = torch.ones_like(parser_rotary[0, 4, 5, line_start:line_stop])
    identity_byte = torch.ones_like(parser_rotary[0, 4, 5, byte_start:byte_stop])
    if not torch.equal(
        parser_rotary[0, 4, 5, line_start:line_stop], identity_line
    ) or not torch.equal(parser_rotary[0, 4, 5, byte_start:byte_stop], identity_byte):
        raise AssertionError("cross-paragraph rotary used child-local displacement")
    if not torch.equal(
        parser_rotary[0, 1, 2, byte_start:byte_stop],
        torch.ones_like(parser_rotary[0, 1, 2, byte_start:byte_stop]),
    ):
        raise AssertionError("cross-line rotary used byte-local displacement")
    if torch.equal(
        parser_rotary[0, 1, 2, line_start:line_stop],
        torch.ones_like(parser_rotary[0, 1, 2, line_start:line_stop]),
    ):
        raise AssertionError("same-paragraph rotary omitted line displacement")
    if torch.equal(
        parser_rotary[0, 0, 1, byte_start:byte_stop],
        torch.ones_like(parser_rotary[0, 0, 1, byte_start:byte_stop]),
    ):
        raise AssertionError("same-line rotary omitted byte displacement")
    rotary_symmetry_error = float(
        (parser_rotary - parser_rotary.transpose(1, 2).conj()).abs().max()
    )
    if rotary_symmetry_error > 4.0 * torch.finfo(torch.float32).eps:
        raise AssertionError(
            f"pairwise rotary violated conjugate symmetry by {rotary_symmetry_error}"
        )
    parser_features = first_block.attention.relation(parser_attention)
    expected_validity = torch.stack((same_paragraph, same_line), dim=-1).to(
        parser_features.dtype
    )
    if not torch.equal(parser_features[..., -2:], expected_validity):
        raise AssertionError("hierarchy validity bits disagree with parent scopes")
    paired_line_start = 2 * line_start
    paired_line_stop = 2 * line_stop
    paired_byte_start = 2 * byte_start
    paired_byte_stop = 2 * byte_stop
    if bool(
        parser_features[0, 4, 5, paired_line_start:paired_line_stop].ne(0).any()
    ) or bool(parser_features[0, 4, 5, paired_byte_start:paired_byte_stop].ne(0).any()):
        raise AssertionError("cross-paragraph relation exposed child-local features")
    if bool(parser_features[0, 1, 2, paired_byte_start:paired_byte_stop].ne(0).any()):
        raise AssertionError("cross-line relation exposed byte-local features")
    sign_generator = make_generator(device, 81923)
    sign_real = torch.randn(
        1, parser_tokens.numel(), generator=sign_generator, device=device
    )
    sign_imag = torch.randn(
        1, parser_tokens.numel(), generator=sign_generator, device=device
    )
    sign_query = torch.complex(sign_real, sign_imag)
    sign_key = torch.complex(sign_imag, sign_real)
    sign_phase = parser_rotary[..., 0]
    tensor_convention_score = (
        sign_query[:, :, None] * sign_key[:, None, :].conj() * sign_phase.conj()
    ).real
    native_convention_score = (
        sign_query[:, :, None].conj() * sign_key[:, None, :] * sign_phase
    ).real
    sign_convention_error = float(
        (tensor_convention_score - native_convention_score).abs().max()
    )
    if sign_convention_error > 8.0 * torch.finfo(sign_real.dtype).eps:
        raise AssertionError(
            f"tensor/native rotary signs disagree by {sign_convention_error}"
        )
    reference_parameters = dict(models["dormant_head"].named_parameters())
    for mode in ("detached_probe", "auxiliary_forecast"):
        compared_parameters = dict(models[mode].named_parameters())
        if reference_parameters.keys() != compared_parameters.keys():
            raise AssertionError("forecast arms differ in parameter names")
        for name, reference in reference_parameters.items():
            if not torch.equal(reference, compared_parameters[name]):
                raise AssertionError(
                    f"forecast arms differ at initialization for {name}"
                )

    mutated_target = SourceProvenance(
        batch.forecast_target_provenance.values.roll(1, dims=0).clone()
    )
    target_mutated_batch = ProseBatch(
        tokens=batch.tokens,
        targets=batch.targets,
        coords=batch.coords,
        flags=batch.flags,
        score_mask=batch.score_mask,
        source_provenance=batch.source_provenance,
        forecast_target_provenance=mutated_target,
        sequence_arrival=batch.sequence_arrival,
    )
    detached_model = models["detached_probe"].eval()
    original_logits, original_forecast = (
        detached_model.forward_with_coordinate_forecast(batch)
    )
    mutated_logits, mutated_forecast = detached_model.forward_with_coordinate_forecast(
        target_mutated_batch
    )
    if not torch.equal(original_logits, mutated_logits):
        raise AssertionError("byte logits depend on forecast targets")
    original_banks = (
        original_forecast.paragraph_97_logits,
        original_forecast.paragraph_101_logits,
        original_forecast.line_logits,
        original_forecast.byte_logits,
    )
    mutated_banks = (
        mutated_forecast.paragraph_97_logits,
        mutated_forecast.paragraph_101_logits,
        mutated_forecast.line_logits,
        mutated_forecast.byte_logits,
    )
    if not all(
        torch.equal(left, right)
        for left, right in zip(original_banks, mutated_banks, strict=True)
    ):
        raise AssertionError("forecast logits depend on forecast targets")
    legacy_coords_batch = ProseBatch(
        tokens=batch.tokens,
        targets=batch.targets,
        coords=batch.coords + 1,
        flags=batch.flags,
        score_mask=batch.score_mask,
        source_provenance=batch.source_provenance,
        forecast_target_provenance=batch.forecast_target_provenance,
        sequence_arrival=batch.sequence_arrival,
    )
    legacy_coords_logits, legacy_coords_forecast = (
        detached_model.forward_with_coordinate_forecast(legacy_coords_batch)
    )
    if not torch.equal(original_logits, legacy_coords_logits):
        raise AssertionError("legacy coordinates affected nested byte logits")
    legacy_coords_banks = (
        legacy_coords_forecast.paragraph_97_logits,
        legacy_coords_forecast.paragraph_101_logits,
        legacy_coords_forecast.line_logits,
        legacy_coords_forecast.byte_logits,
    )
    if not all(
        torch.equal(left, right)
        for left, right in zip(original_banks, legacy_coords_banks, strict=True)
    ):
        raise AssertionError("legacy coordinates affected nested forecasts")
    causal_position = 4
    causal_tokens = batch.tokens.clone()
    causal_tokens[:, causal_position] = causal_tokens[:, causal_position].bitwise_xor(1)
    causal_batch = ProseBatch(
        tokens=causal_tokens,
        targets=batch.targets,
        coords=batch.coords,
        flags=batch.flags,
        score_mask=batch.score_mask,
        source_provenance=batch.source_provenance,
        forecast_target_provenance=batch.forecast_target_provenance,
        sequence_arrival=batch.sequence_arrival,
    )
    causal_logits, causal_forecast = detached_model.forward_with_coordinate_forecast(
        causal_batch
    )
    if not torch.equal(
        original_logits[:, :causal_position], causal_logits[:, :causal_position]
    ):
        raise AssertionError("future token mutation leaked into earlier byte logits")
    causal_banks = (
        causal_forecast.paragraph_97_logits,
        causal_forecast.paragraph_101_logits,
        causal_forecast.line_logits,
        causal_forecast.byte_logits,
    )
    if not all(
        torch.equal(left[:, :causal_position], right[:, :causal_position])
        for left, right in zip(original_banks, causal_banks, strict=True)
    ):
        raise AssertionError("future token mutation leaked into earlier forecasts")

    state_keys = tuple(detached_model.state_dict())
    if any(
        key.startswith("provenance_forecaster.") and "codebook" in key
        for key in state_keys
    ):
        raise AssertionError("forecaster copied rather than tied phase codebooks")
    tied_codec = detached_model.token_codec
    if not isinstance(tied_codec, Etf16NestedContextTokenCodec):
        raise TypeError("nested model resolved the wrong codec")
    simplex_generator = make_generator(device, 77123)
    simplex_radius_error = 0.0
    for codebook in tied_codec.provenance_codebooks():
        one_hot = torch.eye(codebook.shape[0], device=device, dtype=codebook.dtype)
        if not torch.equal(one_hot @ codebook, codebook):
            raise AssertionError("one-hot emission did not reproduce a source bank")
        probabilities = torch.rand(
            7,
            codebook.shape[0],
            device=device,
            generator=simplex_generator,
        )
        probabilities = probabilities / probabilities.sum(dim=-1, keepdim=True)
        simplex_moment = probabilities.to(codebook.dtype) @ codebook
        simplex_radius_error = max(
            simplex_radius_error,
            float((simplex_moment.abs() - 1.0).clamp_min(0.0).max()),
        )
    if simplex_radius_error > 8.0 * torch.finfo(torch.float32).eps:
        raise AssertionError(
            f"simplex phase moment escaped the unit disk by {simplex_radius_error}"
        )
    detached_forecaster = detached_model.provenance_forecaster
    if detached_forecaster is None:
        raise AssertionError("detached arm lacks its parameter-matched forecaster")
    if any("sequence" in key for key in detached_forecaster.state_dict()):
        raise AssertionError("provenance forecaster grew a sequence prediction head")
    zero_query_forecaster = NestedProvenanceForecaster(nested_config.d_model).to(device)
    with torch.no_grad():
        _ = zero_query_forecaster.query.weight.zero_()
        _ = zero_query_forecaster.query.bias.zero_()
    zero_query_hidden = torch.ones(2, nested_config.d_model, device=device)
    zero_query_forecast = zero_query_forecaster(
        zero_query_hidden, tied_codec.provenance_codebooks()
    )
    zero_query_target = SourceProvenance(
        torch.zeros(2, 3, dtype=torch.long, device=device)
    )
    zero_query_loss = provenance_forecast_loss(
        zero_query_forecast, zero_query_target
    ).total
    backward_scalar(zero_query_loss)
    zero_query_gradients = tuple(
        parameter.grad for parameter in zero_query_forecaster.parameters()
    )
    if any(gradient is None for gradient in zero_query_gradients) or not all(
        bool(torch.isfinite(gradient).all())
        for gradient in zero_query_gradients
        if gradient is not None
    ):
        raise AssertionError("zero forecast query produced a non-finite gradient")
    zero_query_gradient_max = max(
        float(gradient.abs().max())
        for gradient in zero_query_gradients
        if gradient is not None
    )
    if zero_query_gradient_max == 0.0:
        raise AssertionError("zero forecast query gradient law is vacuous")
    moment_radius = max(
        float(moment.detach().abs().max())
        for moment in (
            original_forecast.paragraph_97_moment,
            original_forecast.paragraph_101_moment,
            original_forecast.line_moment,
            original_forecast.byte_moment,
        )
    )
    if moment_radius > 1.0 + 8.0 * torch.finfo(torch.float32).eps:
        raise AssertionError("mixed-state phase moment escaped the unit disk")

    block_gradient_norms: dict[CoordinateForecastMode, float] = {}
    for mode in ("detached_probe", "auxiliary_forecast"):
        gradient_model = models[mode].train()
        gradient_model.zero_grad(set_to_none=True)
        _, gradient_forecast = gradient_model.forward_with_coordinate_forecast(batch)
        gradient_loss = provenance_forecast_loss(
            gradient_forecast, batch.forecast_target_provenance
        ).total
        backward_scalar(gradient_loss)
        forecaster = gradient_model.provenance_forecaster
        if forecaster is None or forecaster.query.weight.grad is None:
            raise AssertionError(f"{mode} did not train its forecast head")
        block_gradient_norms[mode] = sum(
            float(parameter.grad.abs().sum())
            for parameter in gradient_model.blocks.parameters()
            if parameter.grad is not None
        )
    if block_gradient_norms["detached_probe"] != 0.0:
        raise AssertionError("detached forecast loss reached the backbone")
    if block_gradient_norms["auxiliary_forecast"] <= 0.0:
        raise AssertionError("auxiliary forecast loss did not reach the backbone")

    parity_modes: tuple[CoordinateForecastMode, ...] = (
        "dormant_head",
        "detached_probe",
    )
    parity_models: dict[CoordinateForecastMode, CausalByteTransformer] = {
        mode: CausalByteTransformer(
            nested_config,
            "phase_coupled_rotate",
            2101,
            2102,
            nested_spec,
            TENSOR_BLOCK_TRANSPORT,
            mode,
            2103,
        ).to(device)
        for mode in parity_modes
    }
    parity_optimizers: dict[CoordinateForecastMode, torch.optim.AdamW] = {}
    parity_pre_clip: dict[CoordinateForecastMode, dict[str, Tensor]] = {}
    parity_post_clip: dict[CoordinateForecastMode, dict[str, Tensor]] = {}
    parity_norms: dict[CoordinateForecastMode, ProseGradientNorms] = {}
    forced_clip_norm = 1e-3
    for mode, parity_model in parity_models.items():
        parity_backbone, parity_head = split_forecaster_parameters(parity_model)
        backbone_ids = {id(parameter) for parameter in parity_backbone}
        head_ids = {id(parameter) for parameter in parity_head}
        all_ids = {id(parameter) for parameter in parity_model.parameters()}
        if backbone_ids & head_ids or backbone_ids | head_ids != all_ids:
            raise AssertionError("optimizer parameter groups are not a partition")
        parity_optimizers[mode] = torch.optim.AdamW(
            (
                {"params": parity_backbone, "weight_decay": 1e-4},
                {"params": parity_head, "weight_decay": 1e-4},
            ),
            lr=2e-3,
        )
        parity_model.train()
        parity_logits, parity_forecast = parity_model.forward_with_coordinate_forecast(
            batch
        )
        parity_objective = F.cross_entropy(
            parity_logits.flatten(0, 1), batch.targets.flatten()
        )
        if mode == "detached_probe":
            parity_objective = (
                parity_objective
                + 0.25
                * provenance_forecast_loss(
                    parity_forecast, batch.forecast_target_provenance
                ).total
            )
        parity_optimizers[mode].zero_grad(set_to_none=True)
        backward_scalar(parity_objective)
        parity_pre_clip[mode] = {
            name: parameter.grad.detach().clone()
            for name, parameter in parity_model.named_parameters()
            if not name.startswith("provenance_forecaster.")
            and parameter.grad is not None
        }
        head_gradients = tuple(
            parameter.grad for parameter in parity_head if parameter.grad is not None
        )
        if mode == "dormant_head" and head_gradients:
            raise AssertionError("dormant forecast head received a gradient")
        if mode == "detached_probe" and (
            not head_gradients
            or sum(float(gradient.abs().sum()) for gradient in head_gradients) <= 0.0
        ):
            raise AssertionError("detached forecast head lacks a nonzero gradient")
        parity_norms[mode] = clip_prose_gradients(
            parity_model, max_norm=forced_clip_norm
        )
        parity_post_clip[mode] = {
            name: parameter.grad.detach().clone()
            for name, parameter in parity_model.named_parameters()
            if not name.startswith("provenance_forecaster.")
            and parameter.grad is not None
        }
        step_optimizer(parity_optimizers[mode])
    if (
        parity_pre_clip["dormant_head"].keys()
        != parity_pre_clip["detached_probe"].keys()
    ):
        raise AssertionError("dormant/detached backbone gradient domains differ")
    for name, dormant_gradient in parity_pre_clip["dormant_head"].items():
        if not torch.equal(dormant_gradient, parity_pre_clip["detached_probe"][name]):
            raise AssertionError(f"pre-clip detached gradient changed {name}")
        if not torch.equal(
            parity_post_clip["dormant_head"][name],
            parity_post_clip["detached_probe"][name],
        ):
            raise AssertionError(f"separate clipping changed detached gradient {name}")
    dormant_global_scale = forced_clip_norm / (
        parity_norms["dormant_head"].backbone + 1e-6
    )
    detached_global_scale = forced_clip_norm / (
        math.hypot(
            parity_norms["detached_probe"].backbone,
            parity_norms["detached_probe"].coordinate_head,
        )
        + 1e-6
    )
    if dormant_global_scale == detached_global_scale:
        raise AssertionError("clip mutation probe failed to distinguish global norms")
    sensitivity_gradient = next(
        gradient
        for gradient in parity_pre_clip["dormant_head"].values()
        if bool(gradient.ne(0).any())
    )
    if torch.equal(
        sensitivity_gradient * dormant_global_scale,
        sensitivity_gradient * detached_global_scale,
    ):
        raise AssertionError("clip isolation test is insensitive to the old bug")
    dormant_parameters = dict(parity_models["dormant_head"].named_parameters())
    detached_parameters = dict(parity_models["detached_probe"].named_parameters())
    for name, dormant_parameter in dormant_parameters.items():
        if name.startswith("provenance_forecaster."):
            continue
        if not torch.equal(dormant_parameter, detached_parameters[name]):
            raise AssertionError(f"detached probe perturbed backbone parameter {name}")
        dormant_state = parity_optimizers["dormant_head"].state.get(
            dormant_parameter, {}
        )
        detached_state = parity_optimizers["detached_probe"].state.get(
            detached_parameters[name], {}
        )
        if dormant_state.keys() != detached_state.keys():
            raise AssertionError(f"detached optimizer-state domain differs for {name}")
        for state_name, dormant_value in dormant_state.items():
            detached_value = detached_state[state_name]
            if isinstance(dormant_value, Tensor):
                if not isinstance(detached_value, Tensor) or not torch.equal(
                    dormant_value, detached_value
                ):
                    raise AssertionError(
                        f"detached optimizer state changed {name}/{state_name}"
                    )
            elif dormant_value != detached_value:
                raise AssertionError(
                    f"detached optimizer state changed {name}/{state_name}"
                )
    return {
        "nested_parser_exact": True,
        "nested_hierarchical_identity_masks_exact": True,
        "nested_runtime_newtype_rejection": True,
        "nested_h8_crop_exact": True,
        "nested_paired_sampler_draws_exact": True,
        "nested_dual_relation_separation": True,
        "nested_full_coordinate_rotary": True,
        "nested_full_coordinate_rotary_radius_max_error": rotary_radius_error,
        "nested_parent_scoped_rotary": True,
        "nested_rotary_symmetry_max_error": rotary_symmetry_error,
        "nested_rotary_sign_convention_max_error": sign_convention_error,
        "nested_invalid_child_relation_features_zero": True,
        "nested_lane_partition_exact": True,
        "nested_target_independence_exact": True,
        "nested_forecast_return_path_byte_parity": True,
        "nested_legacy_coordinate_inertness_exact": True,
        "nested_causal_prefix_exact": True,
        "nested_tied_codebook_exact": True,
        "nested_zero_query_gradient_finite": True,
        "nested_zero_query_gradient_max": zero_query_gradient_max,
        "nested_simplex_radius_max_error": simplex_radius_error,
        "nested_mixed_state_max_lane_radius": moment_radius,
        "nested_detached_backbone_gradient_l1": block_gradient_norms["detached_probe"],
        "nested_auxiliary_backbone_gradient_l1": block_gradient_norms[
            "auxiliary_forecast"
        ],
        "nested_detached_one_update_backbone_parity": True,
        "nested_detached_clip_mutation_sensitive": True,
        "nested_detached_optimizer_state_parity": True,
    }


def self_test_prose_window_schedules(device: torch.device) -> dict[str, object]:
    def document(document_id: str, length: int, token_offset: int) -> ProseDocument:
        tokens = (torch.arange(length, dtype=torch.long) + token_offset).remainder(256)
        flags = prose_context_flags(tokens)
        return ProseDocument(
            document_id,
            tokens,
            torch.zeros(length, 4, dtype=torch.int32),
            flags,
            source_provenance_from_flags(flags),
        )

    documents = (
        document("schedule-a", 43, 0),
        document("schedule-b", 52, 71),
        document("schedule-c", 61, 139),
    )
    layout = ProseWindowLayout(documents, 8, 3, device)
    left = EpochPermutationProseSampler(
        layout, order_seed=71237, boundary_offset_seed=99181
    )
    right = EpochPermutationProseSampler(
        layout, order_seed=71237, boundary_offset_seed=99181
    )
    first_manifest = left.epoch_manifest(0)
    first_refs = left.epoch_window_refs(0)
    if first_refs != right.epoch_window_refs(0):
        raise AssertionError("equal schedule seeds produced different window orders")
    expected_refs = layout.window_refs(first_manifest.boundary_offsets)
    if set(first_refs) != set(expected_refs):
        raise AssertionError("epoch permutation changed packed-window membership")
    if len(first_refs) != len(set(first_refs)):
        raise AssertionError("an epoch repeated a packed window")
    for document_index, source_document in enumerate(documents):
        scored_positions = sorted(
            position
            for ref in first_refs
            if ref.document_index == document_index
            for position in range(
                ref.input_start + ref.score_start,
                ref.input_start + ref.score_start + ref.score_length,
            )
        )
        if scored_positions != list(
            range(layout.valid_source_positions(source_document))
        ):
            raise AssertionError(
                "epoch score masks omitted or repeated source positions"
            )
    reordered = EpochPermutationProseSampler(
        layout, order_seed=71238, boundary_offset_seed=99181
    )
    if set(reordered.epoch_window_refs(0)) != set(first_refs):
        raise AssertionError("order seed changed epoch membership")
    if reordered.epoch_window_refs(0) == first_refs:
        raise AssertionError("order seed failed to change epoch permutation")

    crossing_batch_size = len(first_refs) + 3
    crossing_left = left.batch(crossing_batch_size)
    crossing_right = right.batch(crossing_batch_size)
    if crossing_left.tokens.shape[0] != crossing_batch_size:
        raise AssertionError("epoch boundary failed to fill the training batch")
    crossing_pairs = (
        (crossing_left.tokens, crossing_right.tokens),
        (crossing_left.targets, crossing_right.targets),
        (crossing_left.coords, crossing_right.coords),
        (crossing_left.flags, crossing_right.flags),
        (crossing_left.score_mask, crossing_right.score_mask),
    )
    if not all(
        torch.equal(left_value, right_value)
        for left_value, right_value in crossing_pairs
    ):
        raise AssertionError("paired schedules diverged at an epoch boundary")
    expected_state = ProseSamplerState(
        epoch=1,
        cursor=3,
        schedule_sha3_256=left.epoch_manifest(1).schedule_sha3_256,
    )
    if left.state() != expected_state:
        raise AssertionError(f"unexpected post-rollover state: {left.state()}")

    resumed = EpochPermutationProseSampler(
        layout, order_seed=71237, boundary_offset_seed=99181
    )
    resumed.restore(expected_state)
    continued = left.batch(5)
    replayed = resumed.batch(5)
    if not torch.equal(continued.tokens, replayed.tokens):
        raise AssertionError("restored sampler failed exact continuation replay")
    wrong_schedule = EpochPermutationProseSampler(
        layout, order_seed=71238, boundary_offset_seed=99181
    )
    try:
        wrong_schedule.restore(expected_state)
    except ValueError:
        pass
    else:
        raise AssertionError("sampler accepted state from a different schedule")

    panel = FixedProsePanel.create(layout, batch_size=5)
    if panel.window_refs != layout.window_refs((0, 0, 0)):
        raise AssertionError("fixed panel is not canonical document/start order")
    first_pass = tuple(panel)
    second_pass = tuple(panel)
    if len(first_pass) != panel.batch_count:
        raise AssertionError("fixed panel batch count is inconsistent")
    if first_pass[-1].tokens.shape[0] != panel.final_batch_size:
        raise AssertionError("fixed panel tail size is inconsistent")
    scored_tokens = sum(int(batch.score_mask.sum()) for batch in first_pass)
    if scored_tokens != panel.scored_tokens:
        raise AssertionError("fixed panel score masks lost or repeated positions")
    probe_batch = first_pass[-1]
    probe_mask = prose_batch_score_mask(probe_batch)
    probe_generator = make_generator(device, 81273)
    probe_logits = torch.randn(
        *probe_batch.targets.shape,
        256,
        generator=probe_generator,
        device=device,
    )
    masked_nll = prose_byte_nll(probe_logits, probe_batch)
    unscored_mutation = probe_logits.clone()
    unscored_mutation[~probe_mask] = 1_000.0
    if not torch.equal(masked_nll, prose_byte_nll(unscored_mutation, probe_batch)):
        raise AssertionError("unscored causal context changed masked byte NLL")
    source = probe_batch.source_provenance
    target = probe_batch.forecast_target_provenance
    if source is None or target is None:
        raise AssertionError("fixed provenance panel omitted typed coordinates")

    def random_bank(modulus: int) -> Tensor:
        return torch.randn(
            *probe_batch.targets.shape,
            modulus,
            generator=probe_generator,
            device=device,
        )

    def random_moment() -> Tensor:
        real = torch.randn(
            *probe_batch.targets.shape,
            generator=probe_generator,
            device=device,
        )
        imaginary = torch.randn(
            *probe_batch.targets.shape,
            generator=probe_generator,
            device=device,
        )
        return torch.complex(real, imaginary)

    probe_forecast = ProvenanceForecast(
        paragraph_97_logits=random_bank(PARAGRAPH_CRT_MODULI[0]),
        paragraph_101_logits=random_bank(PARAGRAPH_CRT_MODULI[1]),
        line_logits=random_bank(LINE_LOCAL_MODULUS),
        byte_logits=random_bank(BYTE_LOCAL_MODULUS),
        paragraph_97_moment=random_moment(),
        paragraph_101_moment=random_moment(),
        line_moment=random_moment(),
        byte_moment=random_moment(),
    )

    def mutate_unscored(value: Tensor) -> Tensor:
        mutated = value.clone()
        mutated[~probe_mask] = 1_000.0
        return mutated

    mutated_forecast = ProvenanceForecast(
        paragraph_97_logits=mutate_unscored(probe_forecast.paragraph_97_logits),
        paragraph_101_logits=mutate_unscored(probe_forecast.paragraph_101_logits),
        line_logits=mutate_unscored(probe_forecast.line_logits),
        byte_logits=mutate_unscored(probe_forecast.byte_logits),
        paragraph_97_moment=mutate_unscored(probe_forecast.paragraph_97_moment),
        paragraph_101_moment=mutate_unscored(probe_forecast.paragraph_101_moment),
        line_moment=mutate_unscored(probe_forecast.line_moment),
        byte_moment=mutate_unscored(probe_forecast.byte_moment),
    )
    original_accumulator = _ProvenanceForecastAccumulator.create(
        layout.forecast_horizon
    )
    mutated_accumulator = _ProvenanceForecastAccumulator.create(layout.forecast_horizon)
    original_accumulator.add(probe_forecast, target, source, probe_mask)
    mutated_accumulator.add(mutated_forecast, target, source, probe_mask)
    if original_accumulator.finish() != mutated_accumulator.finish():
        raise AssertionError("unscored causal context changed forecast metrics")

    evaluation_model = CausalByteTransformer(
        ExperimentConfig(
            moduli=PROSE_ATTENTION_RELATION_MODULI,
            vocab=256,
            memory=layout.seq_len,
            d_model=96,
            heads=4,
            layers=1,
            nested_parent_masks=True,
        ),
        "phase_coupled_rotate",
        codec_seed=81274,
        transformer_seed=81275,
        token_codec_spec=Etf16NestedContextTokenCodecSpec(),
        block_transport_spec=TENSOR_BLOCK_TRANSPORT,
        coordinate_forecast_mode="dormant_head",
        forecast_seed=81276,
    ).to(device)
    byte_only_evaluation = evaluate_prose(evaluation_model, panel)
    joint_evaluation = evaluate_prose(evaluation_model, panel, layout.forecast_horizon)
    if byte_only_evaluation.byte != joint_evaluation.byte:
        raise AssertionError("joint evaluation changed byte metrics")
    if joint_evaluation.coordinate_forecast is None:
        raise AssertionError("joint evaluation omitted coordinate metrics")
    if not all(
        torch.equal(first.tokens, second.tokens)
        for first, second in zip(first_pass, second_pass, strict=True)
    ):
        raise AssertionError("fixed panel iteration is not replayable")
    if first_manifest.schedule_sha3_256 != right.epoch_manifest(0).schedule_sha3_256:
        raise AssertionError("equal schedules produced different manifest hashes")
    return {
        "prose_schedule_epoch_windows": len(first_refs),
        "prose_schedule_no_replacement": True,
        "prose_schedule_score_once_coverage": True,
        "prose_schedule_paired_boundary_replay": True,
        "prose_schedule_restore_replay": True,
        "prose_schedule_wrong_restore_rejected": True,
        "prose_fixed_panel_windows": panel.window_count,
        "prose_fixed_panel_batches": panel.batch_count,
        "prose_fixed_panel_replay": True,
        "prose_unscored_context_nll_inert": True,
        "prose_unscored_coordinate_metrics_inert": True,
        "prose_joint_evaluation_byte_parity": True,
        "prose_joint_evaluation_forecast_present": True,
    }


def self_test(device: torch.device) -> None:
    nested_coordinate_laws = self_test_nested_coordinate_laws(device)
    prose_schedule_laws = self_test_prose_window_schedules(device)
    config = ExperimentConfig(d_model=48, heads=4, layers=2, memory=8)

    readout_apex = torch.zeros(2, 8, device=device, requires_grad=True)
    readout_state = TokenReadoutState.from_hidden(
        readout_apex, torch.zeros_like(readout_apex)
    )
    backward_scalar(readout_state.log_rms_magnitude.sum())
    readout_apex_gradient = readout_apex.grad
    if readout_apex_gradient is None or not bool(
        torch.isfinite(readout_apex_gradient).all()
    ):
        raise AssertionError("zero token-readout norm produced a non-finite gradient")
    if bool(readout_apex_gradient.ne(0).any()):
        raise AssertionError("radial readout chose a direction at the exact apex")

    projective_apex = torch.zeros(2, 8, device=device, requires_grad=True)
    projective_apex_state = ProjectiveTokenState.from_paired_real(projective_apex)
    backward_scalar(
        projective_apex_state.ray.real.sum()
        + projective_apex_state.ray.imag.sum()
        + projective_apex_state.log_magnitude.sum()
    )
    projective_apex_gradient = projective_apex.grad
    if projective_apex_gradient is None or not bool(
        torch.isfinite(projective_apex_gradient).all()
    ):
        raise AssertionError("zero projective norm produced a non-finite gradient")
    if not bool(projective_apex_gradient.ne(0).any()):
        raise AssertionError("projective Cartesian path cannot recover from zero")

    polar_hidden_apex = torch.zeros(2, 8, device=device, requires_grad=True)
    polar_hidden_apex_state = PolarHiddenState.from_paired_real(polar_hidden_apex)
    backward_scalar(
        polar_hidden_apex_state.ray.real.sum()
        + polar_hidden_apex_state.ray.imag.sum()
        + polar_hidden_apex_state.log_rms_magnitude.sum()
    )
    polar_hidden_apex_gradient = polar_hidden_apex.grad
    if polar_hidden_apex_gradient is None or not bool(
        torch.isfinite(polar_hidden_apex_gradient).all()
    ):
        raise AssertionError("zero polar-hidden norm produced a non-finite gradient")
    if not bool(polar_hidden_apex_gradient.ne(0).any()):
        raise AssertionError("polar-hidden Cartesian path cannot recover from zero")

    zero_weight_linear = ComplexLinear(4, 3).to(device)
    with torch.no_grad():
        _ = zero_weight_linear.weight_real.zero_()
        _ = zero_weight_linear.weight_imag.zero_()
    zero_weight_input = ComplexPolarTensor.from_complex(
        torch.ones(2, 4, device=device, dtype=torch.complex64)
    )
    zero_weight_output = zero_weight_linear.forward_state(zero_weight_input)
    backward_scalar(
        zero_weight_output.value.real.sum()
        + zero_weight_output.value.imag.sum()
        + zero_weight_output.variation_radius.sum()
    )
    zero_weight_gradients = (
        zero_weight_linear.weight_real.grad,
        zero_weight_linear.weight_imag.grad,
    )
    if any(gradient is None for gradient in zero_weight_gradients) or not all(
        bool(torch.isfinite(gradient).all())
        for gradient in zero_weight_gradients
        if gradient is not None
    ):
        raise AssertionError(
            "zero complex-linear weights produced non-finite gradients"
        )
    if not any(
        bool(gradient.ne(0).any())
        for gradient in zero_weight_gradients
        if gradient is not None
    ):
        raise AssertionError(
            "complex-linear value path cannot recover from zero weights"
        )

    screen_study = resolve_prose_study("screen", None)
    smoke_study = resolve_prose_study("smoke", 100)
    validate_nested_scientific_design(
        screen_study,
        COORDINATE_FORECAST_MODES,
        DEFAULT_FORECAST_HORIZON,
        ("phase_coupled_rotate",),
    )
    invalid_nested_designs: tuple[
        tuple[
            tuple[CoordinateForecastMode, ...],
            int,
            tuple[ModelKind, ...],
        ],
        ...,
    ] = (
        (("dormant_head",), DEFAULT_FORECAST_HORIZON, ("phase_coupled_rotate",)),
        (COORDINATE_FORECAST_MODES, 1, ("phase_coupled_rotate",)),
        (COORDINATE_FORECAST_MODES, DEFAULT_FORECAST_HORIZON, ("phase_coupled",)),
    )
    for forecast_modes, forecast_horizon, model_kinds in invalid_nested_designs:
        try:
            validate_nested_scientific_design(
                screen_study, forecast_modes, forecast_horizon, model_kinds
            )
        except ValueError:
            pass
        else:
            raise AssertionError("scientific screen accepted an incomplete design")
    if screen_study.optimizer_updates != 1_000:
        raise AssertionError("prose screen default is not 1,000 optimizer updates")
    if screen_study.validation_updates != (100, 250, 500, 1_000):
        raise AssertionError(screen_study.validation_updates)
    if smoke_study.validation_updates != (100,):
        raise AssertionError(smoke_study.validation_updates)
    for invalid_stage in ("screen", "confirm"):
        try:
            _ = resolve_prose_study(cast(StudyStage, invalid_stage), 999)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{invalid_stage} accepted fewer than 1,000 updates")
    seed_root = "00" * 32
    screen_seeds = prose_seed_payload(seed_root, "real")
    if len(set(screen_seeds.values())) != len(screen_seeds):
        raise AssertionError("prose seed domains are not pairwise distinct")
    paired_initial_models = {
        kind: CausalByteTransformer(
            config,
            kind,
            screen_seeds["codec_initialization"],
            screen_seeds["transformer_initialization"],
        ).to(device)
        for kind in (
            cast(ModelKind, "phase_coupled"),
            cast(ModelKind, "phase_rotate"),
            cast(ModelKind, "phase_coupled_rotate"),
        )
    }
    common_initial_state_tensor_count = 0
    for left_kind, right_kind in (
        ("phase_coupled", "phase_coupled_rotate"),
        ("phase_rotate", "phase_coupled_rotate"),
    ):
        left_initial_state = paired_initial_models[
            cast(ModelKind, left_kind)
        ].state_dict()
        right_initial_state = paired_initial_models[
            cast(ModelKind, right_kind)
        ].state_dict()
        common_initial_state_names = tuple(
            sorted(left_initial_state.keys() & right_initial_state.keys())
        )
        if not common_initial_state_names:
            raise AssertionError("paired architectures exposed no common state")
        nonidentical_common_state = tuple(
            name
            for name in common_initial_state_names
            if left_initial_state[name].shape == right_initial_state[name].shape
            and not torch.equal(left_initial_state[name], right_initial_state[name])
        )
        if nonidentical_common_state:
            raise AssertionError(
                f"{left_kind}/{right_kind} initialization was not paired: "
                + ", ".join(nonidentical_common_state)
            )
        common_initial_state_tensor_count += len(common_initial_state_names)
    train_combos, _ = offset_combinations(config)
    generator = make_generator(device, 7812381)
    batch = sample_batch(config, train_combos, 4, device, generator)

    phase = RelationFeatures(config, "phase", 1).to(device)
    shift = torch.stack(
        [
            torch.randint(m, (4,), generator=generator, device=device)
            for m in config.moduli
        ],
        dim=-1,
    )
    moduli = torch.tensor(config.moduli, device=device)
    shifted = (batch.coords + shift[:, None, :]).remainder(moduli)
    invariance_error = float((phase(batch.coords) - phase(shifted)).abs().max())
    if invariance_error > 2e-5:
        raise AssertionError(f"phase translation invariance error {invariance_error}")

    random_relation = RelationFeatures(config, "random_rotate", 991).to(device)
    random_shift_error = float(
        (random_relation(batch.coords) - random_relation(shifted)).abs().mean()
    )
    if random_shift_error < 1e-3:
        raise AssertionError("random code unexpectedly became translation invariant")

    coupling = PhaseCoupling(config.d_model).to(device)
    latent = torch.randn(4, 7, config.d_model, generator=generator, device=device)
    paired_reconstruction = complex_to_paired_real(paired_real_to_complex(latent))
    if not torch.equal(paired_reconstruction, latent):
        raise AssertionError(
            "paired-real/complex representation conversion changed values"
        )
    lane_polar = ComplexPolarTensor.from_paired_real(latent)
    lane_polar_reconstruction_error = float(
        (lane_polar.to_paired_real() - latent).abs().max().detach()
    )
    lane_rotation_angle = torch.tensor(0.319, device=device)
    lane_rotated = lane_polar.rotate(lane_rotation_angle)
    lane_rotation_radius_error = float(
        (lane_rotated.radius - lane_polar.radius).abs().max().detach()
    )
    expected_lane_rotation = paired_real_to_complex(latent) * torch.polar(
        torch.ones_like(lane_rotation_angle), lane_rotation_angle
    )
    lane_rotation_value_error = float(
        (lane_rotated.to_complex() - expected_lane_rotation).abs().max().detach()
    )
    latent_complex_shape = paired_real_to_complex(latent).shape
    addend_real = torch.randn(
        latent_complex_shape,
        generator=generator,
        device=device,
        dtype=latent.dtype,
    )
    addend_imag = torch.randn(
        latent_complex_shape,
        generator=generator,
        device=device,
        dtype=latent.dtype,
    )
    addend = ComplexPolarTensor.from_complex(torch.complex(addend_real, addend_imag))
    polar_sum = lane_polar.add(addend)
    polar_addition_error = float(
        (polar_sum.to_complex() - (lane_polar.to_complex() + addend.to_complex()))
        .abs()
        .max()
        .detach()
    )
    negative_scaled = lane_polar.scale(torch.tensor(-2.0, device=device))
    polar_signed_scale_error = float(
        (negative_scaled.to_complex() + 2.0 * lane_polar.to_complex())
        .abs()
        .max()
        .detach()
    )
    zero_radius_left = torch.zeros(2, 3, 5, device=device, requires_grad=True)
    zero_phase_left = torch.randn(
        2, 3, 5, generator=generator, device=device, requires_grad=True
    )
    zero_radius_right = torch.zeros(2, 3, 5, device=device, requires_grad=True)
    zero_phase_right = torch.randn(
        2, 3, 5, generator=generator, device=device, requires_grad=True
    )
    zero_sum = ComplexPolarTensor.from_polar(zero_radius_left, zero_phase_left).add(
        ComplexPolarTensor.from_polar(zero_radius_right, zero_phase_right)
    )
    zero_sum_loss = zero_sum.radius.sum() + zero_sum.phase_evidence().abs().sum()
    backward_scalar(zero_sum_loss)
    zero_sum_gradients = (
        zero_radius_left.grad,
        zero_phase_left.grad,
        zero_radius_right.grad,
        zero_phase_right.grad,
    )
    if any(gradient is None for gradient in zero_sum_gradients):
        raise AssertionError("zero-apex addition lost an input gradient")
    zero_sum_gradient_finite = all(
        bool(torch.isfinite(gradient).all())
        for gradient in zero_sum_gradients
        if gradient is not None
    )
    if not zero_sum_gradient_finite:
        raise AssertionError("zero-apex addition produced non-finite gradients")

    cancellation_scales = torch.tensor(
        (2.0**-20, 1.0, 2.0**20), device=device, requires_grad=True
    )
    cancellation_left_phase = torch.zeros(3, device=device, requires_grad=True)
    cancellation_right_radius = cancellation_scales.detach().clone().requires_grad_()
    cancellation_right_phase = torch.full(
        (3,), math.pi, device=device, requires_grad=True
    )
    cancellation_sum = ComplexPolarTensor.from_polar(
        cancellation_scales, cancellation_left_phase
    ).add(
        ComplexPolarTensor.from_polar(
            cancellation_right_radius, cancellation_right_phase
        )
    )
    cancellation_evidence = cancellation_sum.phase_evidence()
    opposite_cancellation_relative_radius = float(
        (
            cancellation_sum.radius
            / cancellation_sum.variation_radius.clamp_min(
                torch.finfo(cancellation_sum.radius.dtype).tiny
            )
        )
        .max()
        .detach()
    )
    opposite_cancellation_evidence_max = float(
        cancellation_evidence.abs().max().detach()
    )
    cancellation_loss = (
        cancellation_evidence.real.sum() + cancellation_evidence.imag.sum()
    )
    backward_scalar(cancellation_loss)
    cancellation_gradients = (
        cancellation_scales.grad,
        cancellation_left_phase.grad,
        cancellation_right_radius.grad,
        cancellation_right_phase.grad,
    )
    if any(gradient is None for gradient in cancellation_gradients):
        raise AssertionError("opposite-phasor law lost an input gradient")
    opposite_cancellation_gradient_max = max(
        float(gradient.abs().max())
        for gradient in cancellation_gradients
        if gradient is not None
    )
    if opposite_cancellation_evidence_max != 0.0:
        raise AssertionError(
            "opposite float32 phasors escaped the phase-inert apex core"
        )
    if opposite_cancellation_gradient_max > 4.0:
        raise AssertionError(
            "opposite-phasor gradient exceeded the bounded apex policy: "
            f"{opposite_cancellation_gradient_max}"
        )

    identity_value = torch.tensor(
        (1e-20 + 2e-20j, -3.0 + 4.0j), device=device, dtype=torch.complex64
    )
    additive_identity = ComplexPolarTensor.from_complex(
        torch.zeros_like(identity_value)
    ).add(ComplexPolarTensor.from_complex(identity_value))
    if not torch.equal(additive_identity.value, identity_value):
        raise AssertionError("complex-polar addition violated 0 + z = z")

    radial_probe_radius = torch.ones(1, 8, device=device)
    radial_probe_radius[..., 0] = torch.finfo(radial_probe_radius.dtype).eps / 2.0
    radial_probe_phase = torch.zeros_like(radial_probe_radius)
    radial_probe = ComplexPolarTensor.from_polar(
        radial_probe_radius, radial_probe_phase
    )
    radial_apex_evidence_max = float(
        radial_probe.phase_evidence()[..., 0].abs().max().detach()
    )
    if radial_apex_evidence_max != 0.0:
        raise AssertionError("tiny trustworthy lane escaped the radial apex core")

    phase_evidence_scale_error = float(
        (
            radial_probe.scale(torch.tensor(7.0, device=device)).phase_evidence()
            - radial_probe.phase_evidence()
        )
        .abs()
        .max()
        .detach()
    )
    evidence_rotation_angle = torch.tensor(0.417, device=device)
    phase_evidence_equivariance_error = float(
        (
            radial_probe.rotate(evidence_rotation_angle).phase_evidence()
            - radial_probe.phase_evidence()
            * unit_complex_from_angle(evidence_rotation_angle)
        )
        .abs()
        .max()
        .detach()
    )
    if phase_evidence_scale_error > 2e-6:
        raise AssertionError(
            f"phase-evidence scale invariance error {phase_evidence_scale_error}"
        )
    if phase_evidence_equivariance_error > 2e-6:
        raise AssertionError(
            "phase-evidence unitary equivariance error "
            f"{phase_evidence_equivariance_error}"
        )

    zero_state = ComplexPolarTensor.from_polar(
        torch.zeros(3, device=device),
        torch.tensor((0.2, -1.7, 2.4), device=device),
    )
    zero_rotate_phase_error = float(
        zero_state.rotate(torch.tensor(0.8, device=device))
        .phase_evidence()
        .abs()
        .max()
        .detach()
    )
    zero_scale_phase_error = float(
        lane_polar.scale(torch.tensor(0.0, device=device))
        .phase_evidence()
        .abs()
        .max()
        .detach()
    )
    unit_probe = torch.tensor(
        (0.0 + 0.0j, 1e-12 + 2e-12j, -3.0 + 4.0j),
        device=device,
        dtype=torch.complex64,
    )
    unit_complex_modulus_error = float(
        (unit_complex(unit_probe).abs() - 1.0).abs().max().detach()
    )
    turn_probe = torch.tensor(
        ((0.0, 0.0), (1e-12, -1e-12), (-3.0, 4.0)),
        device=device,
        requires_grad=True,
    )
    bounded_turn = bounded_unitary_turn(turn_probe)
    bounded_turn_modulus_error = float((bounded_turn.abs() - 1.0).abs().max().detach())
    backward_scalar(bounded_turn.real.sum() + bounded_turn.imag.sum())
    if turn_probe.grad is None or not bool(torch.isfinite(turn_probe.grad).all()):
        raise AssertionError("bounded unitary turn produced non-finite gradients")
    if lane_polar_reconstruction_error > 2e-5:
        raise AssertionError(
            "per-lane complex-polar representation changed values by "
            f"{lane_polar_reconstruction_error}"
        )
    if lane_rotation_radius_error > 2e-6:
        raise AssertionError(
            f"polar rotation changed radii by {lane_rotation_radius_error}"
        )
    if lane_rotation_value_error > 2e-5:
        raise AssertionError(f"polar rotation law error {lane_rotation_value_error}")
    if polar_addition_error > 2e-5:
        raise AssertionError(f"polar addition law error {polar_addition_error}")
    if polar_signed_scale_error > 2e-5:
        raise AssertionError(f"polar signed-scale law error {polar_signed_scale_error}")
    if zero_rotate_phase_error != 0.0 or zero_scale_phase_error != 0.0:
        raise AssertionError("zero-radius state retained an observable phase")
    if unit_complex_modulus_error > 2e-6:
        raise AssertionError(
            f"unit-complex modulus law error {unit_complex_modulus_error}"
        )
    if bounded_turn_modulus_error > 2e-6:
        raise AssertionError(
            f"bounded unitary turn modulus error {bounded_turn_modulus_error}"
        )

    projective_hidden = ProjectiveTokenState.from_paired_real(latent)
    projective_reconstruction_error = float(
        (projective_hidden.to_paired_real() - latent).abs().max().detach()
    )
    projective_unit_error = float(
        (projective_hidden.ray.abs().square().sum(dim=-1).sqrt() - 1.0).abs().max()
    )
    polar_hidden = PolarHiddenState.from_paired_real(latent)
    polar_reconstruction_error = float(
        (polar_hidden.to_paired_real() - latent).abs().max().detach()
    )
    polar_unit_error = float(
        (polar_hidden.ray.abs().square().sum(dim=-1).sqrt() - 1.0).abs().max().detach()
    )
    prototype_real = torch.randn(13, config.d_model, generator=generator, device=device)
    projective_prototypes = ProjectiveTokenState.from_paired_real(prototype_real)
    base_affinity = fubini_study_affinity(projective_hidden, projective_prototypes)
    hidden_gauge = torch.polar(
        torch.ones(4, 7, 1, device=device),
        TAU * torch.rand(4, 7, 1, generator=generator, device=device),
    )
    prototype_gauge = torch.polar(
        torch.ones(13, 1, device=device),
        TAU * torch.rand(13, 1, generator=generator, device=device),
    )
    gauged_hidden = ProjectiveTokenState(
        projective_hidden.ray * hidden_gauge,
        projective_hidden.log_magnitude,
    )
    gauged_prototypes = ProjectiveTokenState(
        projective_prototypes.ray * prototype_gauge,
        projective_prototypes.log_magnitude,
    )
    projective_gauge_error = float(
        (fubini_study_affinity(gauged_hidden, gauged_prototypes) - base_affinity)
        .abs()
        .max()
        .detach()
    )
    if projective_reconstruction_error > 2e-5:
        raise AssertionError(
            "projective magnitude/ray representation changed values by "
            f"{projective_reconstruction_error}"
        )
    if projective_unit_error > 2e-5:
        raise AssertionError(f"projective ray unit error {projective_unit_error}")
    if polar_reconstruction_error > 2e-5:
        raise AssertionError(
            "polar hidden representation changed values by "
            f"{polar_reconstruction_error}"
        )
    if polar_unit_error > 2e-5:
        raise AssertionError(f"polar hidden unit error {polar_unit_error}")
    if projective_gauge_error > 2e-5:
        raise AssertionError(
            f"Fubini-Study gauge-invariance error {projective_gauge_error}"
        )
    angle = torch.tensor(0.731, device=device)
    global_rotation = torch.polar(torch.ones_like(angle), angle)
    latent_complex = paired_real_to_complex(latent)
    rotated_input = complex_to_paired_real(latent_complex * global_rotation)
    coupled = coupling(latent)
    coupled_rotated = coupling(rotated_input)
    expected_rotated = complex_to_paired_real(
        paired_real_to_complex(coupled) * global_rotation
    )
    equivariance_error = float(
        (coupled_rotated - expected_rotated).abs().max().detach()
    )
    before_radius = latent_complex.abs()
    after_radius = paired_real_to_complex(coupled).abs()
    radius_error = float((before_radius - after_radius).abs().max().detach())
    phase_change = float((coupled - latent).abs().mean().detach())
    if equivariance_error > 2e-5:
        raise AssertionError(f"phase coupling equivariance error {equivariance_error}")
    if radius_error > 2e-5:
        raise AssertionError(f"phase coupling radius error {radius_error}")
    if phase_change < 1e-4:
        raise AssertionError("phase coupling did not produce a nonlinear phase change")

    complex_width = config.d_model // 2
    apex_radius = torch.rand(2, 3, complex_width, generator=generator, device=device)
    apex_radius[..., 0] = 0.0
    apex_phase = TAU * torch.rand(
        2, 3, complex_width, generator=generator, device=device
    )
    changed_apex_phase = apex_phase.clone()
    changed_apex_phase[..., 0] += 1.731
    apex_state = ComplexPolarTensor.from_polar(apex_radius, apex_phase)
    equivalent_apex_state = ComplexPolarTensor.from_polar(
        apex_radius, changed_apex_phase
    )
    seed_torch(38177)
    native_phase_coupling = PolarPhaseCoupling(complex_width).to(device)
    seed_torch(38178)
    native_feed_forward = PolarRadialPhaseFeedForward(
        complex_width, 3 * complex_width
    ).to(device)
    coupling_apex_extensionality_error = float(
        (
            native_phase_coupling(apex_state).to_complex()
            - native_phase_coupling(equivalent_apex_state).to_complex()
        )
        .abs()
        .max()
        .detach()
    )
    feed_forward_apex_extensionality_error = float(
        (
            native_feed_forward(apex_state).to_complex()
            - native_feed_forward(equivalent_apex_state).to_complex()
        )
        .abs()
        .max()
        .detach()
    )
    tiny_radius = apex_radius.clone()
    tiny_radius[..., 0] = 1e-12
    tiny_state = ComplexPolarTensor.from_polar(tiny_radius, apex_phase)
    changed_tiny_state = ComplexPolarTensor.from_polar(tiny_radius, changed_apex_phase)
    coupling_near_apex_change = float(
        (
            native_phase_coupling(tiny_state).to_complex()
            - native_phase_coupling(changed_tiny_state).to_complex()
        )
        .abs()
        .max()
        .detach()
    )
    feed_forward_near_apex_change = float(
        (
            native_feed_forward(tiny_state).to_complex()
            - native_feed_forward(changed_tiny_state).to_complex()
        )
        .abs()
        .max()
        .detach()
    )
    if coupling_apex_extensionality_error != 0.0:
        raise AssertionError("phase coupling observes angle at the cone apex")
    if feed_forward_apex_extensionality_error != 0.0:
        raise AssertionError("polar feed-forward observes angle at the cone apex")
    if coupling_near_apex_change > 2e-5:
        raise AssertionError("phase coupling is discontinuous near the cone apex")
    if feed_forward_near_apex_change > 2e-5:
        raise AssertionError("polar feed-forward is discontinuous near the cone apex")

    attention_coords = batch.coords[:2, :3]
    perturbed_complex = apex_state.to_complex().clone()
    perturbed_complex[:, 1] *= torch.tensor(17.0 + 9.0j, device=device)
    perturbed_state = ComplexPolarTensor.from_complex(perturbed_complex)
    seed_torch(77713)
    noncausal_attention = PolarNativeAttention(
        config,
        RelationFeatures(config, "phase", 77713).to(device),
        complex_width,
        False,
        causal=False,
    ).to(device)
    noncausal_base = noncausal_attention(apex_state, attention_coords)
    noncausal_perturbed = noncausal_attention(perturbed_state, attention_coords)
    noncausal_future_reach = float(
        (noncausal_base.to_complex()[:, 0] - noncausal_perturbed.to_complex()[:, 0])
        .abs()
        .max()
        .detach()
    )
    seed_torch(77713)
    causal_attention = PolarNativeAttention(
        config,
        RelationFeatures(config, "phase", 77713).to(device),
        complex_width,
        False,
        causal=True,
    ).to(device)
    causal_base = causal_attention(apex_state, attention_coords)
    causal_perturbed = causal_attention(perturbed_state, attention_coords)
    causal_future_leak = float(
        (causal_base.to_complex()[:, 0] - causal_perturbed.to_complex()[:, 0])
        .abs()
        .max()
        .detach()
    )
    if noncausal_future_reach < 1e-6:
        raise AssertionError("noncausal polar attention cannot reach future tokens")
    if causal_future_leak > 2e-6:
        raise AssertionError(
            f"causal polar attention leaked future values by {causal_future_leak}"
        )

    magnitude_probe = polar_hidden.log_rms_magnitude.detach()
    observed_scale = MagnitudeConditionedResidualScale().to(device)
    initial_scale_error = float(
        (observed_scale(magnitude_probe, observe=True) - 1.0).abs().max().detach()
    )
    if initial_scale_error != 0.0:
        raise AssertionError(f"residual scale is not identity: {initial_scale_error}")
    backward_scalar(observed_scale(magnitude_probe, observe=True).sum())
    observed_weight_gradient = observed_scale.weight.grad
    if observed_weight_gradient is None or not bool(
        observed_weight_gradient.abs().gt(0).any()
    ):
        raise AssertionError("observed magnitude did not reach residual-scale weights")
    zero_scale = MagnitudeConditionedResidualScale().to(device)
    backward_scalar(zero_scale(magnitude_probe, observe=False).sum())
    zero_weight_gradient = zero_scale.weight.grad
    if zero_weight_gradient is None or not torch.equal(
        zero_weight_gradient, torch.zeros_like(zero_weight_gradient)
    ):
        raise AssertionError("forced-zero control reached residual-scale weights")

    seed_torch(73191)
    tensor_block = Block(config, phase, False, causal=True, nonlinear_phase=True).to(
        device
    )
    seed_torch(73191)
    polar_block = Block(
        config,
        phase,
        False,
        causal=True,
        nonlinear_phase=True,
        magnitude_conditioned_residuals=True,
    ).to(device)
    tensor_block_output = tensor_block(latent, batch.coords[:, : latent.shape[1]])
    polar_block_output = polar_block.forward_polar(
        PolarHiddenState.from_paired_real(latent),
        batch.coords[:, : latent.shape[1]],
        observe_magnitude=False,
    ).to_paired_real()
    tensor_polar_equivalence_error = float(
        (tensor_block_output - polar_block_output).abs().max().detach()
    )
    if tensor_polar_equivalence_error > 2e-5:
        raise AssertionError(
            "identity polar block differs from tensor block by "
            f"{tensor_polar_equivalence_error}"
        )

    model = CoordinateTransformer(config, "phase_coupled_rotate", 8128).to(device)
    logits = model(batch)
    loss = F.cross_entropy(logits, batch.target)
    backward_scalar(loss)
    if logits.shape != (4, config.vocab):
        raise AssertionError(logits.shape)
    if not all(
        torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
        if parameter.grad is not None
    ):
        raise AssertionError("non-finite gradient")
    if len(model.blocks) < 2:
        raise AssertionError("self-test must cover a multilayer model")

    prose = ProseBatch(
        tokens=batch.value_ids.remainder(256),
        targets=torch.roll(batch.value_ids.remainder(256), shifts=-1, dims=1),
        coords=batch.coords,
        flags=torch.zeros(
            *batch.value_ids.shape,
            len(PROSE_CONTEXT_FLAG_NAMES),
            device=device,
            dtype=torch.long,
        ),
        score_mask=torch.ones_like(batch.value_ids, dtype=torch.bool),
    )
    panel_document = ProseDocument(
        "panel-probe",
        prose.tokens[0],
        prose.coords[0],
        prose.flags[0],
        SourceProvenance(
            torch.zeros(prose.tokens.shape[1], 3, device=device, dtype=torch.long)
        ),
    )
    panel_layout = ProseWindowLayout((panel_document,), 4, 1, device)
    panel_left = tuple(FixedProsePanel.create(panel_layout, batch_size=2))
    panel_right = tuple(FixedProsePanel.create(panel_layout, batch_size=2))
    for left_batch, right_batch in zip(panel_left, panel_right, strict=True):
        if not all(
            torch.equal(left, right)
            for left, right in (
                (left_batch.tokens, right_batch.tokens),
                (left_batch.targets, right_batch.targets),
                (left_batch.coords, right_batch.coords),
                (left_batch.flags, right_batch.flags),
                (
                    prose_batch_score_mask(left_batch),
                    prose_batch_score_mask(right_batch),
                ),
            )
        ):
            raise AssertionError("fixed prose panel did not reproduce exactly")
    flag_probe_tokens = torch.tensor(
        (ord("A"), ord("b"), 10, 10, ord(" "), ord("C"), ord("."), 0x80),
        device=device,
    )
    flag_probe = prose_context_flags(flag_probe_tokens).bool()
    flag_name_to_index = {
        name: index for index, name in enumerate(PROSE_CONTEXT_FLAG_NAMES)
    }
    required_flags = (
        (0, "document_start"),
        (0, "line_start"),
        (0, "word_start"),
        (0, "ascii_uppercase"),
        (4, "paragraph_start"),
        (4, "indentation"),
        (5, "word_start"),
        (5, "ascii_uppercase"),
        (7, "after_sentence_terminal"),
        (7, "utf8_continuation"),
    )
    if not all(
        flag_probe[row, flag_name_to_index[name]] for row, name in required_flags
    ):
        raise AssertionError("typed prose flag extraction violated a fixture law")
    real_codec = RealTiedTokenCodec(256, config.d_model).to(device)
    real_codec_parameters = trainable_parameter_count(real_codec)
    expected_real_codec_parameters = 256 * config.d_model
    if real_codec_parameters != expected_real_codec_parameters:
        raise AssertionError(
            f"real codec parameter count {real_codec_parameters} != "
            f"{expected_real_codec_parameters}"
        )

    moment_codec_spec = PhaseMomentTokenCodecSpec()
    moment_embedding = PhaseMomentTokenCodec(256, config.d_model, moment_codec_spec).to(
        device
    )
    moment_codec_parameters = trainable_parameter_count(moment_embedding)
    moment_measure = moment_embedding.measure
    expected_moment_codec_parameters = (
        256 * (moment_measure.atoms - 1)
        + 256 * moment_measure.atoms
        + 256 * moment_measure.atoms * moment_measure.value_channels
        + 1
    )
    if moment_codec_parameters != expected_moment_codec_parameters:
        raise AssertionError(
            f"phase-moment codec parameter count {moment_codec_parameters} != "
            f"{expected_moment_codec_parameters}"
        )
    shift_angle = torch.tensor(0.417, device=device)
    base_moments = moment_measure.complex_moments()
    shifted_moments = moment_measure.complex_moments(shift_angle)
    harmonic = torch.arange(
        moment_measure.moments, device=device, dtype=shift_angle.dtype
    )
    expected_moments = (
        base_moments
        * torch.polar(torch.ones_like(harmonic), harmonic * shift_angle)[None, :, None]
    )
    moment_covariance_error = float(
        (shifted_moments - expected_moments).abs().max().detach()
    )
    if moment_covariance_error > 2e-5:
        raise AssertionError(
            f"phase-moment translation covariance error {moment_covariance_error}"
        )

    position_coords = prose.coords.clone()
    position_coords[..., 3] = torch.arange(prose.tokens.shape[1], device=device)[
        None, :
    ]
    encoding_input = TokenEncodingInput(prose.tokens, position_coords, prose.flags)
    base_embedding = moment_measure(prose.tokens)
    semantic_embedding = apply_phase_lane_layout(
        base_embedding, encoding_input, SemanticOnlyPhaseLayout()
    )
    global_embedding = apply_phase_lane_layout(
        base_embedding, encoding_input, GlobalPositionPhaseLayout()
    )
    split_embedding = apply_phase_lane_layout(
        base_embedding, encoding_input, SplitReferencePhaseLayout()
    )
    if not torch.equal(semantic_embedding, base_embedding):
        raise AssertionError("semantic-only layout changed the byte embedding")
    base_complex = paired_real_to_complex(base_embedding)
    global_complex = paired_real_to_complex(global_embedding)
    split_complex = paired_real_to_complex(split_embedding)
    position_angle = TAU * position_coords[..., 3].float() / 257
    expected_rotation = torch.polar(torch.ones_like(position_angle), position_angle)[
        ..., None
    ]
    global_layout_error = float(
        (global_complex - base_complex * expected_rotation).abs().max().detach()
    )
    complex_split = base_complex.shape[-1] // 2
    split_reference_error = float(
        (split_complex[..., :complex_split] - base_complex[..., :complex_split])
        .abs()
        .max()
        .detach()
    )
    split_position_error = float(
        (
            split_complex[..., complex_split:]
            - base_complex[..., complex_split:] * expected_rotation
        )
        .abs()
        .max()
        .detach()
    )
    global_radius_error = float(
        (global_complex.abs() - base_complex.abs()).abs().max().detach()
    )
    if global_layout_error > 2e-5:
        raise AssertionError(f"global position phase error {global_layout_error}")
    if split_reference_error != 0.0:
        raise AssertionError(f"split reference changed by {split_reference_error}")
    if split_position_error > 2e-5:
        raise AssertionError(f"split position phase error {split_position_error}")
    if global_radius_error > 2e-5:
        raise AssertionError(f"positional rotation radius error {global_radius_error}")
    zero_position_coords = position_coords.clone()
    zero_position_coords[..., 3] = 0
    zero_position_input = TokenEncodingInput(
        prose.tokens, zero_position_coords, prose.flags
    )
    zero_position_global = apply_phase_lane_layout(
        base_embedding, zero_position_input, GlobalPositionPhaseLayout()
    )
    zero_position_split = apply_phase_lane_layout(
        base_embedding, zero_position_input, SplitReferencePhaseLayout()
    )
    if not torch.equal(zero_position_global, base_embedding):
        raise AssertionError("zero global position was not the identity")
    if not torch.equal(zero_position_split, base_embedding):
        raise AssertionError("zero split position was not the identity")
    if float((global_embedding - base_embedding).abs().mean().detach()) < 1e-4:
        raise AssertionError("global positional phase did not change the embedding")

    layout_codecs: list[PhaseMomentTokenCodec] = []
    for layout in (
        SemanticOnlyPhaseLayout(),
        GlobalPositionPhaseLayout(),
        SplitReferencePhaseLayout(),
    ):
        seed_torch(77731)
        layout_codecs.append(
            PhaseMomentTokenCodec(
                256,
                config.d_model,
                PhaseMomentTokenCodecSpec(layout=layout),
            ).to(device)
        )
    layout_parameter_counts = tuple(
        trainable_parameter_count(codec) for codec in layout_codecs
    )
    if len(set(layout_parameter_counts)) != 1:
        raise AssertionError(
            f"phase layouts changed parameters {layout_parameter_counts}"
        )
    reference_parameters = tuple(layout_codecs[0].named_parameters())
    for codec in layout_codecs[1:]:
        candidate_parameters = tuple(codec.named_parameters())
        if tuple(name for name, _ in candidate_parameters) != tuple(
            name for name, _ in reference_parameters
        ):
            raise AssertionError("phase layouts changed parameter names")
        if not all(
            torch.equal(reference, candidate)
            for (_, reference), (_, candidate) in zip(
                reference_parameters, candidate_parameters, strict=True
            )
        ):
            raise AssertionError("phase layouts changed parameter initialization")

    quadrant_codec = QuadrantBitTokenCodec(256, 96, QuadrantBitTokenCodecSpec()).to(
        device
    )
    if trainable_parameter_count(quadrant_codec) != 1:
        raise AssertionError("fixed quadrant-bit codec should learn only logit scale")
    quadrant_complex = paired_real_to_complex(quadrant_codec.prototype_table)
    quadrant_component_error = float(
        torch.minimum(
            (quadrant_complex - torch.ones_like(quadrant_complex)).abs(),
            (quadrant_complex - 1j * torch.ones_like(quadrant_complex)).abs(),
        )
        .max()
        .detach()
    )
    if quadrant_component_error != 0.0:
        raise AssertionError(
            f"quadrant-bit prototype escaped {{1, i}} by {quadrant_component_error}"
        )
    normalized_quadrant = F.normalize(quadrant_codec.prototype_table, dim=-1)
    quadrant_cosine = normalized_quadrant @ normalized_quadrant.T
    all_bytes = torch.arange(256, device=device, dtype=torch.long)[:, None]
    all_bits = ((all_bytes >> torch.arange(8, device=device)) & 1).bool()
    expected_bit_cosine = (
        all_bits[:, None, :].eq(all_bits[None, :, :]).float().mean(dim=-1)
    )
    quadrant_cosine_error = float(
        (quadrant_cosine - expected_bit_cosine).abs().max().detach()
    )
    if quadrant_cosine_error > 2e-6:
        raise AssertionError(
            f"quadrant-bit cosine/Hamming law error {quadrant_cosine_error}"
        )
    split_quadrant_codec = QuadrantBitTokenCodec(
        256, 96, QuadrantBitTokenCodecSpec(layout=SplitReferencePhaseLayout())
    ).to(device)
    split_quadrant = paired_real_to_complex(split_quadrant_codec.prototype_table)
    reference_replicas = split_quadrant[:, :24].reshape(256, 3, 8)
    rotated_replicas = split_quadrant[:, 24:].reshape(256, 3, 8)
    if not torch.equal(reference_replicas, rotated_replicas):
        raise AssertionError("split quadrant halves do not encode the same full byte")
    if not torch.equal(
        reference_replicas, reference_replicas[:, :1].expand_as(reference_replicas)
    ):
        raise AssertionError("quadrant-bit replicas disagree within a split half")

    etf_flags = prose.flags.clone()
    etf_flags[..., 0] = torch.arange(prose.tokens.shape[1], device=device).remainder(2)[
        None, :
    ]
    etf_input = TokenEncodingInput(prose.tokens, position_coords, etf_flags)
    etf_control_codec = Etf16Context32TokenCodec(
        256,
        96,
        Etf16Context32TokenCodecSpec(arm=ZERO_CONTEXT_ARM),
    ).to(device)
    etf_typed_codec = Etf16Context32TokenCodec(
        256,
        96,
        Etf16Context32TokenCodecSpec(arm=FULL_CONTEXT_ARM),
    ).to(device)
    if trainable_parameter_count(etf_control_codec) != 1:
        raise AssertionError("fixed ETF/context codec should learn only logit scale")
    if trainable_parameter_count(etf_typed_codec) != 1:
        raise AssertionError("typed ETF/context codec changed the parameter budget")
    etf_control_state = etf_control_codec(etf_input)
    etf_typed_state = etf_typed_codec(etf_input)
    expected_etf_shape = (*prose.tokens.shape, 48)
    if etf_control_state.radius.shape != expected_etf_shape:
        raise AssertionError(etf_control_state.radius.shape)
    if etf_typed_state.radius.shape != expected_etf_shape:
        raise AssertionError(etf_typed_state.radius.shape)
    etf_control_norm_error = float(
        (etf_control_state.radius.square().sum(dim=-1).sqrt() - 1.0)
        .abs()
        .max()
        .detach()
    )
    etf_typed_norm_error = float(
        (etf_typed_state.radius.square().sum(dim=-1).sqrt() - 1.0).abs().max().detach()
    )
    if etf_control_norm_error > 2e-6 or etf_typed_norm_error > 2e-6:
        raise AssertionError(
            "ETF/context codeword norm changed: "
            f"{etf_control_norm_error}, {etf_typed_norm_error}"
        )
    etf_semantic_value_error = float(
        (
            etf_control_state.to_complex()[..., :16]
            - etf_typed_state.to_complex()[..., :16]
        )
        .abs()
        .max()
        .detach()
    )
    etf_context_radius_error = float(
        (etf_control_state.radius[..., 16:] - etf_typed_state.radius[..., 16:])
        .abs()
        .max()
        .detach()
    )
    if etf_semantic_value_error > 2e-6:
        raise AssertionError(
            f"typed context changed ETF semantics by {etf_semantic_value_error}"
        )
    if etf_context_radius_error > 2e-6:
        raise AssertionError(
            f"typed context changed context energy by {etf_context_radius_error}"
        )
    etf_control_phase = etf_control_state.diagnostic_phase()
    etf_typed_phase = etf_typed_state.diagnostic_phase()
    if not torch.equal(
        etf_control_phase[..., 16:],
        torch.zeros_like(etf_control_phase[..., 16:]),
    ):
        raise AssertionError("constant-context control has nonzero phases")
    expected_flag_phase = (math.pi / 2.0) * etf_flags.float()
    etf_flag_phase_error = float(
        (etf_typed_phase[..., 32:40] - expected_flag_phase).abs().max().detach()
    )
    if etf_flag_phase_error > 2e-6:
        raise AssertionError(f"ETF flag phase law error {etf_flag_phase_error}")
    etf_reference_gauge_error = float(etf_typed_phase[..., 40:].abs().max().detach())
    if etf_reference_gauge_error != 0.0:
        raise AssertionError(
            "reserved context lanes left the distinguished all-zero angle gauge"
        )
    etf_context_change = float(
        (
            etf_typed_state.to_complex()[..., 16:]
            - etf_control_state.to_complex()[..., 16:]
        )
        .abs()
        .mean()
        .detach()
    )
    if etf_context_change < 1e-3:
        raise AssertionError("typed context failed to alter contextual phases")

    context_arm_states = tuple(
        Etf16Context32TokenCodec(256, 96, Etf16Context32TokenCodecSpec(arm=arm)).to(
            device
        )(etf_input)
        for arm in CONTEXT_FACTOR_ARMS
    )
    if tuple(arm.arm_id for arm in CONTEXT_FACTOR_ARMS) != tuple(
        f"{bits:04b}" for bits in range(16)
    ):
        raise AssertionError("context factor arm enumeration is not canonical")
    context_seed_payloads = tuple(
        prose_seed_payload(
            seed_root,
            Etf16Context32TokenCodecSpec(arm=arm).kind,
        )
        for arm in CONTEXT_FACTOR_ARMS
    )
    if not all(
        payload == context_seed_payloads[0] for payload in context_seed_payloads
    ):
        raise AssertionError("context arm identity changed a seed domain")
    context_banks: tuple[tuple[int, int, ContextFactorName], ...] = (
        (16, 24, "position"),
        (24, 28, "line"),
        (28, 32, "paragraph"),
        (32, 40, "flags"),
    )
    full_context_phase = context_arm_states[-1].diagnostic_phase()
    reference_context_radius = context_arm_states[0].radius[..., 16:]
    context_arm_radius_max_error = 0.0
    context_arm_radius_tolerance = (
        2.0
        * torch.finfo(reference_context_radius.dtype).eps
        * float(reference_context_radius.max().detach())
    )
    reference_semantics = context_arm_states[0].value[..., :16]
    context_arm_phases: list[Tensor] = []
    for arm, arm_state in zip(CONTEXT_FACTOR_ARMS, context_arm_states, strict=True):
        arm_radius_error = float(
            (arm_state.radius[..., 16:] - reference_context_radius).abs().max().detach()
        )
        context_arm_radius_max_error = max(
            context_arm_radius_max_error, arm_radius_error
        )
        if arm_radius_error > context_arm_radius_tolerance:
            raise AssertionError(
                f"context arm {arm.arm_id} changed context radii by "
                f"{arm_radius_error} > {context_arm_radius_tolerance}"
            )
        if not torch.equal(arm_state.value[..., :16], reference_semantics):
            raise AssertionError(f"context arm {arm.arm_id} changed ETF semantics")
        arm_phase = arm_state.diagnostic_phase()
        context_arm_phases.append(arm_phase)
        for start, stop, factor in context_banks:
            expected_phase = (
                full_context_phase[..., start:stop]
                if arm.is_active(factor)
                else torch.zeros_like(arm_phase[..., start:stop])
            )
            if not torch.equal(arm_phase[..., start:stop], expected_phase):
                raise AssertionError(
                    f"context arm {arm.arm_id} violated bank {start}:{stop}"
                )
        if not torch.equal(arm_phase[..., 40:], torch.zeros_like(arm_phase[..., 40:])):
            raise AssertionError(f"context arm {arm.arm_id} moved reserved lanes")
    for left_index, left_phase in enumerate(context_arm_phases):
        for right_phase in context_arm_phases[left_index + 1 :]:
            if torch.equal(left_phase, right_phase):
                raise AssertionError("two context treatment arms encoded identically")

    learned_gain_spec = LearnedContextRadialGains(1e-2)
    learned_gain_codec = Etf16Context32TokenCodec(
        256,
        96,
        Etf16Context32TokenCodecSpec(
            arm=FULL_CONTEXT_ARM,
            radial_gains=learned_gain_spec,
        ),
    ).to(device)
    if trainable_parameter_count(learned_gain_codec) != 5:
        raise AssertionError("learned context gains should add exactly four scalars")
    learned_identity_state = learned_gain_codec(etf_input)
    learned_identity_error = float(
        (learned_identity_state.value - etf_typed_state.value).abs().max().detach()
    )
    if learned_identity_error != 0.0:
        raise AssertionError(
            f"unit context gains failed to replay fixed encoding: {learned_identity_error}"
        )
    initial_gain_penalty = learned_gain_codec.radial_gain_penalty()
    if initial_gain_penalty is None:
        raise AssertionError("learned context gains omitted their explicit penalty")
    initial_gain_penalty_error = abs(float(initial_gain_penalty.detach()) - 1e-2)
    if initial_gain_penalty_error > 2e-8:
        raise AssertionError(
            f"context gain penalty normalization error {initial_gain_penalty_error}"
        )
    backward_scalar(initial_gain_penalty)
    learned_log_gains = learned_gain_codec.context_log_radial_gains
    if learned_log_gains is None or learned_log_gains.grad is None:
        raise AssertionError("context gain penalty lost its gradient")
    penalty_gradient = learned_log_gains.grad.detach()
    if not bool(penalty_gradient[:3].ne(0.0).all()):
        raise AssertionError("hierarchy gain L2 failed to pressure an active factor")
    if float(penalty_gradient[3]) != 0.0:
        raise AssertionError("hierarchy gain L2 incorrectly pressured the flag bank")
    learned_gain_codec.zero_grad(set_to_none=True)
    requested_gains = torch.tensor((0.5, 2.0, 0.25, 3.0), device=device)
    with torch.no_grad():
        learned_log_gains.copy_(requested_gains.log())
    changed_gain_state = learned_gain_codec(etf_input)
    changed_to_fixed_radius_ratio = (
        changed_gain_state.radius[..., 16:] / etf_typed_state.radius[..., 16:]
    )
    expected_radius_ratio = torch.cat(
        (
            requested_gains[0].expand(8),
            requested_gains[1].expand(4),
            requested_gains[2].expand(4),
            requested_gains[3].expand(8),
            torch.ones(8, device=device),
        )
    )
    learned_gain_radius_error = float(
        (changed_to_fixed_radius_ratio - expected_radius_ratio).abs().max().detach()
    )
    if learned_gain_radius_error > 2e-6:
        raise AssertionError(
            f"context radial gain law error {learned_gain_radius_error}"
        )
    learned_gain_phase_error = float(
        (
            changed_gain_state.diagnostic_phase()[..., 16:]
            - etf_typed_state.diagnostic_phase()[..., 16:]
        )
        .abs()
        .max()
        .detach()
    )
    if learned_gain_phase_error > 2e-6:
        raise AssertionError(
            f"positive context radial gain changed phase by {learned_gain_phase_error}"
        )
    flag_penalty_before = learned_gain_codec.radial_gain_penalty()
    if flag_penalty_before is None:
        raise AssertionError("learned context gain penalty vanished")
    with torch.no_grad():
        learned_log_gains[3].add_(2.0)
    flag_penalty_after = learned_gain_codec.radial_gain_penalty()
    if flag_penalty_after is None or not torch.equal(
        flag_penalty_before, flag_penalty_after
    ):
        raise AssertionError("flag gain leaked into hierarchy-only L2")
    partially_active_codec = Etf16Context32TokenCodec(
        256,
        96,
        Etf16Context32TokenCodecSpec(
            arm=ContextFactorArm.from_id("1000"),
            radial_gains=LearnedContextRadialGains(1e-2),
        ),
    ).to(device)
    partially_active_before = partially_active_codec(etf_input).value.detach().clone()
    partially_active_log_gains = partially_active_codec.context_log_radial_gains
    if partially_active_log_gains is None:
        raise AssertionError("partially active learned codec omitted its gains")
    with torch.no_grad():
        partially_active_log_gains[1:].fill_(2.0)
    partially_active_after = partially_active_codec(etf_input).value.detach()
    if not torch.equal(partially_active_before, partially_active_after):
        raise AssertionError("inactive stored gains changed an encoded token")

    etf_config = ExperimentConfig(d_model=96, heads=4, layers=2, memory=8)
    reference_arm_model = CausalByteTransformer(
        etf_config,
        "phase_coupled",
        1701,
        99021,
        Etf16Context32TokenCodecSpec(arm=ZERO_CONTEXT_ARM),
    )
    reference_arm_parameters = trainable_parameter_count(reference_arm_model)
    reference_arm_state = {
        name: value.detach().clone()
        for name, value in reference_arm_model.state_dict().items()
    }
    for arm in CONTEXT_FACTOR_ARMS[1:]:
        candidate_arm_model = CausalByteTransformer(
            etf_config,
            "phase_coupled",
            1701,
            99021,
            Etf16Context32TokenCodecSpec(arm=arm),
        )
        if trainable_parameter_count(candidate_arm_model) != reference_arm_parameters:
            raise AssertionError(f"context arm {arm.arm_id} changed model parameters")
        candidate_state = candidate_arm_model.state_dict()
        if tuple(candidate_state) != tuple(reference_arm_state):
            raise AssertionError(f"context arm {arm.arm_id} changed state names")
        if not all(
            torch.equal(candidate_state[name], reference_value)
            for name, reference_value in reference_arm_state.items()
        ):
            raise AssertionError(f"context arm {arm.arm_id} changed initialization")

    etf_control_model = CausalByteTransformer(
        etf_config,
        "phase_coupled",
        1701,
        99021,
        Etf16Context32TokenCodecSpec(arm=ZERO_CONTEXT_ARM),
    ).to(device)
    etf_typed_model = CausalByteTransformer(
        etf_config,
        "phase_coupled",
        1701,
        99021,
        Etf16Context32TokenCodecSpec(arm=FULL_CONTEXT_ARM),
    ).to(device)
    if trainable_parameter_count(etf_control_model) != trainable_parameter_count(
        etf_typed_model
    ):
        raise AssertionError("ETF context arms have unequal parameter counts")
    etf_control_logits = etf_control_model(prose)
    etf_typed_logits = etf_typed_model(prose)
    if float((etf_control_logits - etf_typed_logits).abs().mean().detach()) < 1e-5:
        raise AssertionError("typed ETF context did not reach multilayer logits")
    etf_typed_loss = F.cross_entropy(
        etf_typed_logits.flatten(0, 1), prose.targets.flatten()
    )
    backward_scalar(etf_typed_loss)
    if not all(
        torch.isfinite(parameter.grad).all()
        for parameter in etf_typed_model.parameters()
        if parameter.grad is not None
    ):
        raise AssertionError("non-finite ETF/context multilayer gradient")

    native_polar_model = CausalByteTransformer(
        etf_config,
        "phase_coupled",
        1702,
        99021,
        Etf16Context32TokenCodecSpec(arm=FULL_CONTEXT_ARM),
        NativePolarBlockTransport(),
    ).to(device)
    native_polar_logits = native_polar_model(prose)
    native_polar_loss = F.cross_entropy(
        native_polar_logits.flatten(0, 1), prose.targets.flatten()
    )
    backward_scalar(native_polar_loss)
    if native_polar_logits.shape != (4, config.memory + 1, 256):
        raise AssertionError(native_polar_logits.shape)
    if not all(
        torch.isfinite(parameter.grad).all()
        for parameter in native_polar_model.parameters()
        if parameter.grad is not None
    ):
        raise AssertionError("non-finite native-polar multilayer gradient")
    native_polar_parameters = trainable_parameter_count(native_polar_model)

    matched_widths = exact_matched_native_polar_widths(
        etf_config,
        nonlinear_phase=True,
        rotate_values=False,
    )
    matched_native_model = CausalByteTransformer(
        etf_config,
        "phase_coupled",
        1702,
        99021,
        Etf16Context32TokenCodecSpec(arm=FULL_CONTEXT_ARM),
        ParameterMatchedNativePolarBlockTransport(),
    ).to(device)
    if matched_native_model.native_widths != matched_widths:
        raise AssertionError("matched polar model ignored its derived width budget")
    if matched_widths.attention_complex % etf_config.heads:
        raise AssertionError("matched polar attention width is not head-aligned")
    matched_native_parameters = trainable_parameter_count(matched_native_model)
    matched_budget_error = matched_native_parameters - trainable_parameter_count(
        etf_typed_model
    )
    if matched_budget_error != 0:
        raise AssertionError(
            f"exact native parameter budget differs by {matched_budget_error}"
        )
    matched_block_parameters = native_polar_block_parameter_count(
        etf_config,
        matched_widths,
        nonlinear_phase=True,
        rotate_values=False,
    )
    paired_block_parameters = paired_real_block_parameter_count(
        etf_config,
        nonlinear_phase=True,
        rotate_values=False,
    )
    if matched_block_parameters != paired_block_parameters:
        raise AssertionError("native and paired-real block budgets differ")
    matched_codec_parameters = trainable_parameter_count(
        matched_native_model.token_codec
    )
    expected_matched_transformer_parameters = (
        etf_config.layers * matched_block_parameters + etf_config.d_model
    )
    if matched_native_parameters != (
        expected_matched_transformer_parameters + matched_codec_parameters
    ):
        raise AssertionError("analytic native parameter budget disagrees with PyTorch")
    if matched_native_model.final_gauge is None:
        raise AssertionError("exact matched model lacks final diagonal gauge")
    calibrated = matched_native_model.final_gauge(etf_typed_state)
    final_gauge_identity_error = float(
        (calibrated.to_complex() - etf_typed_state.to_complex()).abs().max().detach()
    )
    final_gauge_radius_error = float(
        (calibrated.radius - etf_typed_state.radius).abs().max().detach()
    )
    if final_gauge_identity_error != 0.0 or final_gauge_radius_error != 0.0:
        raise AssertionError("zero-initialized final gauge is not an exact identity")
    matched_native_logits = matched_native_model(prose)
    matched_native_loss = F.cross_entropy(
        matched_native_logits.flatten(0, 1), prose.targets.flatten()
    )
    backward_scalar(matched_native_loss)
    if not all(
        torch.isfinite(parameter.grad).all()
        for parameter in matched_native_model.parameters()
        if parameter.grad is not None
    ):
        raise AssertionError("non-finite matched-native multilayer gradient")

    paired_real_model = CausalByteTransformer(
        config, "phase_coupled", 1201, 88191, RealTokenCodecSpec()
    ).to(device)
    paired_phase_model = CausalByteTransformer(
        config, "phase_coupled", 1202, 88191, moment_codec_spec
    ).to(device)
    real_transformer_parameters = tuple(
        (name, parameter)
        for name, parameter in paired_real_model.named_parameters()
        if not name.startswith("token_codec.")
    )
    phase_transformer_parameters = tuple(
        (name, parameter)
        for name, parameter in paired_phase_model.named_parameters()
        if not name.startswith("token_codec.")
    )
    if tuple(name for name, _ in real_transformer_parameters) != tuple(
        name for name, _ in phase_transformer_parameters
    ):
        raise AssertionError("codec choice changed transformer parameter names")
    if not all(
        torch.equal(real_parameter, phase_parameter)
        for (_, real_parameter), (_, phase_parameter) in zip(
            real_transformer_parameters, phase_transformer_parameters, strict=True
        )
    ):
        raise AssertionError("codec choice changed paired transformer initialization")

    projective_codec_spec = ProjectivePhaseMomentTokenCodecSpec(
        magnitude_power=LearnedMagnitudePower(1.0)
    )
    projective_codec = ProjectivePhaseMomentTokenCodec(
        256, config.d_model, projective_codec_spec
    ).to(device)
    projective_codec_parameters = trainable_parameter_count(projective_codec)
    expected_projective_codec_parameters = expected_moment_codec_parameters + 1
    if projective_codec_parameters != expected_projective_codec_parameters:
        raise AssertionError(
            f"projective codec parameter count {projective_codec_parameters} != "
            f"{expected_projective_codec_parameters}"
        )
    zero_magnitude = torch.zeros(4, 7, 1, device=device)
    unit_magnitude = torch.ones(4, 7, 1, device=device)
    zero_magnitude_logits = projective_codec.decode(
        TokenReadoutState(latent, zero_magnitude)
    )
    unit_magnitude_logits = projective_codec.decode(
        TokenReadoutState(latent, unit_magnitude)
    )
    magnitude_modulation_error = float(
        (unit_magnitude_logits - math.e * zero_magnitude_logits).abs().max().detach()
    )
    if magnitude_modulation_error > 2e-4:
        raise AssertionError(
            f"attached-magnitude modulation error {magnitude_modulation_error}"
        )

    fixed_projective_codec = ProjectivePhaseMomentTokenCodec(
        256,
        config.d_model,
        ProjectivePhaseMomentTokenCodecSpec(magnitude_power=FixedMagnitudePower(0.0)),
    ).to(device)
    if fixed_projective_codec.magnitude_power.requires_grad:
        raise AssertionError("fixed magnitude power unexpectedly requires a gradient")
    if trainable_parameter_count(fixed_projective_codec) != moment_codec_parameters:
        raise AssertionError(
            "fixed projective codec has an unexpected trainable budget"
        )
    fixed_zero_logits = fixed_projective_codec.decode(
        TokenReadoutState(latent, zero_magnitude)
    )
    fixed_unit_logits = fixed_projective_codec.decode(
        TokenReadoutState(latent, unit_magnitude)
    )
    fixed_magnitude_invariance_error = float(
        (fixed_unit_logits - fixed_zero_logits).abs().max().detach()
    )
    if fixed_magnitude_invariance_error > 2e-5:
        raise AssertionError(
            f"fixed magnitude invariance error {fixed_magnitude_invariance_error}"
        )

    prose_model = CausalByteTransformer(
        config, "phase_coupled", 99181, 99182, moment_codec_spec
    ).to(device)
    prose_logits = prose_model(prose)
    prose_loss = F.cross_entropy(prose_logits.flatten(0, 1), prose.targets.flatten())
    backward_scalar(prose_loss)
    if prose_logits.shape != (4, config.memory + 1, 256):
        raise AssertionError(prose_logits.shape)
    if not all(
        torch.isfinite(parameter.grad).all()
        for parameter in prose_model.parameters()
        if parameter.grad is not None
    ):
        raise AssertionError("non-finite causal prose gradient")

    projective_prose_model = CausalByteTransformer(
        config, "phase_coupled", 99181, 99183, projective_codec_spec
    ).to(device)
    projective_prose_logits = projective_prose_model(prose)
    projective_prose_loss = F.cross_entropy(
        projective_prose_logits.flatten(0, 1), prose.targets.flatten()
    )
    backward_scalar(projective_prose_loss)
    if projective_prose_logits.shape != (4, config.memory + 1, 256):
        raise AssertionError(projective_prose_logits.shape)
    if not all(
        torch.isfinite(parameter.grad).all()
        for parameter in projective_prose_model.parameters()
        if parameter.grad is not None
    ):
        raise AssertionError("non-finite projective causal prose gradient")

    fixed_projective_spec = ProjectivePhaseMomentTokenCodecSpec(
        magnitude_power=FixedMagnitudePower(0.0)
    )
    seed_torch(44119)
    zero_transport_model = CausalByteTransformer(
        config,
        "phase_coupled",
        7723,
        44119,
        fixed_projective_spec,
        ZeroSignalMagnitudeTransport(),
    ).to(device)
    seed_torch(44119)
    observed_transport_model = CausalByteTransformer(
        config,
        "phase_coupled",
        7723,
        44119,
        fixed_projective_spec,
        ObservedMagnitudeTransport(),
    ).to(device)
    zero_transport_parameters = trainable_parameter_count(zero_transport_model)
    observed_transport_parameters = trainable_parameter_count(observed_transport_model)
    if zero_transport_parameters != observed_transport_parameters:
        raise AssertionError(
            "paired magnitude transports have unequal parameter counts: "
            f"{zero_transport_parameters} != {observed_transport_parameters}"
        )
    zero_transport_logits = zero_transport_model(prose)
    observed_transport_logits = observed_transport_model(prose)
    zero_traced_logits, zero_block_traces = (
        zero_transport_model.forward_with_block_traces(prose)
    )
    trace_observational_error = float(
        (zero_transport_logits - zero_traced_logits).abs().max().detach()
    )
    if trace_observational_error != 0.0:
        raise AssertionError(
            f"block tracing changed logits by {trace_observational_error}"
        )
    if len(zero_block_traces) != config.layers:
        raise AssertionError("block trace count does not match layer count")
    trace_payloads = tuple(trace.payload() for trace in zero_block_traces)
    if len(json.dumps(trace_payloads)) < 2:
        raise AssertionError("block traces did not serialize")
    paired_transport_initial_error = float(
        (zero_transport_logits - observed_transport_logits).abs().max().detach()
    )
    if paired_transport_initial_error != 0.0:
        raise AssertionError(
            "paired magnitude transports differ at initialization by "
            f"{paired_transport_initial_error}"
        )
    print(
        json.dumps(
            {
                "self_test": "passed",
                "device": str(device),
                "deterministic_runtime": deterministic_runtime_payload(),
                **nested_coordinate_laws,
                **prose_schedule_laws,
                "token_readout_apex_gradient_finite": True,
                "projective_apex_gradient_finite": True,
                "projective_apex_recovery_gradient_nonzero": True,
                "polar_hidden_apex_gradient_finite": True,
                "polar_hidden_apex_recovery_gradient_nonzero": True,
                "complex_linear_zero_weight_gradient_finite": True,
                "complex_linear_zero_weight_recovery_gradient_nonzero": True,
                "nested_scientific_design_guard": True,
                "prose_seed_domains_pairwise_distinct": True,
                "prose_common_initial_state_tensors_paired": (
                    common_initial_state_tensor_count
                ),
                "phase_translation_invariance_max_error": invariance_error,
                "random_code_translation_change_mean": random_shift_error,
                "phase_coupling_equivariance_max_error": equivariance_error,
                "phase_coupling_radius_max_error": radius_error,
                "phase_coupling_mean_change": phase_change,
                "phase_moment_translation_covariance_max_error": moment_covariance_error,
                "projective_magnitude_ray_reconstruction_max_error": (
                    projective_reconstruction_error
                ),
                "projective_ray_unit_max_error": projective_unit_error,
                "polar_hidden_reconstruction_max_error": polar_reconstruction_error,
                "polar_hidden_unit_max_error": polar_unit_error,
                "per_lane_polar_reconstruction_max_error": (
                    lane_polar_reconstruction_error
                ),
                "per_lane_polar_rotation_radius_max_error": (
                    lane_rotation_radius_error
                ),
                "per_lane_polar_rotation_value_max_error": lane_rotation_value_error,
                "polar_addition_max_error": polar_addition_error,
                "polar_signed_scale_max_error": polar_signed_scale_error,
                "polar_zero_sum_gradients_finite": zero_sum_gradient_finite,
                "polar_opposite_cancellation_relative_radius": (
                    opposite_cancellation_relative_radius
                ),
                "polar_opposite_cancellation_evidence_max_error": (
                    opposite_cancellation_evidence_max
                ),
                "polar_opposite_cancellation_gradient_max": (
                    opposite_cancellation_gradient_max
                ),
                "polar_radial_apex_evidence_max_error": radial_apex_evidence_max,
                "polar_phase_evidence_scale_max_error": phase_evidence_scale_error,
                "polar_phase_evidence_equivariance_max_error": (
                    phase_evidence_equivariance_error
                ),
                "polar_zero_rotate_phase_max_error": zero_rotate_phase_error,
                "polar_zero_scale_phase_max_error": zero_scale_phase_error,
                "unit_complex_modulus_max_error": unit_complex_modulus_error,
                "bounded_unitary_turn_modulus_max_error": (bounded_turn_modulus_error),
                "polar_phase_coupling_apex_extensionality_max_error": (
                    coupling_apex_extensionality_error
                ),
                "polar_feed_forward_apex_extensionality_max_error": (
                    feed_forward_apex_extensionality_error
                ),
                "polar_phase_coupling_near_apex_change": (coupling_near_apex_change),
                "polar_feed_forward_near_apex_change": (feed_forward_near_apex_change),
                "polar_noncausal_future_reach": noncausal_future_reach,
                "polar_causal_future_leak_max_error": causal_future_leak,
                "fubini_study_gauge_invariance_max_error": projective_gauge_error,
                "identity_residual_scale_max_error": initial_scale_error,
                "tensor_polar_block_equivalence_max_error": tensor_polar_equivalence_error,
                "paired_transport_initial_max_error": paired_transport_initial_error,
                "trace_observational_max_error": trace_observational_error,
                "paired_transport_parameters": zero_transport_parameters,
                "attached_magnitude_modulation_max_error": magnitude_modulation_error,
                "fixed_magnitude_invariance_max_error": fixed_magnitude_invariance_error,
                "real_codec_parameters": real_codec_parameters,
                "phase_moment_codec_parameters": moment_codec_parameters,
                "quadrant_bit_codec_parameters": trainable_parameter_count(
                    quadrant_codec
                ),
                "quadrant_bit_cosine_hamming_max_error": quadrant_cosine_error,
                "etf_context_control_norm_max_error": etf_control_norm_error,
                "etf_typed_context_norm_max_error": etf_typed_norm_error,
                "etf_semantic_pairing_max_error": etf_semantic_value_error,
                "etf_context_radius_pairing_max_error": etf_context_radius_error,
                "etf_flag_phase_max_error": etf_flag_phase_error,
                "etf_zero_angle_reference_gauge_max_error": (etf_reference_gauge_error),
                "learned_context_gain_identity_max_error": learned_identity_error,
                "learned_context_gain_penalty_error": initial_gain_penalty_error,
                "learned_context_gain_radius_max_error": learned_gain_radius_error,
                "learned_context_gain_phase_max_error": learned_gain_phase_error,
                "context_factor_arm_count": len(CONTEXT_FACTOR_ARMS),
                "context_factor_arm_radius_max_error": (context_arm_radius_max_error),
                "context_factor_arm_radius_tolerance": (context_arm_radius_tolerance),
                "etf_context_parameters": trainable_parameter_count(etf_typed_codec),
                "etf_typed_context_multilayer_loss": float(etf_typed_loss.detach()),
                "native_polar_parameters": native_polar_parameters,
                "native_polar_multilayer_loss": float(native_polar_loss.detach()),
                "matched_native_polar_widths": {
                    "residual_complex": matched_widths.residual_complex,
                    "attention_complex": matched_widths.attention_complex,
                    "feed_forward_complex": matched_widths.feed_forward_complex,
                },
                "matched_native_polar_parameters": matched_native_parameters,
                "matched_native_polar_budget_error": matched_budget_error,
                "matched_native_polar_final_gauge_identity_max_error": (
                    final_gauge_identity_error
                ),
                "matched_native_polar_final_gauge_radius_max_error": (
                    final_gauge_radius_error
                ),
                "matched_native_polar_multilayer_loss": float(
                    matched_native_loss.detach()
                ),
                "projective_phase_moment_codec_parameters": projective_codec_parameters,
                "loss": float(loss.detach()),
                "causal_prose_loss": float(prose_loss.detach()),
                "projective_causal_prose_loss": float(projective_prose_loss.detach()),
            },
            indent=2,
        )
    )


def stamped_json(
    out_dir: Path, description: str, payload: Mapping[str, object]
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    enriched: dict[str, object] = {"author": AUTHOR, **payload}
    data = (json.dumps(enriched, indent=2, sort_keys=True) + "\n").encode("utf-8")
    digest = hashlib.sha3_256(data).hexdigest()[:12]
    stamp = datetime.now(ZoneInfo("America/New_York")).strftime("%Y%m%dT%H%M%SNYC")
    path = out_dir / f"{description}_v{ARTIFACT_VERSION}_{stamp}_{digest}.json"
    path.write_bytes(data)
    return path


def parse_args() -> CliArgs:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=("retrieval", "prose"), default="retrieval")
    parser.add_argument("--study-stage", choices=STUDY_STAGE_KINDS, default=None)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODEL_KINDS,
        default=None,
    )
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument(
        "--eval-batches",
        type=int,
        default=None,
        help="retrieval task only; prose evaluation is fixed and exhaustive",
    )
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument(
        "--token-embedding",
        choices=TOKEN_EMBEDDING_KINDS,
        default="real",
    )
    parser.add_argument(
        "--context-arms",
        nargs="+",
        default=None,
        help="four-bit position,line,paragraph,flags arms or 'all'",
    )
    parser.add_argument(
        "--context-radial-gain-l2",
        nargs="+",
        type=float,
        default=None,
        help=(
            "learn four positive ETF/context factor radii with each listed "
            "explicit squared-gain coefficient; omitted keeps fixed unit radii"
        ),
    )
    parser.add_argument(
        "--coordinate-forecast-modes",
        nargs="+",
        choices=COORDINATE_FORECAST_MODES,
        default=None,
        help="nested-context graph-connectivity arms",
    )
    parser.add_argument(
        "--forecast-horizon", type=int, default=DEFAULT_FORECAST_HORIZON
    )
    parser.add_argument("--coordinate-loss-weight", type=float, default=0.25)
    parser.add_argument(
        "--phase-lane-layouts",
        nargs="+",
        choices=PHASE_LANE_LAYOUT_KINDS,
        default=("semantic_only",),
    )
    parser.add_argument("--phase-initial-logit-scale", type=float, default=8.0)
    parser.add_argument("--projective-initial-affinity-scale", type=float, default=48.0)
    parser.add_argument(
        "--projective-magnitude-power-mode",
        choices=("fixed", "learned"),
        default="learned",
    )
    parser.add_argument("--projective-magnitude-power", type=float, default=0.0)
    parser.add_argument(
        "--block-magnitude-transports",
        nargs="+",
        choices=BLOCK_MAGNITUDE_TRANSPORT_KINDS,
        default=("tensor",),
    )
    parser.add_argument(
        "--root", help="64 hex chars; omitted means fresh system entropy"
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument(
        "--status-jsonl",
        type=Path,
        default=None,
        help="exclusive-create, fsynced progress journal for long runs",
    )
    parser.add_argument(
        "--out", type=Path, default=Path("results/phase_token_transformer")
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path("data/phase_prose_corpus_v1_20260804T134524NYC_c0a840af0ebb.txt"),
    )
    parser.add_argument(
        "--ledger",
        type=Path,
        default=Path(
            "data/phase_prose_sources_v1_20260804T134524NYC_c0c054c2b001.jsonl"
        ),
    )
    raw = parser.parse_args()
    raw_models = cast(list[str] | None, raw.models)
    models = (
        None if raw_models is None else cast(tuple[ModelKind, ...], tuple(raw_models))
    )
    block_magnitude_transports = cast(
        tuple[BlockMagnitudeTransportKind, ...],
        tuple(cast(list[str], raw.block_magnitude_transports)),
    )
    phase_lane_layouts = cast(
        tuple[PhaseLaneLayoutKind, ...],
        tuple(cast(list[str], raw.phase_lane_layouts)),
    )
    raw_context_arms = cast(list[str] | None, raw.context_arms)
    raw_context_radial_gain_l2 = cast(list[float] | None, raw.context_radial_gain_l2)
    raw_coordinate_forecast_modes = cast(
        list[str] | None, raw.coordinate_forecast_modes
    )
    return CliArgs(
        task=cast(TaskKind, raw.task),
        study_stage=cast(StudyStage | None, raw.study_stage),
        models=models,
        steps=cast(int | None, raw.steps),
        batch_size=cast(int | None, raw.batch_size),
        eval_batches=cast(int | None, raw.eval_batches),
        seq_len=cast(int, raw.seq_len),
        learning_rate=cast(float, raw.learning_rate),
        token_embedding=cast(TokenEmbeddingKind, raw.token_embedding),
        context_arm_ids=(None if raw_context_arms is None else tuple(raw_context_arms)),
        context_radial_gain_l2=(
            None
            if raw_context_radial_gain_l2 is None
            else tuple(raw_context_radial_gain_l2)
        ),
        coordinate_forecast_modes=(
            None
            if raw_coordinate_forecast_modes is None
            else cast(
                tuple[CoordinateForecastMode, ...],
                tuple(raw_coordinate_forecast_modes),
            )
        ),
        forecast_horizon=cast(int, raw.forecast_horizon),
        coordinate_loss_weight=cast(float, raw.coordinate_loss_weight),
        phase_lane_layouts=phase_lane_layouts,
        phase_initial_logit_scale=cast(float, raw.phase_initial_logit_scale),
        projective_initial_affinity_scale=cast(
            float, raw.projective_initial_affinity_scale
        ),
        projective_magnitude_power_mode=cast(
            MagnitudePowerMode, raw.projective_magnitude_power_mode
        ),
        projective_magnitude_power=cast(float, raw.projective_magnitude_power),
        block_magnitude_transports=block_magnitude_transports,
        root=cast(str | None, raw.root),
        device=cast(str, raw.device),
        self_test=cast(bool, raw.self_test),
        status_jsonl=cast(Path | None, raw.status_jsonl),
        out=cast(Path, raw.out),
        corpus=cast(Path, raw.corpus),
        ledger=cast(Path, raw.ledger),
    )


def main() -> None:
    args = parse_args()
    configure_deterministic_runtime()
    device = torch.device(args.device)
    if args.self_test:
        self_test(device)
        return
    root = args.root or fresh_root()
    if len(root) != 64:
        raise ValueError("root must be exactly 32 bytes encoded as 64 hex characters")
    try:
        root_bytes = bytes.fromhex(root)
    except ValueError as error:
        raise ValueError("root must contain only hexadecimal characters") from error
    if len(root_bytes) != 32:
        raise ValueError("root must encode exactly 32 bytes")
    source_sha3_256 = hashlib.sha3_256(Path(__file__).read_bytes()).hexdigest()
    progress = ProgressJournal.create(args.status_jsonl, root, source_sha3_256)
    description: str
    payload: dict[str, object]
    results: list[dict[str, object]]
    if args.task == "retrieval":
        if args.study_stage is not None:
            raise ValueError("--study-stage applies only to the prose task")
        if args.coordinate_forecast_modes is not None:
            raise ValueError("coordinate forecasting applies only to nested prose")
        config = ExperimentConfig()
        train_combos, test_combos = offset_combinations(config)
        models = args.models or MODEL_KINDS
        steps = args.steps if args.steps is not None else 400
        batch_size = args.batch_size if args.batch_size is not None else 128
        eval_batches = 20 if args.eval_batches is None else args.eval_batches
        results = []
        for kind in models:
            print(f"training {kind}", flush=True)
            result = train_model(
                kind,
                config,
                train_combos,
                test_combos,
                root,
                device,
                steps,
                batch_size,
                eval_batches,
            )
            results.append(result)
            print(json.dumps(result, indent=2), flush=True)
        description = "phase_coordinate_transformer_results"
        payload = {
            "task": args.task,
            "experiment_root": root,
            "device": str(device),
            "deterministic_runtime": deterministic_runtime_payload(),
            "torch_version": str(torch.__version__),
            "cuda_version": torch.version.cuda,
            "source_sha3_256": source_sha3_256,
            "config": config_payload(config),
            "train_offset_combinations": int(train_combos.shape[0]),
            "heldout_offset_combinations": int(test_combos.shape[0]),
            "results": results,
        }
    else:
        if args.eval_batches is not None:
            raise ValueError(
                "--eval-batches applies only to retrieval; prose uses a fixed "
                "exhaustive score-once panel"
            )
        study = resolve_prose_study(args.study_stage, args.steps)
        nested_context = args.token_embedding == "etf16_nested_context"
        if args.forecast_horizon <= 0:
            raise ValueError("forecast horizon must be positive")
        if (
            not math.isfinite(args.coordinate_loss_weight)
            or args.coordinate_loss_weight < 0.0
        ):
            raise ValueError("coordinate loss weight must be finite and nonnegative")
        if nested_context:
            coordinate_forecast_modes = (
                args.coordinate_forecast_modes or COORDINATE_FORECAST_MODES
            )
            if len(set(coordinate_forecast_modes)) != len(coordinate_forecast_modes):
                raise ValueError("coordinate forecast modes must be unique")
        else:
            if args.coordinate_forecast_modes is not None:
                raise ValueError(
                    "--coordinate-forecast-modes requires etf16_nested_context"
                )
            coordinate_forecast_modes = (cast(CoordinateForecastMode, "none"),)
        config = ExperimentConfig(
            moduli=(
                PROSE_ATTENTION_RELATION_MODULI
                if nested_context
                else (11, 97, 193, 257)
            ),
            vocab=256,
            memory=args.seq_len,
            nested_parent_masks=nested_context,
        )
        models = args.models or (
            (cast(ModelKind, "phase_coupled_rotate"),)
            if nested_context
            else PROSE_MODEL_KINDS
        )
        if nested_context:
            validate_nested_scientific_design(
                study,
                coordinate_forecast_modes,
                args.forecast_horizon,
                models,
            )
        phase_lane_layout_specs = tuple(
            phase_lane_layout_from_cli(kind) for kind in args.phase_lane_layouts
        )
        resolved_context_arms = resolve_context_factor_arms(
            args.token_embedding, args.context_arm_ids
        )
        if args.context_radial_gain_l2 is not None and args.token_embedding not in {
            "etf16_context_control",
            "etf16_typed_context",
            "etf16_context32",
        }:
            raise ValueError(
                "--context-radial-gain-l2 requires an ETF/context token embedding"
            )
        context_radial_gain_specs: tuple[ContextRadialGainSpec, ...] = (
            (FIXED_CONTEXT_RADIAL_GAINS,)
            if args.context_radial_gain_l2 is None
            else tuple(
                LearnedContextRadialGains(coefficient)
                for coefficient in args.context_radial_gain_l2
            )
        )
        if len(set(args.context_radial_gain_l2 or ())) != len(
            args.context_radial_gain_l2 or ()
        ):
            raise ValueError("context radial-gain L2 coefficients must be unique")
        context_arm_options: tuple[ContextFactorArm | None, ...] = (
            resolved_context_arms if resolved_context_arms else (None,)
        )
        token_codec_specs = tuple(
            codec_spec_from_cli(
                args.token_embedding,
                context_arm,
                context_radial_gain_spec,
                phase_lane_layout_spec,
                args.phase_initial_logit_scale,
                args.projective_initial_affinity_scale,
                args.projective_magnitude_power_mode,
                args.projective_magnitude_power,
            )
            for phase_lane_layout_spec in phase_lane_layout_specs
            for context_arm in context_arm_options
            for context_radial_gain_spec in context_radial_gain_specs
        )
        block_transport_specs = tuple(
            block_transport_from_cli(kind) for kind in args.block_magnitude_transports
        )
        candidate_count = (
            len(token_codec_specs)
            * len(models)
            * len(block_transport_specs)
            * len(coordinate_forecast_modes)
        )
        if study.opens_test and candidate_count != 1:
            raise ValueError(
                "confirmation requires exactly one preselected "
                "model/token-codec/block-transport candidate; "
                f"resolved {candidate_count}"
            )
        coordinate_contract: dict[str, object] | None = None
        coordinate_law_preflight: dict[str, float | bool] | None = None
        if nested_context:
            coordinate_contract = verified_coordinate_contract_payload()
            coordinate_law_preflight = self_test_nested_coordinate_laws(device)
            progress.emit(
                "coordinate_law_preflight",
                {
                    "contract": coordinate_contract,
                    "device": str(device),
                    "scope": {
                        "kind": "synthetic_nested_coordinate_laws",
                        "d_model": 96,
                        "heads": 4,
                        "layers": 2,
                    },
                    "results": coordinate_law_preflight,
                },
            )
        documents = load_prose_documents(
            args.corpus, args.ledger, config, include_test=study.opens_test
        )
        provenance_innovation_audits: dict[str, dict[str, int | float]] = {}
        if nested_context:
            for split_name, split_documents in (
                ("train", documents.train),
                ("validation", documents.validation),
            ):
                audit = audit_provenance_innovation(
                    split_documents, args.forecast_horizon
                )
                if (
                    audit.paragraph_innovations
                    + audit.line_path_innovations
                    + audit.byte_path_innovations
                    == 0
                ):
                    raise ValueError(
                        f"{split_name} has no H={args.forecast_horizon} provenance innovation"
                    )
                provenance_innovation_audits[split_name] = audit.payload()
        batch_size = args.batch_size if args.batch_size is not None else 24
        sampling_forecast_horizon = args.forecast_horizon if nested_context else 1
        schedule_seeds = prose_seed_payload(root, token_codec_specs[0].kind)
        training_schedule_preview = EpochPermutationProseSampler(
            ProseWindowLayout(
                documents.train,
                args.seq_len,
                sampling_forecast_horizon,
                device,
            ),
            schedule_seeds["training_schedule_order"],
            schedule_seeds["training_boundary_offsets"],
        )
        validation_schedule_preview = FixedProsePanel.create(
            ProseWindowLayout(
                documents.validation,
                args.seq_len,
                sampling_forecast_horizon,
                device,
            ),
            batch_size,
        )
        prose_sampling_plan: dict[str, object] = {
            "training": training_schedule_preview.payload(),
            "validation": validation_schedule_preview.payload(),
            "schedule_seeds": {
                "order": schedule_seeds["training_schedule_order"],
                "boundary_offsets": schedule_seeds["training_boundary_offsets"],
            },
            "objective": "each_H_valid_source_position_once_per_epoch",
            "document_crossing": "forbidden",
            "evaluation_order": "canonical_seedless",
        }
        progress.emit(
            "prose_grid_resolved",
            {
                "study": study.payload(),
                "candidate_count": candidate_count,
                "batch_size": batch_size,
                "sequence_length": args.seq_len,
                "sampling": prose_sampling_plan,
                "provenance_innovation_audits": provenance_innovation_audits,
            },
        )
        results = []
        candidate_index = 0
        for token_codec_spec in token_codec_specs:
            for kind in models:
                for block_transport_spec in block_transport_specs:
                    for coordinate_forecast_mode in coordinate_forecast_modes:
                        candidate_index += 1
                        candidate = ProseCandidateProgress(
                            index=candidate_index,
                            count=candidate_count,
                            model=kind,
                            token_embedding=token_codec_spec.kind,
                            context_arm_id=(
                                token_codec_spec.arm.arm_id
                                if isinstance(
                                    token_codec_spec, Etf16Context32TokenCodecSpec
                                )
                                else None
                            ),
                            context_radial_gain_l2=(
                                token_codec_spec.radial_gains.l2_coefficient
                                if isinstance(
                                    token_codec_spec, Etf16Context32TokenCodecSpec
                                )
                                and isinstance(
                                    token_codec_spec.radial_gains,
                                    LearnedContextRadialGains,
                                )
                                else None
                            ),
                            coordinate_forecast_mode=coordinate_forecast_mode,
                            coordinate_forecast_horizon=(
                                args.forecast_horizon if nested_context else None
                            ),
                            block_transport=block_transport_spec.kind,
                        )
                        print(
                            f"training prose {kind} / {token_codec_spec.kind} / "
                            f"{block_transport_spec.kind}",
                            flush=True,
                        )
                        progress.emit("candidate_started", candidate.payload())
                        try:
                            result = train_prose_model(
                                kind,
                                config,
                                documents,
                                study,
                                root,
                                device,
                                batch_size,
                                args.seq_len,
                                args.learning_rate,
                                token_codec_spec,
                                block_transport_spec,
                                progress,
                                candidate,
                                args.coordinate_loss_weight,
                            )
                        except Exception as error:
                            progress.emit(
                                "candidate_failed",
                                {
                                    **candidate.payload(),
                                    "error_type": type(error).__name__,
                                    "error": str(error),
                                },
                            )
                            raise
                        results.append(result)
                        progress.emit(
                            "candidate_completed",
                            {**candidate.payload(), "result": result},
                        )
                        console_result = {
                            key: value
                            for key, value in result.items()
                            if key != "training_block_transport_trace"
                        }
                        console_result["training_block_transport_trace_records"] = len(
                            cast(list[object], result["training_block_transport_trace"])
                        )
                        print(json.dumps(console_result, indent=2), flush=True)
        coordinate_input_policy: dict[str, object] | None = None
        coordinate_schema_status: dict[str, object] | None = None
        attention_coordinate_plan: dict[str, object] | None = None
        rotary_plan: dict[str, object] | None = None
        provenance_parser: dict[str, object] | None = None
        serialized_law_preflight: dict[str, object] | None = None
        if nested_context:
            if coordinate_contract is None or coordinate_law_preflight is None:
                raise AssertionError("nested run omitted its contract preflight")
            coordinate_input_policy = {
                "current_sequence_arrival": "visible_exact_window_local",
                "current_source_provenance": "visible_located_source_hierarchy",
                "forecast_target_provenance": "hidden_loss_only",
                "forecast_feedback": "none",
                "sequence_arrival_prediction": "none",
                "legacy_coordinate_tensor": "carried_for_legacy_codecs_but_inert",
            }
            coordinate_schema_status = {
                "implemented": (
                    "SequenceArrival",
                    "SourceProvenance.located_paragraph_line_byte",
                    "AttentionCoordinates.typed_product",
                    "ProvenanceForecast.mixed_state",
                ),
                "document_id": "categorical_ProseDocument_metadata",
                "section": "missing_unrepresented",
                "arrival_time": "missing_unrepresented",
                "missing_provenance": "missing_unrepresented",
                "uncertain_or_multiple_input_provenance": "missing_unrepresented",
                "document_aware_packed_rows": (
                    "implemented_score_once_one_document_per_row"
                ),
                "row_scope": "one_document_per_row",
            }
            attention_coordinate_plan = {
                "type": "typed_product",
                "ordered_factors": PROSE_ATTENTION_RELATION_FACTORS,
                "moduli": PROSE_ATTENTION_RELATION_MODULI,
                "harmonics_per_factor": config.harmonics,
                "parent_scopes": {
                    "paragraph": "one_document_row",
                    "line": "same_paragraph_only",
                    "byte": "same_line_only",
                },
                "validity_bits": ("same_paragraph", "same_line"),
                "invalid_child_relation_feature": "zero",
            }
            rotary_plan = {
                "resolved_model_kinds": models,
                "screen_lock": "phase_coupled_rotate",
                "qk_operator": "parent_scoped_pairwise_relational_rotary",
                "value_transport": "learned_unitary_branch_mixed_with_ordinary",
                "character_count": config.factors * config.harmonics,
                "coverage": "every_character_in_every_block_across_multihead_state",
                "invalid_child_rotary": "identity",
                "absolute_token_factorization": "not_used_for_parent_scoped_children",
            }
            provenance_parser = {
                "version": PROVENANCE_PARSER_VERSION,
                "boundary_ownership": "new_byte_owns_start_flag_and_local_zero",
                "paragraph_rule": "document_start_or_line_start_after_blank_line",
                "capacities": {
                    "paragraph": PARAGRAPH_CAPACITY,
                    "line_within_paragraph": LINE_LOCAL_MODULUS,
                    "byte_within_line": BYTE_LOCAL_MODULUS,
                },
            }
            serialized_law_preflight = {
                "device": str(device),
                "scope": {
                    "kind": "synthetic_nested_coordinate_laws",
                    "d_model": 96,
                    "heads": 4,
                    "layers": 2,
                },
                "results": coordinate_law_preflight,
            }
        description = "phase_prose_transformer_results"
        payload = {
            "task": args.task,
            "experiment_root": root,
            "device": str(device),
            "deterministic_runtime": deterministic_runtime_payload(),
            "torch_version": str(torch.__version__),
            "cuda_version": torch.version.cuda,
            "source_sha3_256": source_sha3_256,
            "coordinate_contract": coordinate_contract,
            "coordinate_law_preflight": serialized_law_preflight,
            "coordinate_input_policy": coordinate_input_policy,
            "coordinate_schema_status": coordinate_schema_status,
            "attention_coordinate_plan": attention_coordinate_plan,
            "rotary_plan": rotary_plan,
            "provenance_parser": provenance_parser,
            "config": config_payload(config),
            "study": study.payload(),
            "evidence_tier": (
                "plumbing_smoke"
                if study.stage == "smoke"
                else (
                    "scientific_screen"
                    if study.stage == "screen"
                    else "locked_confirmation"
                )
            ),
            "training": {
                "steps": study.optimizer_updates,
                "batch_size": batch_size,
                "learning_rate": args.learning_rate,
                "candidate_count": candidate_count,
                "epoch_zero_updates": math.ceil(
                    training_schedule_preview.epoch_manifest(0).window_count
                    / batch_size
                ),
                "epoch_zero_scored_tokens": (
                    training_schedule_preview.epoch_manifest(0).scored_tokens
                ),
            },
            "evaluation": {
                "kind": "fixed_score_once_packed",
                "validation_batches": validation_schedule_preview.batch_count,
                "validation_scored_tokens": (validation_schedule_preview.scored_tokens),
                "validation_checkpoint_steps": study.validation_updates,
                "primary_step": study.primary_update,
                "test_policy": "terminal_confirmation_only"
                if study.opens_test
                else "omitted",
            },
            "sequence_length": args.seq_len,
            "coordinate_forecast_modes": coordinate_forecast_modes,
            "coordinate_forecast_horizon": (
                args.forecast_horizon if nested_context else None
            ),
            "coordinate_loss_weight": (
                args.coordinate_loss_weight if nested_context else None
            ),
            "provenance_innovation_audits": provenance_innovation_audits,
            "prose_sampling": prose_sampling_plan,
            "token_embedding": args.token_embedding,
            "context_factor_order": CONTEXT_FACTOR_ORDER,
            "context_arms": tuple(
                spec.arm.arm_id
                for spec in token_codec_specs
                if isinstance(spec, Etf16Context32TokenCodecSpec)
            ),
            "phase_lane_layouts": tuple(
                phase_lane_layout_payload(spec) for spec in phase_lane_layout_specs
            ),
            "token_codecs": tuple(
                token_codec_payload(spec) for spec in token_codec_specs
            ),
            "block_transports": tuple(
                block_transport_payload(spec) for spec in block_transport_specs
            ),
            "inputs": {
                "corpus": documents.corpus_binding.payload(),
                "ledger": documents.ledger_binding.payload(),
                "split_document_ids": documents.split_document_ids.payload(),
                "materialized_document_counts": {
                    "train": len(documents.train),
                    "validation": len(documents.validation),
                    "test": 0 if documents.test is None else len(documents.test),
                },
            },
            "results": results,
        }
    path = stamped_json(args.out, description, payload)
    progress.emit(
        "run_completed",
        {
            "artifact_path": str(path),
            "artifact_sha3_256": hashlib.sha3_256(path.read_bytes()).hexdigest(),
        },
    )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
