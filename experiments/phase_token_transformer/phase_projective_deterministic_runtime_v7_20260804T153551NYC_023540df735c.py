# pyright: strict

"""Harden and report deterministic execution for phase-token experiments.

Author: Carter Schonwald

The model remains mathematically identical to v6. CUDA deterministic algorithms
are mandatory, cuBLAS receives an explicit workspace policy before torch is
imported, and every result records the effective runtime policy and all derived
seed domains.

The file retains the synthetic typed-coordinate retrieval task and all v2
controls so architecture changes can be checked against their original laws.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import secrets
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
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
ARTIFACT_VERSION = 7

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
type TokenEmbeddingKind = Literal["real", "phase_moments", "projective_phase_moments"]
type MagnitudePowerMode = Literal["fixed", "learned"]
type BlockMagnitudeTransportKind = Literal["tensor", "zero_signal", "observed"]
type TaskKind = Literal["retrieval", "prose"]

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
    "projective_phase_moments",
)
BLOCK_MAGNITUDE_TRANSPORT_KINDS: tuple[BlockMagnitudeTransportKind, ...] = (
    "tensor",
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


def initialize_projection(module: nn.Module) -> None:
    if isinstance(module, (nn.Linear, nn.Embedding)):
        nn.init.normal_(module.weight, std=0.02)


def trainable_parameter_count(module: nn.Module) -> int:
    return sum(
        parameter.numel()
        for parameter in module.parameters()
        if parameter.requires_grad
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

    @property
    def factors(self) -> int:
        return len(self.moduli)

    @property
    def relation_width(self) -> int:
        return 2 * self.factors * self.harmonics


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
class PhaseMomentTokenCodecSpec:
    measure: PhaseMomentMeasureSpec = DEFAULT_PHASE_MOMENT_MEASURE_SPEC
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
    RealTokenCodecSpec | PhaseMomentTokenCodecSpec | ProjectivePhaseMomentTokenCodecSpec
)
REAL_TOKEN_CODEC_SPEC = RealTokenCodecSpec()


@dataclass(frozen=True)
class TensorBlockTransport:
    @property
    def kind(self) -> Literal["tensor"]:
        return "tensor"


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
    TensorBlockTransport | ZeroSignalMagnitudeTransport | ObservedMagnitudeTransport
)
TENSOR_BLOCK_TRANSPORT = TensorBlockTransport()


def block_transport_from_cli(kind: BlockMagnitudeTransportKind) -> BlockTransportSpec:
    if kind == "tensor":
        return TensorBlockTransport()
    if kind == "zero_signal":
        return ZeroSignalMagnitudeTransport()
    return ObservedMagnitudeTransport()


def block_transport_payload(spec: BlockTransportSpec) -> dict[str, str]:
    return {"kind": spec.kind}


def codec_spec_from_cli(
    kind: TokenEmbeddingKind,
    phase_initial_logit_scale: float,
    projective_initial_affinity_scale: float,
    projective_magnitude_power_mode: MagnitudePowerMode,
    projective_magnitude_power: float,
) -> TokenCodecSpec:
    if kind == "real":
        return RealTokenCodecSpec()
    if kind == "phase_moments":
        return PhaseMomentTokenCodecSpec(initial_logit_scale=phase_initial_logit_scale)
    magnitude_power: MagnitudePowerSpec
    if projective_magnitude_power_mode == "fixed":
        magnitude_power = FixedMagnitudePower(projective_magnitude_power)
    else:
        magnitude_power = LearnedMagnitudePower(projective_magnitude_power)
    return ProjectivePhaseMomentTokenCodecSpec(
        initial_affinity_scale=projective_initial_affinity_scale,
        magnitude_power=magnitude_power,
    )


def phase_measure_payload(spec: PhaseMomentMeasureSpec) -> dict[str, object]:
    return {
        "atoms": spec.atoms,
        "moments": spec.moments,
        "identity_modulus": spec.identity_modulus,
    }


def token_codec_payload(spec: TokenCodecSpec) -> dict[str, object]:
    if isinstance(spec, RealTokenCodecSpec):
        return {"kind": spec.kind}
    if isinstance(spec, PhaseMomentTokenCodecSpec):
        return {
            "kind": spec.kind,
            "measure": phase_measure_payload(spec.measure),
            "initial_logit_scale": spec.initial_logit_scale,
        }
    return {
        "kind": spec.kind,
        "measure": phase_measure_payload(spec.measure),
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
    models: tuple[ModelKind, ...] | None
    steps: int | None
    batch_size: int | None
    eval_batches: int
    seq_len: int
    learning_rate: float
    token_embedding: TokenEmbeddingKind
    phase_initial_logit_scale: float
    projective_initial_affinity_scale: float
    projective_magnitude_power_mode: MagnitudePowerMode
    projective_magnitude_power: float
    block_magnitude_transports: tuple[BlockMagnitudeTransportKind, ...]
    root: str | None
    device: str
    self_test: bool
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
    root: str, kind: ModelKind, token_codec_kind: TokenEmbeddingKind
) -> dict[str, int]:
    domains = {
        "model_initialization": f"prose-model/{kind}/{token_codec_kind}",
        "paired_training_sampler": "prose/paired-train",
        "initial_validation_sampler": "prose/initial-val",
        "training_evaluation_sampler": "prose/train-eval",
        "validation_evaluation_sampler": "prose/val-eval",
        "test_evaluation_sampler": "prose/test-eval",
    }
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

    def forward(self, coords: Tensor) -> Tensor:
        # Output [B, query_position, key_position, relation_width].
        if self.kind == "none":
            shape = (*coords.shape[:2], coords.shape[1], self.width)
            return torch.zeros(shape, device=coords.device, dtype=torch.float32)
        if self.kind == "learned_relative":
            pieces: list[Tensor] = []
            for factor, modulus in enumerate(self.config.moduli):
                delta = (
                    coords[:, None, :, factor] - coords[:, :, None, factor]
                ).remainder(modulus)
                table = self.tables[factor]
                if not isinstance(table, nn.Embedding):
                    raise TypeError(f"expected Embedding, got {type(table)!r}")
                pieces.append(table(delta))
            return torch.cat(pieces, dim=-1)

        code = self._phase_code(coords)
        relative = code[:, None, :, :] * code[:, :, None, :].conj()
        return complex_to_paired_real(relative)


class CoordinateModulatedAttention(nn.Module):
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
            self.rotation_basis = nn.Parameter(
                torch.randn(config.heads, relation.width, complex_dim, 2)
                / math.sqrt(relation.width)
            )
            self.rotation_mix = nn.Parameter(torch.full((config.heads,), -1.5))
        else:
            self.register_parameter("rotation_basis", None)
            self.register_parameter("rotation_mix", None)

    def forward(self, x: Tensor, coords: Tensor) -> Tensor:
        batch, tokens, _ = x.shape
        heads, head_dim = self.config.heads, self.head_dim
        qkv = self.qkv(x).reshape(batch, tokens, 3, heads, head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = (z.transpose(1, 2) for z in (q, k, v))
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
            rotation = torch.view_as_complex(raw.contiguous())
            rotation = rotation / rotation.abs().clamp_min(1e-5)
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
        nn.init.orthogonal_(self.weight_re)
        nn.init.normal_(self.weight_im, std=1.0 / math.sqrt(width))
        self.log_strength = nn.Parameter(torch.full((width,), -1.5))
        self.max_turn = nn.Parameter(torch.full((width,), 0.25))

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

    def forward(self, x: Tensor, coords: Tensor) -> Tensor:
        if self.phase_coupling is not None:
            x = self.phase_coupling(x)
        x = x + self.attention(self.norm1(x), coords)
        return x + self.ff(self.norm2(x))

    def forward_polar(
        self, state: PolarHiddenState, coords: Tensor, observe_magnitude: bool
    ) -> PolarHiddenState:
        output, _ = self.forward_polar_with_trace(state, coords, observe_magnitude)
        return output

    def forward_polar_with_trace(
        self, state: PolarHiddenState, coords: Tensor, observe_magnitude: bool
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


@dataclass(frozen=True)
class ProseDocument:
    document_id: str
    tokens: Tensor
    coords: Tensor


@dataclass
class ProseBatch:
    tokens: Tensor
    targets: Tensor
    coords: Tensor


@dataclass(frozen=True)
class ProseEvaluation:
    nats_per_byte: float
    byte_accuracy: float
    batch_nats_per_byte: tuple[float, ...]

    @property
    def bits_per_byte(self) -> float:
        return self.nats_per_byte / math.log(2.0)

    def payload(self) -> dict[str, object]:
        return {
            "nats_per_byte": self.nats_per_byte,
            "bits_per_byte": self.bits_per_byte,
            "byte_accuracy": self.byte_accuracy,
            "batch_nats_per_byte": self.batch_nats_per_byte,
            "batch_bits_per_byte": tuple(
                value / math.log(2.0) for value in self.batch_nats_per_byte
            ),
        }


def load_prose_documents(
    corpus_path: Path,
    ledger_path: Path,
    config: ExperimentConfig,
) -> dict[str, list[ProseDocument]]:
    """Load independently hashed body spans; never train on source delimiters."""
    corpus = corpus_path.read_bytes()
    records = [json.loads(line) for line in ledger_path.read_text().splitlines()]
    documents: dict[str, list[ProseDocument]] = {"train": [], "val": [], "test": []}
    for record in records:
        body = corpus[record["body_start"] : record["body_end"]]
        actual = hashlib.sha256(body).hexdigest()
        if actual != record["payload_sha256"]:
            raise RuntimeError(
                f"payload mismatch for {record['document_id']}: {actual}"
            )
        tokens = torch.frombuffer(bytearray(body), dtype=torch.uint8).long()
        newline = tokens.eq(10)
        previous_newline = torch.cat((torch.zeros(1, dtype=torch.bool), newline[:-1]))
        paragraph = (newline & previous_newline).long().cumsum(dim=0)
        line = newline.long().cumsum(dim=0)
        position = torch.arange(tokens.numel(), dtype=torch.long)
        document_coordinate = int(record["document_id"][:16], 16)
        coords = torch.stack(
            (
                torch.full_like(position, document_coordinate % config.moduli[0]),
                paragraph.remainder(config.moduli[1]),
                line.remainder(config.moduli[2]),
                position.remainder(config.moduli[3]),
            ),
            dim=-1,
        ).to(torch.int32)
        split = record["corpus_split"]
        documents[split].append(ProseDocument(record["document_id"], tokens, coords))
    if not all(documents.values()):
        raise RuntimeError(
            f"corpus requires nonempty train/val/test document splits: "
            f"{ {key: len(value) for key, value in documents.items()} }"
        )
    return documents


class ProseSampler:
    def __init__(
        self,
        documents: Sequence[ProseDocument],
        seq_len: int,
        seed: int,
        device: torch.device,
    ):
        self.documents = [doc for doc in documents if doc.tokens.numel() > seq_len + 1]
        if not self.documents:
            raise ValueError("no document is long enough for the requested sequence")
        self.seq_len = seq_len
        self.device = device
        self.random = random.Random(seed)
        self.weights = [doc.tokens.numel() - seq_len for doc in self.documents]

    def batch(self, batch_size: int) -> ProseBatch:
        chosen = self.random.choices(
            range(len(self.documents)), weights=self.weights, k=batch_size
        )
        tokens: list[Tensor] = []
        targets: list[Tensor] = []
        coords: list[Tensor] = []
        for document_index in chosen:
            document = self.documents[document_index]
            start = self.random.randrange(document.tokens.numel() - self.seq_len)
            window = document.tokens[start : start + self.seq_len + 1]
            tokens.append(window[:-1])
            targets.append(window[1:])
            coords.append(document.coords[start : start + self.seq_len])
        return ProseBatch(
            torch.stack(tokens).to(self.device, non_blocking=True),
            torch.stack(targets).to(self.device, non_blocking=True),
            torch.stack(coords).long().to(self.device, non_blocking=True),
        )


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
        rms = raw_hidden.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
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
        magnitude = z.abs().square().sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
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
        l2_magnitude = z.abs().square().sum(dim=-1, keepdim=True).sqrt()
        safe_l2_magnitude = l2_magnitude.clamp_min(1e-8)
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


class TokenCodec(nn.Module, ABC):
    """A tied token encoder/decoder owned as one registered PyTorch module."""

    @abstractmethod
    def forward(self, tokens: Tensor) -> Tensor:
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

    def forward(self, tokens: Tensor) -> Tensor:
        return self.embedding(tokens)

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

    def forward(self, tokens: Tensor) -> Tensor:
        return self.measure(tokens)

    def decode(self, readout: TokenReadoutState) -> Tensor:
        prototypes = F.normalize(self.measure.table(), dim=-1)
        normalized_hidden = F.normalize(readout.normalized_hidden, dim=-1)
        scale = self.logit_scale.exp().clamp(max=100.0)
        return scale * normalized_hidden @ prototypes.T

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

    def forward(self, tokens: Tensor) -> Tensor:
        return self.measure(tokens)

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


class CausalByteTransformer(nn.Module):
    """Small causal transformer with typed coordinate operators in every layer."""

    token_codec: TokenCodec

    def __init__(
        self,
        config: ExperimentConfig,
        kind: ModelKind,
        seed: int,
        token_codec_spec: TokenCodecSpec = REAL_TOKEN_CODEC_SPEC,
        block_transport_spec: BlockTransportSpec = TENSOR_BLOCK_TRANSPORT,
    ) -> None:
        super().__init__()
        if kind not in MODEL_KINDS:
            raise ValueError(kind)
        relation_kind = relation_kind_for(kind)
        self.config = config
        self.kind = kind
        self.token_codec_spec = token_codec_spec
        self.block_transport_spec = block_transport_spec
        self.relation = RelationFeatures(config, relation_kind, seed)
        if isinstance(token_codec_spec, RealTokenCodecSpec):
            self.token_codec = RealTiedTokenCodec(256, config.d_model)
        elif isinstance(token_codec_spec, PhaseMomentTokenCodecSpec):
            self.token_codec = PhaseMomentTokenCodec(
                256, config.d_model, token_codec_spec
            )
        else:
            self.token_codec = ProjectivePhaseMomentTokenCodec(
                256, config.d_model, token_codec_spec
            )
        rotate = kind in {"phase_rotate", "phase_coupled_rotate", "random_rotate"}
        nonlinear_phase = kind in {"phase_coupled", "phase_coupled_rotate"}
        polar_transport = not isinstance(block_transport_spec, TensorBlockTransport)
        self.blocks = nn.ModuleList(
            [
                Block(
                    config,
                    self.relation,
                    rotate,
                    causal=True,
                    nonlinear_phase=nonlinear_phase,
                    magnitude_conditioned_residuals=polar_transport,
                )
                for _ in range(config.layers)
            ]
        )
        self.norm = nn.RMSNorm(config.d_model)
        self.apply(initialize_projection)

    def forward(self, batch: ProseBatch) -> Tensor:
        if isinstance(self.block_transport_spec, TensorBlockTransport):
            x = self.token_codec(batch.tokens)
            for block in self.blocks:
                if not isinstance(block, Block):
                    raise TypeError("causal transformer contains a non-Block module")
                x = block(x, batch.coords)
        else:
            logits, _ = self.forward_with_block_traces(batch)
            return logits
        readout = TokenReadoutState.from_hidden(x, self.norm(x))
        return self.token_codec.decode(readout)

    def forward_with_block_traces(
        self, batch: ProseBatch
    ) -> tuple[Tensor, tuple[PolarBlockTrace, ...]]:
        if isinstance(self.block_transport_spec, TensorBlockTransport):
            raise TypeError("tensor transport has no polar block trace")
        state = PolarHiddenState.from_paired_real(self.token_codec(batch.tokens))
        observe = isinstance(self.block_transport_spec, ObservedMagnitudeTransport)
        traces: list[PolarBlockTrace] = []
        for block in self.blocks:
            if not isinstance(block, Block):
                raise TypeError("causal transformer contains a non-Block module")
            state, trace = block.forward_polar_with_trace(state, batch.coords, observe)
            traces.append(trace)
        x = state.to_paired_real()
        readout = TokenReadoutState.from_hidden(x, self.norm(x))
        return self.token_codec.decode(readout), tuple(traces)

    def block_transport_diagnostics(self) -> list[dict[str, object]]:
        diagnostics: list[dict[str, object]] = []
        for layer, block in enumerate(self.blocks):
            if not isinstance(block, Block):
                raise TypeError("causal transformer contains a non-Block module")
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
    started = time.perf_counter()
    for step in range(1, steps + 1):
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
        if step == 1 or step % 25 == 0 or step == steps:
            curve.append(
                {
                    "step": step,
                    "train_loss": float(loss.detach()),
                    "gradient_norm": grad_norm,
                }
            )
    elapsed = time.perf_counter() - started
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


@torch.no_grad()
def evaluate_prose(
    model: CausalByteTransformer,
    sampler: ProseSampler,
    batches: int,
    batch_size: int,
) -> ProseEvaluation:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    correct = 0
    batch_losses: list[float] = []
    for _ in range(batches):
        batch = sampler.batch(batch_size)
        logits = model(batch)
        loss = F.cross_entropy(logits.flatten(0, 1), batch.targets.flatten())
        token_count = batch.targets.numel()
        batch_loss = float(loss)
        batch_losses.append(batch_loss)
        total_loss += batch_loss * token_count
        total_tokens += token_count
        correct += int(logits.argmax(dim=-1).eq(batch.targets).sum())
    nats = total_loss / total_tokens
    return ProseEvaluation(nats, correct / total_tokens, tuple(batch_losses))


def train_prose_model(
    kind: ModelKind,
    config: ExperimentConfig,
    documents: dict[str, list[ProseDocument]],
    root: str,
    device: torch.device,
    steps: int,
    batch_size: int,
    eval_batches: int,
    seq_len: int,
    learning_rate: float,
    token_codec_spec: TokenCodecSpec = REAL_TOKEN_CODEC_SPEC,
    block_transport_spec: BlockTransportSpec = TENSOR_BLOCK_TRANSPORT,
) -> dict[str, object]:
    seeds = prose_seed_payload(root, kind, token_codec_spec.kind)
    init_seed = seeds["model_initialization"]
    seed_torch(init_seed)
    model = CausalByteTransformer(
        config, kind, init_seed, token_codec_spec, block_transport_spec
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=1e-4
    )
    train_sampler = ProseSampler(
        documents["train"],
        seq_len,
        seeds["paired_training_sampler"],
        device,
    )
    initial_val_sampler = ProseSampler(
        documents["val"],
        seq_len,
        seeds["initial_validation_sampler"],
        device,
    )
    initial = evaluate_prose(
        model, initial_val_sampler, max(2, eval_batches // 4), batch_size
    )
    curve: list[dict[str, int | float]] = []
    training_transport_trace: list[dict[str, object]] = []
    started = time.perf_counter()
    for step in range(1, steps + 1):
        model.train()
        batch = train_sampler.batch(batch_size)
        layer_trace_payload: tuple[dict[str, object], ...] = ()
        if isinstance(block_transport_spec, TensorBlockTransport):
            logits = model(batch)
        else:
            logits, block_traces = model.forward_with_block_traces(batch)
            layer_trace_payload = tuple(trace.payload() for trace in block_traces)
        loss = F.cross_entropy(logits.flatten(0, 1), batch.targets.flatten())
        optimizer.zero_grad(set_to_none=True)
        backward_scalar(loss)
        grad_norm = float(nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        if not math.isfinite(grad_norm):
            raise FloatingPointError(
                f"{kind}: non-finite prose gradient at step {step}"
            )
        if layer_trace_payload:
            training_transport_trace.append(
                {
                    "step": step,
                    "gradient_norm": grad_norm,
                    "layers": layer_trace_payload,
                }
            )
        step_optimizer(optimizer)
        if step == 1 or step % 25 == 0 or step == steps:
            curve.append(
                {
                    "step": step,
                    "train_nats_per_byte": float(loss.detach()),
                    "train_bits_per_byte": float(loss.detach()) / math.log(2.0),
                    "gradient_norm": grad_norm,
                }
            )
    elapsed = time.perf_counter() - started
    train_eval = evaluate_prose(
        model,
        ProseSampler(
            documents["train"],
            seq_len,
            seeds["training_evaluation_sampler"],
            device,
        ),
        eval_batches,
        batch_size,
    )
    val_eval = evaluate_prose(
        model,
        ProseSampler(
            documents["val"],
            seq_len,
            seeds["validation_evaluation_sampler"],
            device,
        ),
        eval_batches,
        batch_size,
    )
    test_eval = evaluate_prose(
        model,
        ProseSampler(
            documents["test"],
            seq_len,
            seeds["test_evaluation_sampler"],
            device,
        ),
        eval_batches,
        batch_size,
    )
    return {
        "model": kind,
        "seeds": seeds,
        "token_embedding": token_codec_spec.kind,
        "token_codec": token_codec_payload(token_codec_spec),
        "token_codec_diagnostics": model.token_codec.diagnostics(),
        "block_transport": block_transport_payload(block_transport_spec),
        "block_transport_diagnostics": model.block_transport_diagnostics(),
        "training_block_transport_trace": training_transport_trace,
        "parameters": trainable_parameter_count(model),
        "steps": steps,
        "seconds": elapsed,
        "steps_per_second": steps / elapsed,
        "initial_validation": initial.payload(),
        "train": train_eval.payload(),
        "validation": val_eval.payload(),
        "test": test_eval.payload(),
        "curve": curve,
    }


def self_test(device: torch.device) -> None:
    config = ExperimentConfig(d_model=48, heads=4, layers=2, memory=8)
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
    paired_roundtrip = complex_to_paired_real(paired_real_to_complex(latent))
    if not torch.equal(paired_roundtrip, latent):
        raise AssertionError(
            "paired-real/complex conversion did not round-trip exactly"
        )

    projective_hidden = ProjectiveTokenState.from_paired_real(latent)
    projective_roundtrip_error = float(
        (projective_hidden.to_paired_real() - latent).abs().max().detach()
    )
    projective_unit_error = float(
        (projective_hidden.ray.abs().square().sum(dim=-1).sqrt() - 1.0).abs().max()
    )
    polar_hidden = PolarHiddenState.from_paired_real(latent)
    polar_roundtrip_error = float(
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
    if projective_roundtrip_error > 2e-5:
        raise AssertionError(
            f"projective magnitude/ray round-trip error {projective_roundtrip_error}"
        )
    if projective_unit_error > 2e-5:
        raise AssertionError(f"projective ray unit error {projective_unit_error}")
    if polar_roundtrip_error > 2e-5:
        raise AssertionError(f"polar hidden round-trip error {polar_roundtrip_error}")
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
    )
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
        config, "phase_coupled", 99182, moment_codec_spec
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
        config, "phase_coupled", 99183, projective_codec_spec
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
        fixed_projective_spec,
        ZeroSignalMagnitudeTransport(),
    ).to(device)
    seed_torch(44119)
    observed_transport_model = CausalByteTransformer(
        config,
        "phase_coupled",
        7723,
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
                "phase_translation_invariance_max_error": invariance_error,
                "random_code_translation_change_mean": random_shift_error,
                "phase_coupling_equivariance_max_error": equivariance_error,
                "phase_coupling_radius_max_error": radius_error,
                "phase_coupling_mean_change": phase_change,
                "phase_moment_translation_covariance_max_error": moment_covariance_error,
                "projective_magnitude_ray_roundtrip_max_error": projective_roundtrip_error,
                "projective_ray_unit_max_error": projective_unit_error,
                "polar_hidden_roundtrip_max_error": polar_roundtrip_error,
                "polar_hidden_unit_max_error": polar_unit_error,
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
    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODEL_KINDS,
        default=None,
    )
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument(
        "--token-embedding",
        choices=TOKEN_EMBEDDING_KINDS,
        default="real",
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
    return CliArgs(
        task=cast(TaskKind, raw.task),
        models=models,
        steps=cast(int | None, raw.steps),
        batch_size=cast(int | None, raw.batch_size),
        eval_batches=cast(int, raw.eval_batches),
        seq_len=cast(int, raw.seq_len),
        learning_rate=cast(float, raw.learning_rate),
        token_embedding=cast(TokenEmbeddingKind, raw.token_embedding),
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
    description: str
    payload: dict[str, object]
    results: list[dict[str, object]]
    if args.task == "retrieval":
        config = ExperimentConfig()
        train_combos, test_combos = offset_combinations(config)
        models = args.models or MODEL_KINDS
        steps = args.steps or 400
        batch_size = args.batch_size or 128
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
                args.eval_batches,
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
        config = ExperimentConfig(
            moduli=(11, 97, 193, 257),
            vocab=256,
            memory=args.seq_len,
        )
        documents = load_prose_documents(args.corpus, args.ledger, config)
        models = args.models or PROSE_MODEL_KINDS
        token_codec_spec = codec_spec_from_cli(
            args.token_embedding,
            args.phase_initial_logit_scale,
            args.projective_initial_affinity_scale,
            args.projective_magnitude_power_mode,
            args.projective_magnitude_power,
        )
        block_transport_specs = tuple(
            block_transport_from_cli(kind) for kind in args.block_magnitude_transports
        )
        steps = args.steps or 300
        batch_size = args.batch_size or 24
        results = []
        for kind in models:
            for block_transport_spec in block_transport_specs:
                print(
                    f"training prose {kind} / {block_transport_spec.kind}",
                    flush=True,
                )
                result = train_prose_model(
                    kind,
                    config,
                    documents,
                    root,
                    device,
                    steps,
                    batch_size,
                    args.eval_batches,
                    args.seq_len,
                    args.learning_rate,
                    token_codec_spec,
                    block_transport_spec,
                )
                results.append(result)
                console_result = {
                    key: value
                    for key, value in result.items()
                    if key != "training_block_transport_trace"
                }
                console_result["training_block_transport_trace_records"] = len(
                    cast(list[object], result["training_block_transport_trace"])
                )
                print(json.dumps(console_result, indent=2), flush=True)
        description = "phase_prose_transformer_results"
        payload = {
            "task": args.task,
            "experiment_root": root,
            "device": str(device),
            "deterministic_runtime": deterministic_runtime_payload(),
            "torch_version": str(torch.__version__),
            "cuda_version": torch.version.cuda,
            "source_sha3_256": source_sha3_256,
            "config": config_payload(config),
            "sequence_length": args.seq_len,
            "token_embedding": args.token_embedding,
            "token_codec": token_codec_payload(token_codec_spec),
            "block_transports": tuple(
                block_transport_payload(spec) for spec in block_transport_specs
            ),
            "corpus": str(args.corpus),
            "corpus_sha3_256": hashlib.sha3_256(args.corpus.read_bytes()).hexdigest(),
            "split_documents": {
                split: len(items) for split, items in documents.items()
            },
            "results": results,
        }
    path = stamped_json(args.out, description, payload)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
