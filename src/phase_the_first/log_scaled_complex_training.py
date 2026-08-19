# pyright: strict

"""Matched unit-sphere and log-scaled native-complex training instrument.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import secrets
import subprocess
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal, cast
from zoneinfo import ZoneInfo

import torch
from torch import Tensor, nn
from torch.nn import functional as F

type ScaleMode = Literal["unit", "log_scaled"]


@dataclass(frozen=True, slots=True)
class RunRoots:
    """Named 256-bit roots for distinct logical random objects."""

    initialization: str
    training_batches: str
    provenance: str

    @classmethod
    def elect(cls) -> RunRoots:
        initialization = secrets.token_hex(32)
        training_batches = secrets.token_hex(32)
        while training_batches == initialization:
            training_batches = secrets.token_hex(32)
        return cls(
            initialization=initialization,
            training_batches=training_batches,
            provenance="operating-system CSPRNG via secrets.token_hex",
        )

    def validate(self) -> None:
        for name, root in (
            ("initialization", self.initialization),
            ("training_batches", self.training_batches),
        ):
            try:
                decoded = bytes.fromhex(root)
            except ValueError as error:
                raise ValueError(f"{name} root must be hexadecimal") from error
            if len(decoded) != 32 or len(root) != 64:
                raise ValueError(f"{name} root must encode exactly 256 bits")
        if self.initialization == self.training_batches:
            raise ValueError("named roots must be pairwise distinct")

    def torch_seed(self, name: Literal["initialization", "training_batches"]) -> int:
        self.validate()
        root = (
            self.initialization if name == "initialization" else self.training_batches
        )
        digest = hashlib.sha3_256(bytes.fromhex(root) + name.encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def _vector_norm(value: Tensor, dim: int, keepdim: bool = True) -> Tensor:
    return cast(
        Tensor,
        torch.linalg.vector_norm(  # pyright: ignore[reportUnknownMemberType]
            value, dim=dim, keepdim=keepdim
        ),
    )


def _canonical_direction(value: Tensor, axis: int) -> Tensor:
    basis = torch.zeros(value.shape[axis], dtype=value.dtype, device=value.device)
    basis[0] = 1.0
    shape = [1] * value.ndim
    shape[axis] = value.shape[axis]
    return basis.reshape(shape).expand_as(value)


def _invalid_state_count(state: LogComplexState) -> Tensor:
    direction_finite = torch.isfinite(state.direction.real) & torch.isfinite(
        state.direction.imag
    )
    norm = _vector_norm(state.direction, -1)
    norm_valid = torch.isfinite(norm) & torch.isclose(
        norm, torch.ones_like(norm), rtol=2e-4, atol=2e-5
    )
    scale_valid = torch.isfinite(state.log_scale) | torch.isneginf(state.log_scale)
    valid = direction_finite.all(dim=-1, keepdim=True) & norm_valid & scale_valid
    return (~valid).sum()


@dataclass(frozen=True, slots=True)
class LogComplexState:
    """Complex vector as a unit direction and real log norm.

    Zero is canonicalized as ``log_scale=-inf`` and first-basis direction.
    """

    direction: Tensor
    log_scale: Tensor

    @classmethod
    def factor(
        cls, value: Tensor, base_log_scale: Tensor | None = None
    ) -> LogComplexState:
        if not torch.is_complex(value):
            raise TypeError("log-complex state requires a complex tensor")
        norm = _vector_norm(value, -1)
        torch._assert_async(  # pyright: ignore[reportPrivateUsage, reportPrivateImportUsage]
            torch.all(torch.isfinite(norm)), "log-complex direction norm is not finite"
        )
        zero = norm == 0
        safe_norm = torch.where(zero, torch.ones_like(norm), norm)
        direction = value / safe_norm
        direction = torch.where(zero, _canonical_direction(value, -1), direction)
        local_log_scale = torch.log(safe_norm)
        if base_log_scale is not None:
            local_log_scale = local_log_scale + base_log_scale
            zero = zero | torch.isneginf(base_log_scale)
        log_scale = torch.where(
            zero, torch.full_like(local_log_scale, float("-inf")), local_log_scale
        )
        return cls(direction, log_scale)

    @classmethod
    def zero_like(cls, value: Tensor) -> LogComplexState:
        direction = _canonical_direction(value, -1)
        scale_shape = (*value.shape[:-1], 1)
        return cls(
            direction,
            torch.full(
                scale_shape, float("-inf"), device=value.device, dtype=value.real.dtype
            ),
        )

    def linear(self, weight: Tensor) -> LogComplexState:
        return LogComplexState.factor(F.linear(self.direction, weight), self.log_scale)

    def add(self, other: LogComplexState) -> LogComplexState:
        if self.direction.shape != other.direction.shape:
            raise ValueError("log-complex add shape mismatch")
        maximum = torch.maximum(self.log_scale, other.log_scale)
        safe_maximum = torch.where(
            torch.isfinite(maximum), maximum, torch.zeros_like(maximum)
        )
        first = torch.where(
            torch.isneginf(self.log_scale),
            torch.zeros_like(self.log_scale),
            torch.exp(self.log_scale - safe_maximum),
        )
        second = torch.where(
            torch.isneginf(other.log_scale),
            torch.zeros_like(other.log_scale),
            torch.exp(other.log_scale - safe_maximum),
        )
        return LogComplexState.factor(
            first * self.direction + second * other.direction, safe_maximum
        )

    def scale(self, gain: float) -> LogComplexState:
        if not math.isfinite(gain) or gain <= 0:
            raise ValueError("log-complex scale gain must be finite and positive")
        return LogComplexState(self.direction, self.log_scale + math.log(gain))

    def unit_boundary(self) -> LogComplexState:
        torch._assert_async(  # pyright: ignore[reportPrivateUsage, reportPrivateImportUsage]
            torch.all(torch.isfinite(self.log_scale)),
            "unit state cannot normalize zero or invalid scale",
        )
        return LogComplexState(self.direction, torch.zeros_like(self.log_scale))

    def materialize(self) -> Tensor:
        scale = torch.where(
            torch.isneginf(self.log_scale),
            torch.zeros_like(self.log_scale),
            torch.exp(self.log_scale),
        )
        return scale * self.direction


def sigmoid_log_scaled(significand: Tensor, log_scale: Tensor) -> Tensor:
    """Evaluate sigmoid(exp(log_scale) * significand) without overflow."""
    log_absolute = log_scale + torch.log(significand.abs())
    cap = torch.full_like(log_absolute, math.log(80.0))
    magnitude = torch.exp(torch.minimum(log_absolute, cap))
    return torch.sigmoid(torch.sign(significand) * magnitude)


def _factor_heads(value: Tensor, base_scale: Tensor) -> LogComplexState:
    return LogComplexState.factor(value, base_scale)


def _stable_attention_sum(weights: Tensor, value: LogComplexState) -> LogComplexState:
    # weights: [batch, heads, query, key]; value: [batch, heads, key, width]
    log_weight = torch.where(
        weights > 0,
        torch.log(weights),
        torch.full_like(weights, float("-inf")),
    )
    term_scale = log_weight[..., None] + value.log_scale[:, :, None, :, :]
    maximum = term_scale.amax(dim=3, keepdim=True)
    safe_maximum = torch.where(
        torch.isfinite(maximum), maximum, torch.zeros_like(maximum)
    )
    coefficient = torch.where(
        torch.isneginf(term_scale),
        torch.zeros_like(term_scale),
        torch.exp(term_scale - safe_maximum),
    )
    combined = torch.sum(coefficient * value.direction[:, :, None, :, :], dim=3)
    return LogComplexState.factor(combined, safe_maximum.squeeze(3))


def _join_heads(state: LogComplexState) -> LogComplexState:
    # [batch, heads, tokens, width] -> [batch, tokens, heads*width]
    direction = state.direction.permute(0, 2, 1, 3)
    log_scale = state.log_scale.permute(0, 2, 1, 3)
    maximum = log_scale.amax(dim=2, keepdim=True)
    safe_maximum = torch.where(
        torch.isfinite(maximum), maximum, torch.zeros_like(maximum)
    )
    coefficient = torch.where(
        torch.isneginf(log_scale),
        torch.zeros_like(log_scale),
        torch.exp(log_scale - safe_maximum),
    )
    joined = (coefficient * direction).flatten(2)
    return LogComplexState.factor(joined, safe_maximum.squeeze(2))


def random_unitary(width: int, generator: torch.Generator) -> Tensor:
    gaussian = torch.randn(width, width, dtype=torch.complex64, generator=generator)
    q, r = cast(
        tuple[Tensor, Tensor],
        torch.linalg.qr(gaussian),  # pyright: ignore[reportUnknownMemberType]
    )
    diagonal = torch.diagonal(r)
    phase = diagonal / diagonal.abs()
    return q * phase.unsqueeze(0)


def _derived_torch_seed(seed: int, domain: str) -> int:
    encoded_seed = seed.to_bytes(8, "big", signed=False)
    digest = hashlib.sha3_256(encoded_seed + domain.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def _generator(seed: int, domain: str) -> torch.Generator:
    return torch.Generator().manual_seed(_derived_torch_seed(seed, domain))


class MatchedComplexBlock(nn.Module):
    """One complex attention/MLP block with a fixed unitary rotation."""

    rotation: Tensor

    def __init__(
        self,
        *,
        width: int,
        heads: int,
        hidden_width: int,
        generator: torch.Generator,
    ) -> None:
        super().__init__()
        if width % heads:
            raise ValueError("width must be head-aligned")
        self.width = width
        self.heads = heads
        self.head_width = width // heads
        self.qkv = nn.Parameter(
            torch.randn(3 * width, width, dtype=torch.complex64, generator=generator)
            / math.sqrt(2 * width)
        )
        self.attention_out = nn.Parameter(
            torch.randn(width, width, dtype=torch.complex64, generator=generator)
            / math.sqrt(2 * width)
        )
        self.ff_content = nn.Parameter(
            torch.randn(hidden_width, width, dtype=torch.complex64, generator=generator)
            / math.sqrt(2 * width)
        )
        self.ff_gate = nn.Parameter(
            torch.randn(hidden_width, width, dtype=torch.complex64, generator=generator)
            / math.sqrt(2 * width)
        )
        self.ff_out = nn.Parameter(
            torch.randn(width, hidden_width, dtype=torch.complex64, generator=generator)
            / math.sqrt(2 * hidden_width)
        )
        self.register_buffer("rotation", random_unitary(width, generator))

    @staticmethod
    def _boundary(state: LogComplexState, mode: ScaleMode) -> LogComplexState:
        return state.unit_boundary() if mode == "unit" else state

    def _attention(self, state: LogComplexState) -> tuple[LogComplexState, Tensor]:
        batch, tokens, _ = state.direction.shape
        projected = F.linear(state.direction, self.qkv)
        projected = projected.reshape(
            batch, tokens, 3, self.heads, self.head_width
        ).permute(2, 0, 3, 1, 4)
        q_raw, k_raw, v_raw = projected.unbind(dim=0)
        head_scale = state.log_scale[:, None, :, :]
        query = _factor_heads(q_raw, head_scale)
        key = _factor_heads(k_raw, head_scale)
        value = _factor_heads(v_raw, head_scale)
        base_score = torch.einsum(
            "bhid,bhjd->bhij", query.direction.conj(), key.direction
        ).real / math.sqrt(2 * self.head_width)
        score_scale = (
            query.log_scale[:, :, :, None, :] + key.log_scale[:, :, None, :, :]
        ).squeeze(-1)
        attention = sigmoid_log_scaled(base_score, score_scale)
        forbidden = torch.triu(
            torch.ones(tokens, tokens, device=attention.device, dtype=torch.bool),
            diagonal=1,
        )
        attention = attention.masked_fill(forbidden[None, None, :, :], 0.0)
        attended_heads = _stable_attention_sum(attention, value)
        return _join_heads(attended_heads).linear(self.attention_out), attention

    def _feed_forward(self, state: LogComplexState) -> tuple[LogComplexState, Tensor]:
        content = state.linear(self.ff_content)
        gate_base = F.linear(state.direction, self.ff_gate).real
        gate = sigmoid_log_scaled(gate_base, state.log_scale)
        gated = LogComplexState.factor(content.direction * gate, content.log_scale)
        return gated.linear(self.ff_out), gate

    def forward(
        self, state: LogComplexState, mode: ScaleMode, residual_gain: float
    ) -> tuple[LogComplexState, dict[str, Tensor]]:
        layer_input = self._boundary(state, mode)
        rotated = F.linear(layer_input.direction, self.rotation)
        state = LogComplexState(rotated, layer_input.log_scale)
        attention_update, attention = self._attention(state)
        state = self._boundary(state.add(attention_update.scale(residual_gain)), mode)
        post_attention = state
        feed_forward_update, gate = self._feed_forward(state)
        state = self._boundary(
            state.add(feed_forward_update.scale(residual_gain)), mode
        )
        post_mlp = state
        telemetry = {
            "input_log_scale": layer_input.log_scale.detach(),
            "input_invalid_count": _invalid_state_count(layer_input).detach(),
            "post_attention_log_scale": post_attention.log_scale.detach(),
            "post_attention_invalid_count": _invalid_state_count(
                post_attention
            ).detach(),
            "post_mlp_log_scale": post_mlp.log_scale.detach(),
            "post_mlp_invalid_count": _invalid_state_count(post_mlp).detach(),
            "attention": attention.detach(),
            "gate": gate.detach(),
        }
        return post_mlp, telemetry


class MatchedComplexModel(nn.Module):
    """A matched stack under unit or log-scaled persistent-state semantics."""

    def __init__(
        self,
        *,
        vocab: int,
        width: int,
        heads: int,
        hidden_width: int,
        depth: int = 1,
        residual_gain: float = 1.0,
        mode: ScaleMode,
        seed: int,
    ) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be positive")
        if not math.isfinite(residual_gain) or residual_gain <= 0:
            raise ValueError("residual gain must be finite and positive")
        self.vocab = vocab
        self.width = width
        self.depth = depth
        self.residual_gain = residual_gain
        self.mode = mode
        self.embedding = nn.Parameter(
            torch.randn(
                vocab,
                width,
                dtype=torch.complex64,
                generator=_generator(seed, "embedding"),
            )
            / math.sqrt(2 * width)
        )
        self.blocks = nn.ModuleList(
            MatchedComplexBlock(
                width=width,
                heads=heads,
                hidden_width=hidden_width,
                generator=_generator(seed, f"block_{layer}"),
            )
            for layer in range(depth)
        )
        self.readout = nn.Parameter(
            torch.randn(
                vocab,
                width,
                dtype=torch.complex64,
                generator=_generator(seed, "readout"),
            )
            / math.sqrt(2 * width)
        )
        self.last_telemetry: dict[str, Tensor] = {}

    def _boundary(self, state: LogComplexState) -> LogComplexState:
        return state.unit_boundary() if self.mode == "unit" else state

    def forward(self, tokens: Tensor) -> Tensor:
        token_indicators = F.one_hot(tokens, self.vocab).to(self.embedding.dtype)
        embedded = token_indicators @ self.embedding
        state = self._boundary(LogComplexState.factor(embedded))
        all_telemetry: dict[str, Tensor] = {}
        for layer, block_module in enumerate(self.blocks):
            block = cast(MatchedComplexBlock, block_module)
            state, telemetry = block(state, self.mode, self.residual_gain)
            for name, value in telemetry.items():
                all_telemetry[f"layer_{layer}_{name}"] = value
        materialized = state.materialize()
        torch._assert_async(  # pyright: ignore[reportPrivateUsage, reportPrivateImportUsage]
            torch.all(
                torch.isfinite(materialized.real) & torch.isfinite(materialized.imag)
            ),
            "final complex state is not materializable",
        )
        logits = F.linear(materialized, self.readout).real
        self.last_telemetry = all_telemetry
        return logits


@dataclass(frozen=True)
class RunConfig:
    updates: int = 64
    batch_size: int = 32
    tokens: int = 24
    vocab: int = 31
    width: int = 32
    heads: int = 4
    hidden_width: int = 64
    depth: int = 1
    residual_gain: float = 1.0
    learning_rate: float = 3e-3


def generated_recurrence_batches(
    config: RunConfig, device: torch.device, batch_seed: int
) -> list[tuple[Tensor, Tensor]]:
    generator = torch.Generator().manual_seed(batch_seed)
    batches: list[tuple[Tensor, Tensor]] = []
    for _ in range(config.updates):
        first = torch.randint(config.vocab, (config.batch_size,), generator=generator)
        second = torch.randint(config.vocab, (config.batch_size,), generator=generator)
        sequence = [first, second]
        for position in range(2, config.tokens + 1):
            sequence.append(
                (sequence[-1] + sequence[-2] + position).remainder(config.vocab)
            )
        complete = torch.stack(sequence, dim=1)
        batches.append((complete[:, :-1].to(device), complete[:, 1:].to(device)))
    return batches


def _git_output(arguments: list[str], root: Path) -> str:
    return subprocess.run(
        ["git", *arguments], cwd=root, check=True, capture_output=True, text=True
    ).stdout.strip()


def _gradient_norm(parameters: Iterable[Tensor]) -> Tensor:
    total: Tensor | None = None
    for parameter in parameters:
        gradient = parameter.grad
        if gradient is None:
            raise RuntimeError("matched model parameter has no gradient")
        squared_norm = gradient.abs().square().sum()
        total = squared_norm if total is None else total + squared_norm
    if total is None:
        raise RuntimeError("gradient norm requires at least one parameter")
    return total.sqrt()


def train_arm(
    mode: ScaleMode,
    config: RunConfig,
    batches: list[tuple[Tensor, Tensor]],
    initial_state: dict[str, Tensor],
    device: torch.device,
    initialization_seed: int,
) -> dict[str, object]:
    model = MatchedComplexModel(
        vocab=config.vocab,
        width=config.width,
        heads=config.heads,
        hidden_width=config.hidden_width,
        depth=config.depth,
        residual_gain=config.residual_gain,
        mode=mode,
        seed=initialization_seed,
    ).to(device)
    model.load_state_dict(initial_state)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    rows: list[dict[str, float | int | str]] = []
    for update, (tokens, targets) in enumerate(batches, start=1):
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        logits = model(tokens)
        loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        loss.backward()  # pyright: ignore[reportUnknownMemberType]
        embedding_gradient_norm = _gradient_norm([model.embedding])
        readout_gradient_norm = _gradient_norm([model.readout])
        layer_gradient_norms = [
            _gradient_norm(cast(MatchedComplexBlock, block).parameters())
            for block in model.blocks
        ]
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()  # pyright: ignore[reportUnknownMemberType]
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        telemetry = model.last_telemetry
        allowed_attention_values: list[Tensor] = []
        gate_values: list[Tensor] = []
        for layer in range(config.depth):
            attention = telemetry[f"layer_{layer}_attention"]
            allowed = torch.tril(
                torch.ones(
                    attention.shape[-2:], device=attention.device, dtype=torch.bool
                )
            )[None, None, :, :].expand_as(attention)
            allowed_attention_values.append(attention.masked_select(allowed))
            gate_values.append(telemetry[f"layer_{layer}_gate"].flatten())
        allowed_attention = torch.cat(allowed_attention_values)
        gates = torch.cat(gate_values)
        row: dict[str, float | int | str] = {
            "mode": mode,
            "update": update,
            "loss": float(loss.detach()),
            "gradient_norm": float(gradient_norm.detach()),
            "embedding_gradient_norm": float(embedding_gradient_norm.detach()),
            "readout_gradient_norm": float(readout_gradient_norm.detach()),
            "attention_below_1e-4_fraction": float(
                (allowed_attention < 1e-4).float().mean()
            ),
            "attention_above_1_minus_1e-4_fraction": float(
                (allowed_attention > 1 - 1e-4).float().mean()
            ),
            "gate_below_1e-4_fraction": float((gates < 1e-4).float().mean()),
            "gate_above_1_minus_1e-4_fraction": float(
                (gates > 1 - 1e-4).float().mean()
            ),
            "seconds": time.perf_counter() - started,
        }
        for layer, layer_gradient_norm in enumerate(layer_gradient_norms):
            row[f"layer_{layer}_parameter_gradient_norm"] = float(
                layer_gradient_norm.detach()
            )
            for boundary in ("input", "post_attention", "post_mlp"):
                prefix = f"layer_{layer}_{boundary}"
                log_scale = telemetry[f"{prefix}_log_scale"]
                row[f"{prefix}_log_scale_min"] = float(log_scale.min())
                row[f"{prefix}_log_scale_mean"] = float(log_scale.mean())
                row[f"{prefix}_log_scale_max"] = float(log_scale.max())
                row[f"{prefix}_invalid_count"] = int(
                    telemetry[f"{prefix}_invalid_count"]
                )
        rows.append(row)
    return {
        "mode": mode,
        "rows": rows,
        "final_loss": rows[-1]["loss"],
        "mean_seconds": sum(cast(float, row["seconds"]) for row in rows[8:])
        / max(1, len(rows[8:])),
    }


def _write_start_record(
    *,
    out_dir: Path,
    commit: str,
    status: str,
    roots: RunRoots,
    initialization_seed: int,
    batch_seed: int,
    config: RunConfig,
    device: torch.device,
) -> tuple[Path, str]:
    payload = {
        "schema": "log_scaled_complex_training_start.v4",
        "author": "Carter Schonwald",
        "git_commit": commit,
        "git_status_before": status,
        "roots": asdict(roots),
        "derived_torch_seeds": {
            "initialization": initialization_seed,
            "training_batches": batch_seed,
        },
        "config": asdict(config),
        "torch_version": torch.__version__,
        "torch_git_version": torch.version.git_version,
        "cuda_version": torch.version.cuda,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else None,
    }
    encoded = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    digest = hashlib.sha3_256(encoded).hexdigest()
    timestamp = datetime.now(ZoneInfo("America/New_York")).strftime("%Y%m%dT%H%M%SNYC")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = (
        out_dir / f"log_scaled_complex_training_start_v4_{timestamp}_{digest[:12]}.json"
    )
    path.write_bytes(encoded)
    return path, digest


def run(config: RunConfig, out_dir: Path, roots: RunRoots) -> Path:
    root = Path(__file__).resolve().parents[2]
    status = _git_output(["status", "--porcelain"], root)
    if status:
        raise RuntimeError("experiment checkout must be clean")
    commit = _git_output(["rev-parse", "HEAD"], root)
    roots.validate()
    initialization_seed = roots.torch_seed("initialization")
    batch_seed = roots.torch_seed("training_batches")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    start_record_path, start_record_digest = _write_start_record(
        out_dir=out_dir,
        commit=commit,
        status=status,
        roots=roots,
        initialization_seed=initialization_seed,
        batch_seed=batch_seed,
        config=config,
        device=device,
    )
    batches = generated_recurrence_batches(config, device, batch_seed)
    reference = MatchedComplexModel(
        vocab=config.vocab,
        width=config.width,
        heads=config.heads,
        hidden_width=config.hidden_width,
        depth=config.depth,
        residual_gain=config.residual_gain,
        mode="unit",
        seed=initialization_seed,
    )
    initial_state = {
        name: value.detach().clone() for name, value in reference.state_dict().items()
    }
    arms = [
        train_arm("unit", config, batches, initial_state, device, initialization_seed),
        train_arm(
            "log_scaled", config, batches, initial_state, device, initialization_seed
        ),
    ]
    payload = {
        "schema": "log_scaled_complex_training.v4",
        "author": "Carter Schonwald",
        "git_commit": commit,
        "git_status_before": status,
        "torch_version": torch.__version__,
        "torch_git_version": torch.version.git_version,
        "cuda_version": torch.version.cuda,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else None,
        "roots": asdict(roots),
        "derived_torch_seeds": {
            "initialization": initialization_seed,
            "training_batches": batch_seed,
        },
        "start_record": {
            "path": str(start_record_path),
            "sha3_256": start_record_digest,
        },
        "config": asdict(config),
        "arms": arms,
    }
    encoded = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    digest = hashlib.sha3_256(encoded).hexdigest()[:12]
    timestamp = datetime.now(ZoneInfo("America/New_York")).strftime("%Y%m%dT%H%M%SNYC")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"log_scaled_complex_training_result_v4_{timestamp}_{digest}.json"
    path.write_bytes(encoded)
    if _git_output(["status", "--porcelain"], root):
        raise RuntimeError("experiment checkout became dirty")
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=Path("runs/log_scaled_complex_training")
    )
    parser.add_argument("--updates", type=int, default=64)
    parser.add_argument("--depth", type=int, default=1)
    parser.add_argument("--residual-gain", type=float, default=1.0)
    parser.add_argument("--initialization-root")
    parser.add_argument("--training-batches-root")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    initialization_root = cast(str | None, args.initialization_root)
    training_batches_root = cast(str | None, args.training_batches_root)
    if (initialization_root is None) != (training_batches_root is None):
        raise SystemExit("explicit replay requires both named roots")
    roots = (
        RunRoots.elect()
        if initialization_root is None
        else RunRoots(
            initialization=initialization_root,
            training_batches=cast(str, training_batches_root),
            provenance="explicit replay roots supplied on command line",
        )
    )
    config = RunConfig(
        updates=cast(int, args.updates),
        depth=cast(int, args.depth),
        residual_gain=cast(float, args.residual_gain),
    )
    print(run(config, cast(Path, args.out), roots))


if __name__ == "__main__":
    main()
