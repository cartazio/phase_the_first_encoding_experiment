# pyright: strict

"""Train matched live unit and log-scaled complex transformer transports.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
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

from phase_the_first.hierarchical.suite import (
    CausalByteTransformer,
    ExperimentConfig,
    LogScaledComplexBlock,
    LogScaledComplexBlockTransport,
    ProseBatch,
    UnitComplexBlock,
    UnitComplexBlockTransport,
)
from phase_the_first.log_scaled_complex_training import RunRoots

type ArmMode = Literal["unit", "log_scaled"]


@dataclass(frozen=True)
class LiveRunConfig:
    updates: int = 64
    batch_size: int = 32
    tokens: int = 24
    vocab: int = 31
    d_model: int = 64
    heads: int = 4
    layers: int = 4
    ff_mult: int = 2
    harmonics: int = 2
    moduli: tuple[int, ...] = (3, 5, 7)
    residual_gain: float = 0.25
    learning_rate: float = 3e-3

    def validate(self) -> None:
        integer_fields = (
            self.updates,
            self.batch_size,
            self.tokens,
            self.vocab,
            self.d_model,
            self.heads,
            self.layers,
            self.ff_mult,
            self.harmonics,
            *self.moduli,
        )
        if any(value < 1 for value in integer_fields):
            raise ValueError("live-run integer configuration values must be positive")
        if self.d_model % 2 or (self.d_model // 2) % self.heads:
            raise ValueError("complex width must be divisible by heads")
        if self.vocab > 256:
            raise ValueError("live byte-model vocabulary cannot exceed 256")
        if not math.isfinite(self.residual_gain) or self.residual_gain <= 0:
            raise ValueError("residual gain must be positive and finite")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning rate must be positive and finite")


def _timestamp() -> str:
    return datetime.now(ZoneInfo("America/New_York")).strftime("%Y%m%dT%H%M%SNYC")


def _git(arguments: list[str], root: Path) -> str:
    return subprocess.run(
        ["git", "-c", "core.longpaths=true", *arguments],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _write_artifact(out_dir: Path, stem: str, payload: dict[str, object]) -> Path:
    encoded = (
        json.dumps(payload, allow_nan=False, indent=2, sort_keys=True).encode("utf-8")
        + b"\n"
    )
    digest = hashlib.sha3_256(encoded).hexdigest()[:12]
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{stem}_{_timestamp()}_{digest}.json"
    path.write_bytes(encoded)
    return path


def _experiment_config(config: LiveRunConfig) -> ExperimentConfig:
    return ExperimentConfig(
        moduli=config.moduli,
        harmonics=config.harmonics,
        d_model=config.d_model,
        heads=config.heads,
        layers=config.layers,
        ff_mult=config.ff_mult,
    )


def _model(
    mode: ArmMode, config: LiveRunConfig, initialization_seed: int
) -> CausalByteTransformer:
    transport = (
        UnitComplexBlockTransport(residual_gain=config.residual_gain)
        if mode == "unit"
        else LogScaledComplexBlockTransport(residual_gain=config.residual_gain)
    )
    return CausalByteTransformer(
        _experiment_config(config),
        "phase_score",
        codec_seed=initialization_seed,
        transformer_seed=initialization_seed,
        block_transport_spec=transport,
    )


def _tensor_state_digest(state: dict[str, Tensor]) -> str:
    digest = hashlib.sha3_256(b"phase-the-first/live-complex-state/v1\0")
    for name, value in sorted(state.items()):
        contiguous = value.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(contiguous.dtype).encode("ascii"))
        digest.update(b"\0")
        digest.update(json.dumps(list(contiguous.shape)).encode("ascii"))
        digest.update(b"\0")
        digest.update(contiguous.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _generated_batches(
    config: LiveRunConfig, batch_seed: int, device: torch.device
) -> list[ProseBatch]:
    generator = torch.Generator().manual_seed(batch_seed)
    positions = torch.arange(config.tokens)
    coords = torch.stack(
        tuple(positions.remainder(modulus) for modulus in config.moduli), dim=-1
    )
    batches: list[ProseBatch] = []
    for _ in range(config.updates):
        first = torch.randint(config.vocab, (config.batch_size,), generator=generator)
        second = torch.randint(config.vocab, (config.batch_size,), generator=generator)
        sequence = [first, second]
        for position in range(2, config.tokens + 1):
            sequence.append(
                (sequence[-1] + sequence[-2] + position).remainder(config.vocab)
            )
        complete = torch.stack(sequence, dim=1)
        batches.append(
            ProseBatch(
                tokens=complete[:, :-1].to(device),
                targets=complete[:, 1:].to(device),
                coords=coords.expand(config.batch_size, -1, -1).to(device),
                flags=torch.zeros(
                    config.batch_size,
                    config.tokens,
                    8,
                    dtype=torch.bool,
                    device=device,
                ),
                score_mask=torch.ones(
                    config.batch_size,
                    config.tokens,
                    dtype=torch.bool,
                    device=device,
                ),
            )
        )
    return batches


def _gradient_norm(parameters: Iterable[nn.Parameter]) -> Tensor:
    total: Tensor | None = None
    for parameter in parameters:
        gradient = parameter.grad
        if gradient is None:
            raise RuntimeError("live matched parameter has no gradient")
        squared = gradient.abs().square().sum()
        total = squared if total is None else total + squared
    if total is None:
        raise RuntimeError("gradient norm requires at least one parameter")
    return total.sqrt()


def _declared_forward_contraction_flops(
    config: LiveRunConfig, relation_width: int
) -> dict[str, int]:
    batch = config.batch_size
    tokens = config.tokens
    complex_width = config.d_model // 2
    hidden = config.ff_mult * complex_width
    heads = config.heads
    head_width = complex_width // heads
    complex_mac = 8
    real_mac = 2
    per_layer = (
        complex_mac * batch * tokens * complex_width * complex_width
        + complex_mac * batch * tokens * complex_width * (3 * complex_width)
        + complex_mac * batch * tokens * complex_width * (heads * relation_width)
        + complex_mac * batch * tokens * complex_width * complex_width
        + 2 * complex_mac * batch * tokens * complex_width * hidden
        + complex_mac * batch * tokens * hidden * complex_width
        + complex_mac * batch * heads * tokens * tokens * head_width
        + 4 * batch * heads * tokens * tokens * head_width
        + real_mac * batch * heads * tokens * tokens * relation_width
    )
    decode = real_mac * batch * tokens * config.d_model * 256
    return {
        "fixed_unitary": complex_mac
        * batch
        * tokens
        * complex_width
        * complex_width
        * config.layers,
        "per_layer_excluding_unitary": (
            per_layer - complex_mac * batch * tokens * complex_width * complex_width
        )
        * config.layers,
        "tied_decode": decode,
        "total": per_layer * config.layers + decode,
    }


def _block_telemetry(
    block: UnitComplexBlock | LogScaledComplexBlock,
) -> tuple[
    tuple[Tensor, Tensor, Tensor],
    tuple[Tensor, Tensor, Tensor],
    Tensor,
    Tensor,
]:
    scales = block.last_boundary_log_scales
    invalid = block.last_boundary_invalid_counts
    attention = block.last_attention
    gate = block.last_gate
    if scales is None or invalid is None or attention is None or gate is None:
        raise RuntimeError("live complex block did not publish telemetry")
    return scales, invalid, attention, gate


def _train_arm(
    mode: ArmMode,
    config: LiveRunConfig,
    batches: list[ProseBatch],
    initial_state: dict[str, Tensor],
    initialization_seed: int,
    device: torch.device,
    declared_flops: int,
) -> dict[str, object]:
    model = _model(mode, config, initialization_seed).to(device)
    model.load_state_dict(initial_state)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    rows: list[dict[str, float | int | str]] = []
    for update, batch in enumerate(batches, start=1):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch)[..., : config.vocab]
        loss = F.cross_entropy(logits.flatten(0, 1), batch.targets.flatten())
        loss.backward()  # pyright: ignore[reportUnknownMemberType]
        for name, parameter in model.named_parameters():
            gradient = parameter.grad
            if gradient is None:
                raise RuntimeError(f"live matched parameter lacks gradient: {name}")
            torch._assert_async(  # pyright: ignore[reportPrivateUsage, reportPrivateImportUsage]
                torch.all(torch.isfinite(gradient)),
                f"live matched gradient is nonfinite: {name}",
            )
        token_codec_gradient = _gradient_norm(model.token_codec.parameters())
        relation_parameters = list(model.relation.parameters())
        relation_gradient = (
            _gradient_norm(relation_parameters)
            if relation_parameters
            else torch.zeros((), device=device)
        )
        layer_gradients = [_gradient_norm(block.parameters()) for block in model.blocks]
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()  # pyright: ignore[reportUnknownMemberType]
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds = time.perf_counter() - started
        row: dict[str, float | int | str] = {
            "mode": mode,
            "update": update,
            "loss": float(loss.detach()),
            "gradient_norm": float(gradient_norm.detach()),
            "token_codec_gradient_norm": float(token_codec_gradient.detach()),
            "relation_gradient_norm": float(relation_gradient.detach()),
            "seconds": seconds,
            "declared_forward_contraction_tflop_per_end_to_end_second": (
                declared_flops / seconds / 1e12
            ),
        }
        allowed_attentions: list[Tensor] = []
        gates: list[Tensor] = []
        for layer, module in enumerate(model.blocks):
            if mode == "unit":
                if not isinstance(module, UnitComplexBlock):
                    raise TypeError("unit arm contains a non-unit block")
                block: UnitComplexBlock | LogScaledComplexBlock = module
            else:
                if not isinstance(module, LogScaledComplexBlock):
                    raise TypeError("log-scaled arm contains a non-log block")
                block = module
            scales, invalid, attention, gate = _block_telemetry(block)
            allowed = torch.tril(
                torch.ones(
                    attention.shape[-2:], device=attention.device, dtype=torch.bool
                )
            )[None, None, :, :].expand_as(attention)
            allowed_attentions.append(attention.masked_select(allowed))
            gates.append(gate.flatten())
            row[f"layer_{layer}_parameter_gradient_norm"] = float(
                layer_gradients[layer].detach()
            )
            for boundary, scale, invalid_count in zip(
                ("input", "post_attention", "post_mlp"),
                scales,
                invalid,
                strict=True,
            ):
                prefix = f"layer_{layer}_{boundary}"
                row[f"{prefix}_log_scale_min"] = float(scale.min())
                row[f"{prefix}_log_scale_mean"] = float(scale.mean())
                row[f"{prefix}_log_scale_max"] = float(scale.max())
                row[f"{prefix}_invalid_count"] = int(invalid_count)
        allowed_attention = torch.cat(allowed_attentions)
        all_gates = torch.cat(gates)
        row["attention_below_1e-4_fraction"] = float(
            (allowed_attention < 1e-4).float().mean()
        )
        row["attention_above_1_minus_1e-4_fraction"] = float(
            (allowed_attention > 1 - 1e-4).float().mean()
        )
        row["gate_below_1e-4_fraction"] = float((all_gates < 1e-4).float().mean())
        row["gate_above_1_minus_1e-4_fraction"] = float(
            (all_gates > 1 - 1e-4).float().mean()
        )
        rows.append(row)
    timed_rows = rows[min(8, len(rows) - 1) :]
    return {
        "mode": mode,
        "rows": rows,
        "first_loss": rows[0]["loss"],
        "final_loss": rows[-1]["loss"],
        "mean_seconds": sum(cast(float, row["seconds"]) for row in timed_rows)
        / len(timed_rows),
    }


def run(config: LiveRunConfig, roots: RunRoots, out_dir: Path) -> Path:
    config.validate()
    roots.validate()
    repository = Path(__file__).resolve().parents[3]
    status = _git(["status", "--porcelain"], repository)
    if status:
        raise RuntimeError(
            "live complex transport experiment requires a clean checkout"
        )
    commit = _git(["rev-parse", "HEAD"], repository)
    initialization_seed = roots.torch_seed("initialization")
    batch_seed = roots.torch_seed("training_batches")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    unit_reference = _model("unit", config, initialization_seed)
    log_reference = _model("log_scaled", config, initialization_seed)
    unit_state = {
        name: value.detach().clone()
        for name, value in unit_reference.state_dict().items()
    }
    log_state = log_reference.state_dict()
    if unit_state.keys() != log_state.keys() or any(
        not torch.equal(unit_state[name], log_state[name]) for name in unit_state
    ):
        raise RuntimeError("live unit/log initial states are not bit-identical")
    initial_digest = _tensor_state_digest(unit_state)
    declared = _declared_forward_contraction_flops(
        config, unit_reference.relation.width
    )
    start_path = _write_artifact(
        out_dir,
        "live_complex_transport_training_start_v1",
        {
            "schema": "live_complex_transport_training_start.v1",
            "author": "Carter Schonwald",
            "git_commit": commit,
            "git_status_before": status,
            "roots": asdict(roots),
            "derived_torch_seeds": {
                "initialization": initialization_seed,
                "training_batches": batch_seed,
            },
            "config": asdict(config),
            "model_path": "phase_the_first.hierarchical.suite.CausalByteTransformer",
            "model_kind": "phase_score",
            "loss_logit_slice": [0, config.vocab],
            "initial_state_sha3_256": initial_digest,
            "declared_forward_contraction_real_flops": declared,
            "flop_scope": (
                "dense projections, fixed unitary, attention QK/value/coordinate "
                "contractions, and tied decode; excludes nonlinear/pointwise, "
                "backward, clipping, and optimizer work"
            ),
            "torch_version": torch.__version__,
            "torch_git_version": torch.version.git_version,
            "cuda_version": torch.version.cuda,
            "device": str(device),
            "device_name": (
                torch.cuda.get_device_name(device) if device.type == "cuda" else None
            ),
        },
    )
    start_digest = hashlib.sha3_256(start_path.read_bytes()).hexdigest()
    batches = _generated_batches(config, batch_seed, device)
    arms = [
        _train_arm(
            mode,
            config,
            batches,
            unit_state,
            initialization_seed,
            device,
            declared["total"],
        )
        for mode in cast(tuple[ArmMode, ArmMode], ("unit", "log_scaled"))
    ]
    result = _write_artifact(
        out_dir,
        "live_complex_transport_training_result_v1",
        {
            "schema": "live_complex_transport_training.v1",
            "author": "Carter Schonwald",
            "git_commit": commit,
            "git_status_before": status,
            "roots": asdict(roots),
            "config": asdict(config),
            "initial_state_sha3_256": initial_digest,
            "start_record": {"path": str(start_path), "sha3_256": start_digest},
            "declared_forward_contraction_real_flops": declared,
            "arms": arms,
            "torch_version": torch.__version__,
            "torch_git_version": torch.version.git_version,
            "cuda_version": torch.version.cuda,
            "device": str(device),
            "device_name": (
                torch.cuda.get_device_name(device) if device.type == "cuda" else None
            ),
        },
    )
    if _git(["status", "--porcelain"], repository):
        raise RuntimeError("live complex transport experiment dirtied its checkout")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--updates", type=int, default=64)
    parser.add_argument("--residual-gain", type=float, default=0.25)
    parser.add_argument("--initialization-root")
    parser.add_argument("--training-batches-root")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("runs/live_complex_transport_training/smoke_v1"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    initialization_root = cast(str | None, args.initialization_root)
    batch_root = cast(str | None, args.training_batches_root)
    if (initialization_root is None) != (batch_root is None):
        raise SystemExit("explicit replay requires both named roots")
    roots = (
        RunRoots.elect()
        if initialization_root is None
        else RunRoots(
            initialization=initialization_root,
            training_batches=cast(str, batch_root),
            provenance="explicit replay roots supplied on command line",
        )
    )
    config = LiveRunConfig(
        updates=cast(int, args.updates),
        residual_gain=cast(float, args.residual_gain),
    )
    print(run(config, roots, cast(Path, args.out)))


if __name__ == "__main__":
    main()
