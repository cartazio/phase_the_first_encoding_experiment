# pyright: strict

"""Optimize byte codebooks on explicit complex polar surfaces.

Author: Carter Schonwald

Provenance: semantic-path continuation of
``experiments/phase_token_transformer/generate_polar_surface_byte_packing---draft-v2.py``
at Git commit ``9292bed6e8af0cbbd3ea044cf0f59d1d200e6ffe``. The torus-only ancestor
is recoverable through ``experiments/HISTORY.md``.

Each of 256 byte symbols receives ``complex_width`` polar coordinates.  The
surface constraint and the phase-equivalence metric are independent choices:

* phase_torus: all lane magnitudes are equal;
* complex_sphere: lane magnitudes vary while total norm stays one;
* sphere metric: global phase is observable;
* projective metric: global phase is gauge.

The optimizer supplies achieved packings, not proofs of global optimality.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from collections.abc import Callable, Mapping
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
from torch import Tensor

AUTHOR = "Carter Schonwald"
ARTIFACT_VERSION = 2
TAU = 2.0 * math.pi

type GeometryKind = Literal["sphere", "projective"]
GEOMETRY_KINDS: tuple[GeometryKind, ...] = ("sphere", "projective")
type SurfaceKind = Literal["phase_torus", "complex_sphere"]
SURFACE_KINDS: tuple[SurfaceKind, ...] = ("phase_torus", "complex_sphere")
type InitializationKind = Literal["random", "lifted_16x256_etf"]


def seed_torch(seed: int) -> None:
    manual_seed = cast(Callable[[int], torch.Generator], torch.manual_seed)  # pyright: ignore[reportUnknownMemberType]
    _ = manual_seed(seed)


def configure_deterministic_runtime() -> None:
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.set_deterministic_debug_mode("error")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def backward_scalar(loss: Tensor) -> None:
    if loss.ndim != 0:
        raise ValueError(f"expected scalar loss, got {tuple(loss.shape)}")
    backward = cast(Callable[[], None], loss.backward)  # pyright: ignore[reportUnknownMemberType]
    backward()


def step_optimizer(optimizer: torch.optim.Optimizer) -> None:
    step = cast(Callable[[], object], optimizer.step)
    _ = step()


def derive_seed(root_hex: str, domain: str) -> int:
    root = bytes.fromhex(root_hex)
    digest = hashlib.sha3_256(
        b"polar-surface-byte-packing/v2\0" + domain.encode("utf-8") + b"\0" + root
    ).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


@dataclass(frozen=True)
class PackingConfig:
    symbols: int = 256
    complex_width: int = 48
    restarts: int = 4
    steps: int = 1_000
    learning_rate: float = 3e-2
    initial_inverse_temperature: float = 24.0
    final_inverse_temperature: float = 320.0
    frame_energy_weight: float = 0.05

    def __post_init__(self) -> None:
        if self.symbols < 2 or self.complex_width < 1:
            raise ValueError("packing dimensions must be positive and nontrivial")
        if self.restarts < 1 or self.steps < 1:
            raise ValueError("restarts and steps must be positive")
        positive_values = (
            self.learning_rate,
            self.initial_inverse_temperature,
            self.final_inverse_temperature,
        )
        if not all(math.isfinite(value) and value > 0 for value in positive_values):
            raise ValueError("optimizer scales must be finite and positive")
        if not math.isfinite(self.frame_energy_weight) or self.frame_energy_weight < 0:
            raise ValueError("frame energy weight must be finite and nonnegative")


@dataclass(frozen=True)
class PackingMetrics:
    max_real_inner: float
    max_absolute_inner: float
    max_squared_affinity: float
    mean_squared_affinity: float
    minimum_sphere_chordal_distance: float
    minimum_projective_chordal_distance: float
    codeword_norm_max_error: float
    equal_lane_radius_max_deviation: float

    def payload(self) -> dict[str, float]:
        return {
            "max_real_inner": self.max_real_inner,
            "max_absolute_inner": self.max_absolute_inner,
            "max_squared_affinity": self.max_squared_affinity,
            "mean_squared_affinity": self.mean_squared_affinity,
            "minimum_sphere_chordal_distance": self.minimum_sphere_chordal_distance,
            "minimum_projective_chordal_distance": (
                self.minimum_projective_chordal_distance
            ),
            "codeword_norm_max_error": self.codeword_norm_max_error,
            "equal_lane_radius_max_deviation": (self.equal_lane_radius_max_deviation),
        }


@dataclass(frozen=True)
class RestartResult:
    restart: int
    seed: int
    initialization: InitializationKind
    initial: PackingMetrics
    final: PackingMetrics
    final_loss: float

    def payload(self) -> dict[str, object]:
        return {
            "restart": self.restart,
            "seed": self.seed,
            "initialization": self.initialization,
            "initial": self.initial.payload(),
            "final": self.final.payload(),
            "final_loss": self.final_loss,
        }


@dataclass(frozen=True)
class OptimizedPacking:
    surface: SurfaceKind
    geometry: GeometryKind
    selected_restart: int
    codewords: Tensor
    metrics: PackingMetrics
    restarts: tuple[RestartResult, ...]


def polar_codewords(
    angles: Tensor,
    log_amplitudes: Tensor,
    surface: SurfaceKind,
    geometry: GeometryKind,
) -> Tensor:
    if angles.ndim != 2:
        raise ValueError("angles must have shape [symbols, complex_width]")
    if log_amplitudes.shape != angles.shape:
        raise ValueError("log amplitudes must match angle shape")
    gauge_fixed = angles - angles[:, :1] if geometry == "projective" else angles
    if surface == "phase_torus":
        amplitudes = torch.full_like(gauge_fixed, 1.0 / math.sqrt(angles.shape[1]))
    else:
        amplitudes = torch.softmax(2.0 * log_amplitudes, dim=-1).sqrt()
    return torch.polar(amplitudes, gauge_fixed)


def off_diagonal(matrix: Tensor) -> Tensor:
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("matrix must be square")
    mask = ~torch.eye(matrix.shape[0], device=matrix.device, dtype=torch.bool)
    return matrix[mask]


def packing_metrics(codewords: Tensor) -> PackingMetrics:
    gram = codewords.conj() @ codewords.T
    off_real = off_diagonal(gram.real)
    off_absolute = off_diagonal(gram.abs())
    squared_affinity = off_absolute.square()
    max_real = float(off_real.max().detach())
    max_absolute = float(off_absolute.max().detach())
    max_affinity = float(squared_affinity.max().detach())
    codeword_norms = codewords.abs().square().sum(dim=-1).sqrt()
    expected_lane_radius = 1.0 / math.sqrt(codewords.shape[1])
    return PackingMetrics(
        max_real_inner=max_real,
        max_absolute_inner=max_absolute,
        max_squared_affinity=max_affinity,
        mean_squared_affinity=float(squared_affinity.mean().detach()),
        minimum_sphere_chordal_distance=math.sqrt(max(0.0, 2.0 - 2.0 * max_real)),
        minimum_projective_chordal_distance=math.sqrt(max(0.0, 1.0 - max_affinity)),
        codeword_norm_max_error=float((codeword_norms - 1.0).abs().max().detach()),
        equal_lane_radius_max_deviation=float(
            (codewords.abs() - expected_lane_radius).abs().max().detach()
        ),
    )


def inverse_temperature(config: PackingConfig, step: int) -> float:
    fraction = step / max(1, config.steps - 1)
    log_initial = math.log(config.initial_inverse_temperature)
    log_final = math.log(config.final_inverse_temperature)
    return math.exp(log_initial + fraction * (log_final - log_initial))


def packing_loss(
    codewords: Tensor,
    geometry: GeometryKind,
    inverse_temp: float,
    frame_energy_weight: float,
) -> Tensor:
    gram = codewords.conj() @ codewords.T
    separation_values = (
        off_diagonal(gram.real)
        if geometry == "sphere"
        else off_diagonal(gram.abs().square())
    )
    smooth_max = torch.logsumexp(inverse_temp * separation_values, dim=0) / inverse_temp
    frame_energy = off_diagonal(gram.abs().square()).mean()
    return smooth_max + frame_energy_weight * frame_energy


def random_polar_parameters(
    config: PackingConfig, device: torch.device
) -> tuple[Tensor, Tensor]:
    real = torch.randn(
        config.symbols, config.complex_width, device=device, dtype=torch.float32
    )
    imaginary = torch.randn_like(real)
    raw = torch.complex(real, imaginary)
    raw_norm = raw.abs().square().sum(dim=-1, keepdim=True).sqrt()
    normalized = raw / raw_norm
    return torch.angle(normalized), normalized.abs().clamp_min(1e-12).log()


def load_lifted_etf(path: Path, config: PackingConfig, device: torch.device) -> Tensor:
    source_dimension = 16
    expected_values = 2 * config.symbols * source_dimension
    values = tuple(float(value) for value in path.read_text().splitlines())
    if len(values) != expected_values:
        raise ValueError(
            f"known ETF has {len(values)} scalars; expected {expected_values}"
        )
    flat = torch.tensor(values, device=device, dtype=torch.float32)
    component_count = config.symbols * source_dimension
    real = flat[:component_count].reshape(config.symbols, source_dimension)
    imaginary = flat[component_count:].reshape(config.symbols, source_dimension)
    source = torch.complex(real, imaginary)
    source_norm = source.abs().square().sum(dim=-1, keepdim=True).sqrt()
    source = source / source_norm
    lifted = torch.zeros(
        config.symbols,
        config.complex_width,
        device=device,
        dtype=torch.complex64,
    )
    lifted[:, :source_dimension] = source
    return lifted


def initial_polar_parameters(
    initialization: InitializationKind,
    known_etf: Tensor,
    config: PackingConfig,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    if initialization == "random":
        return random_polar_parameters(config, device)
    known_amplitudes = known_etf.abs()
    occupied = known_amplitudes > 1e-8
    exploration_amplitude = 0.02
    exploration_angles = TAU * torch.rand_like(known_amplitudes)
    angles = torch.where(occupied, known_etf.angle(), exploration_angles)
    amplitudes = torch.where(
        occupied,
        known_amplitudes,
        torch.full_like(known_amplitudes, exploration_amplitude),
    )
    log_amplitudes = amplitudes.log()
    return angles, log_amplitudes


def hard_objective(codewords: Tensor, geometry: GeometryKind) -> float:
    gram = codewords.conj() @ codewords.T
    values = (
        off_diagonal(gram.real)
        if geometry == "sphere"
        else off_diagonal(gram.abs().square())
    )
    return float(values.max().detach())


def optimize_packing(
    surface: SurfaceKind,
    geometry: GeometryKind,
    config: PackingConfig,
    root: str,
    device: torch.device,
    known_etf: Tensor,
) -> OptimizedPacking:
    best_codewords: Tensor | None = None
    best_metrics: PackingMetrics | None = None
    best_score = math.inf
    selected_restart = -1
    restart_results: list[RestartResult] = []
    for restart in range(config.restarts):
        initialization: InitializationKind = (
            "lifted_16x256_etf"
            if surface == "complex_sphere" and restart == 0
            else "random"
        )
        seed = derive_seed(root, f"{surface}/{geometry}/restart/{restart}")
        seed_torch(seed)
        initial_angles, initial_log_amplitudes = initial_polar_parameters(
            initialization, known_etf, config, device
        )
        angles = torch.nn.Parameter(initial_angles)
        log_amplitudes = torch.nn.Parameter(initial_log_amplitudes)
        initial_codewords = polar_codewords(
            angles.detach(),
            log_amplitudes.detach(),
            surface,
            geometry,
        )
        initial = packing_metrics(initial_codewords)
        restart_best_codewords = initial_codewords.clone()
        restart_best_score = hard_objective(initial_codewords, geometry)
        parameters = (
            (angles, log_amplitudes) if surface == "complex_sphere" else (angles,)
        )
        optimizer = torch.optim.AdamW(
            parameters, lr=config.learning_rate, weight_decay=0.0
        )
        final_loss = math.nan
        for step in range(config.steps):
            optimizer.zero_grad(set_to_none=True)
            codewords = polar_codewords(angles, log_amplitudes, surface, geometry)
            loss = packing_loss(
                codewords,
                geometry,
                inverse_temperature(config, step),
                config.frame_energy_weight,
            )
            step_score = hard_objective(codewords, geometry)
            if step_score < restart_best_score:
                restart_best_score = step_score
                restart_best_codewords = codewords.detach().clone()
            backward_scalar(loss)
            step_optimizer(optimizer)
            with torch.no_grad():
                angles.remainder_(TAU)
            final_loss = float(loss.detach())
        post_step_codewords = polar_codewords(
            angles.detach(), log_amplitudes.detach(), surface, geometry
        )
        post_step_score = hard_objective(post_step_codewords, geometry)
        if post_step_score < restart_best_score:
            restart_best_codewords = post_step_codewords
        final_codewords = restart_best_codewords
        final_metrics = packing_metrics(final_codewords)
        score = (
            final_metrics.max_real_inner
            if geometry == "sphere"
            else final_metrics.max_squared_affinity
        )
        restart_results.append(
            RestartResult(
                restart,
                seed,
                initialization,
                initial,
                final_metrics,
                final_loss,
            )
        )
        if score < best_score:
            best_score = score
            selected_restart = restart
            best_codewords = final_codewords.clone()
            best_metrics = final_metrics
        print(
            json.dumps(
                {
                    "surface": surface,
                    "geometry": geometry,
                    "restart": restart,
                    "initialization": initialization,
                    "initial_objective": (
                        initial.max_real_inner
                        if geometry == "sphere"
                        else initial.max_squared_affinity
                    ),
                    "final_objective": score,
                }
            ),
            flush=True,
        )
    if best_codewords is None or best_metrics is None:
        raise AssertionError("packing optimizer produced no restart")
    return OptimizedPacking(
        surface,
        geometry,
        selected_restart,
        best_codewords,
        best_metrics,
        tuple(restart_results),
    )


def paired_real_table(codewords: Tensor) -> list[list[float]]:
    table = torch.view_as_real(codewords).flatten(-2).cpu()
    return cast(
        list[list[float]],
        table.tolist(),  # pyright: ignore[reportUnknownMemberType]
    )


def quadrant_bit_codewords(config: PackingConfig, device: torch.device) -> Tensor:
    if config.symbols != 256 or config.complex_width % 8:
        raise ValueError("quadrant-bit reference requires bytes and whole replicas")
    byte_ids = torch.arange(256, device=device, dtype=torch.long)[:, None]
    bit_indices = torch.arange(8, device=device, dtype=torch.long)[None, :]
    bits = ((byte_ids >> bit_indices) & 1).to(torch.float32)
    unit_bits = torch.complex(1.0 - bits, bits)
    replicas = config.complex_width // 8
    return unit_bits.repeat(1, replicas) / math.sqrt(config.complex_width)


def config_payload(config: PackingConfig) -> dict[str, int | float]:
    return {
        "symbols": config.symbols,
        "complex_width": config.complex_width,
        "restarts": config.restarts,
        "steps": config.steps,
        "learning_rate": config.learning_rate,
        "initial_inverse_temperature": config.initial_inverse_temperature,
        "final_inverse_temperature": config.final_inverse_temperature,
        "frame_energy_weight": config.frame_energy_weight,
    }


def packing_payload(
    packing: OptimizedPacking, config: PackingConfig
) -> dict[str, object]:
    codewords = packing.codewords
    roundtrip = torch.tensor(
        paired_real_table(codewords), device=codewords.device, dtype=torch.float32
    )
    roundtrip_complex = torch.view_as_complex(
        roundtrip.reshape(config.symbols, config.complex_width, 2).contiguous()
    )
    roundtrip_error = float((roundtrip_complex - codewords).abs().max().detach())
    if roundtrip_error != 0.0:
        raise AssertionError(
            f"JSON table round-trip changed values by {roundtrip_error}"
        )
    return {
        "surface": packing.surface,
        "geometry": packing.geometry,
        "selected_restart": packing.selected_restart,
        "claim_scope": "locally optimized achieved packing; no global optimum claim",
        "metrics": packing.metrics.payload(),
        "restarts": tuple(result.payload() for result in packing.restarts),
        "paired_real_codebook": paired_real_table(codewords),
        "paired_real_codebook_sha3_256": hashlib.sha3_256(
            json.dumps(paired_real_table(codewords), separators=(",", ":")).encode(
                "utf-8"
            )
        ).hexdigest(),
    }


def stamped_json(
    out_dir: Path, description: str, payload: Mapping[str, object]
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    body = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    digest = hashlib.sha3_256(body).hexdigest()
    timestamp = datetime.now(ZoneInfo("America/New_York")).strftime("%Y%m%dT%H%M%SNYC")
    path = out_dir / f"{description}_v{ARTIFACT_VERSION}_{timestamp}_{digest[:12]}.json"
    path.write_bytes(body)
    if hashlib.sha3_256(path.read_bytes()).hexdigest() != digest:
        raise OSError("written artifact failed SHA3-256 verification")
    return path


@dataclass(frozen=True)
class CliArgs:
    surfaces: tuple[SurfaceKind, ...]
    geometries: tuple[GeometryKind, ...]
    known_etf: Path
    root: str
    device: str
    out: Path
    config: PackingConfig


def parse_args() -> CliArgs:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--surfaces",
        nargs="+",
        choices=SURFACE_KINDS,
        default=("complex_sphere",),
    )
    parser.add_argument(
        "--geometries", nargs="+", choices=GEOMETRY_KINDS, default=GEOMETRY_KINDS
    )
    parser.add_argument(
        "--known-etf",
        type=Path,
        default=Path(
            "data/known_packings/"
            "game_of_sloanes_16x256_etf_v1_20260804T155542NYC_b4be358c1036.txt"
        ),
    )
    parser.add_argument(
        "--root",
        default="9bb4d9dcf83a6bce7899514f9f82ff6c1be28433f88a69f0d897fe716d166dab",
        help="exactly 32 bytes encoded as 64 hexadecimal characters",
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--out", type=Path, default=Path("results/phase_token_transformer")
    )
    parser.add_argument("--restarts", type=int, default=4)
    parser.add_argument("--steps", type=int, default=1_000)
    parser.add_argument("--learning-rate", type=float, default=3e-2)
    raw = parser.parse_args()
    surfaces = cast(tuple[SurfaceKind, ...], tuple(cast(list[str], raw.surfaces)))
    geometries = cast(tuple[GeometryKind, ...], tuple(cast(list[str], raw.geometries)))
    config = PackingConfig(
        restarts=cast(int, raw.restarts),
        steps=cast(int, raw.steps),
        learning_rate=cast(float, raw.learning_rate),
    )
    return CliArgs(
        surfaces,
        geometries,
        cast(Path, raw.known_etf),
        cast(str, raw.root),
        cast(str, raw.device),
        cast(Path, raw.out),
        config,
    )


def main() -> None:
    args = parse_args()
    if len(args.root) != 64:
        raise ValueError("root must be exactly 32 bytes encoded as 64 hex characters")
    try:
        root_bytes = bytes.fromhex(args.root)
    except ValueError as error:
        raise ValueError("root must contain only hexadecimal characters") from error
    if len(root_bytes) != 32:
        raise ValueError("root must encode exactly 32 bytes")
    configure_deterministic_runtime()
    device = torch.device(args.device)
    known_etf = load_lifted_etf(args.known_etf, args.config, device)
    known_etf_metrics = packing_metrics(known_etf)
    expected_etf_squared_affinity = 1.0 / 17.0
    if (
        abs(known_etf_metrics.max_squared_affinity - expected_etf_squared_affinity)
        > 2e-5
    ):
        raise ValueError(
            "known 16x256 ETF does not satisfy its 1/17 squared-squared-affinity identity"
        )
    packings = tuple(
        optimize_packing(
            surface,
            geometry,
            args.config,
            args.root,
            device,
            known_etf,
        )
        for surface in args.surfaces
        for geometry in args.geometries
    )
    source_sha3 = hashlib.sha3_256(Path(__file__).read_bytes()).hexdigest()
    welch_mean_squared_affinity_bound = max(
        0.0,
        (args.config.symbols - args.config.complex_width)
        / (args.config.complex_width * (args.config.symbols - 1)),
    )
    payload: dict[str, object] = {
        "author": AUTHOR,
        "experiment_root": args.root,
        "device": str(device),
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "source_sha3_256": source_sha3,
        "deterministic_runtime": {
            "algorithms_enabled": torch.are_deterministic_algorithms_enabled(),
            "debug_mode": torch.get_deterministic_debug_mode(),
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
        },
        "config": config_payload(args.config),
        "surfaces": args.surfaces,
        "geometries": args.geometries,
        "welch_mean_squared_affinity_lower_bound": (welch_mean_squared_affinity_bound),
        "reference_codebooks": {
            "quadrant_bits": packing_metrics(
                quadrant_bit_codewords(args.config, device)
            ).payload(),
            "lifted_game_of_sloanes_16x256_etf": {
                "source": str(args.known_etf),
                "source_url": (
                    "https://github.com/gnikylime/GameofSloanes/blob/main/"
                    "CurrentBestPackings/16x256_etf.txt"
                ),
                "license": "CC-BY-4.0",
                "sha3_256": hashlib.sha3_256(args.known_etf.read_bytes()).hexdigest(),
                "embedding": "zero-pad C^16 into the first 16 lanes of C^48",
                "metrics": known_etf_metrics.payload(),
            },
        },
        "packings": tuple(
            packing_payload(packing, args.config) for packing in packings
        ),
    }
    path = stamped_json(args.out, "polar_surface_byte_packings", payload)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
