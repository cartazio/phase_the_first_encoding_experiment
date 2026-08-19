#!/usr/bin/env python3
"""Benchmark complex encodings in the actual phase-block mathematics.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import statistics
import time
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

import torch
from torch import Tensor, nn

from phase_the_first.complex_cartesian_benchmark import (
    NativeComplexLinear,
    complex_linear_real_flops,
    parameter_storage_bytes,
    replace_split_real_complex_linears,
    represented_real_parameter_count,
)
from phase_the_first.evidence import (
    BundleMember,
    SourceClosure,
    atomic_write,
    canonical_json_bytes,
    content_addressed_path,
    snapshot_source_closure,
    timestamp_nyc,
    write_bundle,
)
from phase_the_first.hierarchical.complex_polar import (
    ComplexLinear,
    ComplexPolarTensor,
    DiagonalUnitaryGauge,
    PolarRMSNorm,
)
from phase_the_first.hierarchical.runtime import (
    configure_deterministic_runtime,
    derive_seed,
    seed_torch,
)
from phase_the_first.hierarchical.suite import (
    ExperimentConfig,
    PolarNativeBlock,
    RelationFeatures,
    exact_matched_native_polar_widths,
    initialize_named_backbone_modules,
)
from phase_the_first.randomness import SEED_PROVENANCE, fresh_named_seed_roots
from phase_the_first.toolchains import configure_official_torch_runtime

AUTHOR = "Carter Schonwald"
ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT_ROOT = ROOT / "runs/complex_cartesian_representation"
ARTIFACT_VERSION = 4
BACKENDS = ("split_real_linear", "native_complex_linear")
MODES = ("eager", "compiled")
SOURCE_PATHS = (
    Path("experiments/performance/complex_cartesian_representation/run.py"),
    Path("experiments/performance/complex_cartesian_representation/README.md"),
    Path("src/phase_the_first/complex_cartesian_benchmark.py"),
    Path("src/phase_the_first/hierarchical/complex_polar.py"),
    Path("src/phase_the_first/hierarchical/runtime.py"),
    Path("src/phase_the_first/hierarchical/suite.py"),
    Path("src/phase_the_first/randomness.py"),
    Path("src/phase_the_first/toolchains/official_torch.py"),
    Path("tests/test_complex_cartesian_benchmark.py"),
    Path("pyproject.toml"),
    Path("uv.lock"),
)

type Backend = str
type Mode = str


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    replications: int = 3
    warmup_updates: int = 5
    measured_updates: int = 30
    batch_size: int = 24
    sequence_length: int = 64
    complex_width: int = 48
    layers: int = 3
    heads: int = 4
    learning_rate: float = 2e-3

    def __post_init__(self) -> None:
        counts = (
            self.replications,
            self.warmup_updates,
            self.measured_updates,
            self.batch_size,
            self.sequence_length,
            self.complex_width,
            self.layers,
            self.heads,
        )
        if min(counts) < 1:
            raise ValueError("all benchmark counts must be positive")
        if self.complex_width * 2 % self.heads:
            raise ValueError("real model width must be head-aligned")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0.0:
            raise ValueError("learning rate must be finite and positive")


@dataclass(frozen=True, slots=True)
class Treatment:
    replication: int
    backend: Backend
    mode: Mode

    @property
    def identity(self) -> str:
        return f"replication_{self.replication}/{self.mode}/{self.backend}"


@dataclass(frozen=True, slots=True)
class ModelResources:
    represented_real_parameters: int
    parameter_storage_bytes: int
    parameter_tensors: int
    split_real_complex_linears: int
    native_complex_linears: int


@dataclass(frozen=True, slots=True)
class LinearFlopBudget:
    modules: int
    complex_weight_elements: int
    rows_per_module: int
    forward_real_equivalent_flops: int
    forward_backward_real_equivalent_flops: int


@dataclass(frozen=True, slots=True)
class FixedInputs:
    value: Tensor
    variation_radius: Tensor
    coordinates: Tensor
    cotangent: Tensor


class PhaseBlockStack(nn.Module):
    """The native phase-coupled block path without token/data plumbing."""

    def __init__(self, config: BenchmarkConfig, initialization_seed: int) -> None:
        super().__init__()
        model_config = ExperimentConfig(
            moduli=(11, 97, 193, 257),
            vocab=256,
            memory=config.sequence_length,
            d_model=2 * config.complex_width,
            heads=config.heads,
            layers=config.layers,
            ff_mult=3,
            dropout=0.0,
        )
        self.model_config = model_config
        seed_torch(initialization_seed)
        self.relation = RelationFeatures(model_config, "phase", initialization_seed)
        widths = exact_matched_native_polar_widths(
            model_config,
            nonlinear_phase=True,
            rotate_values=False,
        )
        self.blocks = nn.ModuleList(
            PolarNativeBlock(
                model_config,
                self.relation,
                rotate_values=False,
                causal=True,
                nonlinear_phase=True,
                attention_complex_width=widths.attention_complex,
                feed_forward_hidden_width=widths.feed_forward_complex,
            )
            for _ in range(config.layers)
        )
        self.norm = PolarRMSNorm(config.complex_width)
        self.gauge = DiagonalUnitaryGauge(config.complex_width)
        initialize_named_backbone_modules(
            self.relation, initialization_seed, "relation"
        )
        initialize_named_backbone_modules(self.blocks, initialization_seed, "blocks")
        self.attention_complex_width = widths.attention_complex
        self.feed_forward_complex_width = widths.feed_forward_complex

    def forward(
        self,
        value: Tensor,
        variation_radius: Tensor,
        coordinates: Tensor,
    ) -> Tensor:
        state = ComplexPolarTensor(value, variation_radius)
        for block in self.blocks:
            state = block(state, coordinates)
        return self.gauge(self.norm(state)).value


class BlockVjpObjective(nn.Module):
    """Scalarize the actual block stack with a fixed output cotangent."""

    def __init__(self, stack: PhaseBlockStack) -> None:
        super().__init__()
        self.stack = stack

    def forward(
        self,
        value: Tensor,
        variation_radius: Tensor,
        coordinates: Tensor,
        cotangent: Tensor,
    ) -> Tensor:
        output = self.stack(value, variation_radius, coordinates)
        return (output.conj() * cotangent).real.mean()


def _write_json(
    output_root: Path, description: str, stamp: str, value: object
) -> tuple[Path, bytes]:
    payload = canonical_json_bytes(value)
    path = content_addressed_path(
        output_root,
        description=description,
        format_version=ARTIFACT_VERSION,
        stamp=stamp,
        payload=payload,
        suffix=".json",
    )
    atomic_write(path, payload)
    return path, payload


def _make_stack(
    root: str,
    config: BenchmarkConfig,
    backend: Backend,
    device: torch.device,
) -> PhaseBlockStack:
    stack = PhaseBlockStack(config, derive_seed(root, "phase-block-initialization"))
    stack = stack.to(device)
    if backend == "native_complex_linear":
        report = replace_split_real_complex_linears(stack)
        if report.modules_replaced == 0:
            raise AssertionError("native backend replaced no ComplexLinear modules")
    elif backend != "split_real_linear":
        raise ValueError(f"unknown Cartesian backend {backend!r}")
    return stack


def _make_inputs(
    root: str, config: BenchmarkConfig, device: torch.device
) -> FixedInputs:
    generator = torch.Generator(device="cpu").manual_seed(
        derive_seed(root, "phase-block-inputs")
    )
    shape = (config.batch_size, config.sequence_length, config.complex_width)
    phase = 2.0 * math.pi * torch.rand(shape, generator=generator)
    cotangent_phase = 2.0 * math.pi * torch.rand(shape, generator=generator)
    value = torch.polar(torch.ones_like(phase), phase).to(device).requires_grad_()
    cotangent = torch.polar(torch.ones_like(cotangent_phase), cotangent_phase).to(
        device
    )
    coordinate_columns = tuple(
        torch.randint(
            0,
            modulus,
            (config.batch_size, config.sequence_length),
            generator=generator,
        )
        for modulus in (11, 97, 193, 257)
    )
    coordinates = torch.stack(coordinate_columns, dim=-1).to(device)
    return FixedInputs(
        value=value,
        variation_radius=torch.ones_like(value.real),
        coordinates=coordinates,
        cotangent=cotangent,
    )


def _resources(model: nn.Module) -> ModelResources:
    modules = tuple(model.modules())
    return ModelResources(
        represented_real_parameters=represented_real_parameter_count(model),
        parameter_storage_bytes=parameter_storage_bytes(model),
        parameter_tensors=sum(1 for _ in model.parameters()),
        split_real_complex_linears=sum(
            isinstance(module, ComplexLinear) for module in modules
        ),
        native_complex_linears=sum(
            isinstance(module, NativeComplexLinear) for module in modules
        ),
    )


def _linear_flop_budget(model: nn.Module, config: BenchmarkConfig) -> LinearFlopBudget:
    complex_weight_elements = 0
    modules = 0
    for module in model.modules():
        if isinstance(module, ComplexLinear):
            complex_weight_elements += module.weight_real.numel()
            modules += 1
        elif isinstance(module, NativeComplexLinear):
            complex_weight_elements += module.weight.numel()
            modules += 1
    if modules == 0:
        raise AssertionError("phase stack contains no complex-linear projections")
    rows = config.batch_size * config.sequence_length
    forward = complex_linear_real_flops(rows, complex_weight_elements)
    return LinearFlopBudget(
        modules=modules,
        complex_weight_elements=complex_weight_elements,
        rows_per_module=rows,
        forward_real_equivalent_flops=forward,
        forward_backward_real_equivalent_flops=3 * forward,
    )


def _canonical_parameters(model: nn.Module, *, gradients: bool) -> dict[str, Tensor]:
    parameters = dict(model.named_parameters())
    named_modules = tuple(cast(Iterable[tuple[str, nn.Module]], model.named_modules()))
    split_prefixes = {
        name for name, module in named_modules if isinstance(module, ComplexLinear)
    }
    values: dict[str, Tensor] = {}
    for name, parameter in parameters.items():
        prefix, separator, leaf = name.rpartition(".")
        if separator and prefix in split_prefixes and leaf == "weight_real":
            imaginary = parameters[f"{prefix}.weight_imag"]
            real_value = parameter.grad if gradients else parameter
            imaginary_value = imaginary.grad if gradients else imaginary
            if real_value is None or imaginary_value is None:
                raise AssertionError(f"missing split-real value for {prefix}")
            values[f"{prefix}.weight"] = torch.complex(real_value, imaginary_value)
        elif separator and prefix in split_prefixes and leaf == "weight_imag":
            continue
        else:
            value = parameter.grad if gradients else parameter
            if value is None:
                raise AssertionError(f"missing parameter value for {name}")
            values[name] = value
    return values


def _tensor_map_distance(
    left: Mapping[str, Tensor], right: Mapping[str, Tensor]
) -> dict[str, float]:
    if left.keys() != right.keys():
        raise AssertionError("canonical parameter keys differ")
    maximum = 0.0
    difference_square = 0.0
    reference_square = 0.0
    for name in left:
        difference = left[name] - right[name]
        maximum = max(maximum, float(difference.abs().max().item()))
        difference_square += float(difference.abs().square().sum().item())
        reference_square += float(right[name].abs().square().sum().item())
    return {
        "maximum_absolute": maximum,
        "relative_l2": math.sqrt(difference_square / max(reference_square, 1e-30)),
    }


def _tensor_distance(left: Tensor, right: Tensor) -> dict[str, float]:
    difference = left - right
    return {
        "maximum_absolute": float(difference.abs().max().item()),
        "relative_l2": float(
            difference.abs().square().sum().sqrt().item()
            / max(right.abs().square().sum().sqrt().item(), 1e-30)
        ),
    }


def _parity_gate(
    root: str,
    config: BenchmarkConfig,
    device: torch.device,
) -> dict[str, object]:
    manual = _make_stack(root, config, "split_real_linear", device)
    native = copy.deepcopy(manual)
    report = replace_split_real_complex_linears(native)
    inputs = _make_inputs(root, config, device)
    native_value = inputs.value.detach().clone().requires_grad_()
    manual_output = manual(inputs.value, inputs.variation_radius, inputs.coordinates)
    native_output = native(native_value, inputs.variation_radius, inputs.coordinates)
    output_distance = _tensor_distance(manual_output, native_output)
    manual_objective = (manual_output.conj() * inputs.cotangent).real.mean()
    native_objective = (native_output.conj() * inputs.cotangent).real.mean()
    manual_objective.backward()
    native_objective.backward()
    gradient_distance = _tensor_map_distance(
        _canonical_parameters(manual, gradients=True),
        _canonical_parameters(native, gradients=True),
    )
    if inputs.value.grad is None or native_value.grad is None:
        raise AssertionError("input VJP is missing")
    input_vjp_distance = _tensor_distance(inputs.value.grad, native_value.grad)
    manual_optimizer = torch.optim.AdamW(
        manual.parameters(), lr=config.learning_rate, weight_decay=1e-4
    )
    native_optimizer = torch.optim.AdamW(
        native.parameters(), lr=config.learning_rate, weight_decay=1e-4
    )
    manual_optimizer.step()
    native_optimizer.step()
    parameter_distance = _tensor_map_distance(
        _canonical_parameters(manual, gradients=False),
        _canonical_parameters(native, gradients=False),
    )
    with torch.no_grad():
        post_update_distance = _tensor_distance(
            manual(inputs.value, inputs.variation_radius, inputs.coordinates),
            native(native_value, inputs.variation_radius, inputs.coordinates),
        )
    if (
        output_distance["relative_l2"] > 2e-5
        or gradient_distance["relative_l2"] > 5e-4
        or input_vjp_distance["relative_l2"] > 5e-4
        or parameter_distance["relative_l2"] > 2e-5
        or post_update_distance["relative_l2"] > 5e-4
    ):
        raise AssertionError("phase-block Cartesian backend parity gate failed")
    return {
        "replacement": asdict(report),
        "manual_resources": asdict(_resources(manual)),
        "native_resources": asdict(_resources(native)),
        "forward_output": output_distance,
        "objective_absolute": abs(
            float(manual_objective.item()) - float(native_objective.item())
        ),
        "parameter_gradient": gradient_distance,
        "input_vjp": input_vjp_distance,
        "post_adamw_parameters": parameter_distance,
        "post_adamw_output": post_update_distance,
    }


def _compile_objective(objective: BlockVjpObjective, mode: Mode) -> nn.Module:
    if mode == "eager":
        return objective
    if mode != "compiled":
        raise ValueError(f"unknown execution mode {mode!r}")
    return cast(
        nn.Module,
        torch.compile(objective, fullgraph=True, dynamic=False, mode="default"),
    )


def _training_update(
    objective: nn.Module,
    raw_stack: PhaseBlockStack,
    optimizer: torch.optim.Optimizer,
    inputs: FixedInputs,
) -> Tensor:
    optimizer.zero_grad(set_to_none=True)
    inputs.value.grad = None
    scalar = objective(
        inputs.value,
        inputs.variation_radius,
        inputs.coordinates,
        inputs.cotangent,
    )
    scalar.backward()
    _ = nn.utils.clip_grad_norm_(raw_stack.parameters(), 1.0)
    optimizer.step()
    return scalar.detach()


def _aggregate(
    samples: list[dict[str, float]], linear_flops_per_update: int
) -> dict[str, float | int]:
    wall = [sample["wall_seconds"] for sample in samples]
    cuda = [sample["cuda_milliseconds"] for sample in samples]
    update_rate = len(samples) / sum(wall)
    median_cuda_seconds = statistics.median(cuda) / 1000.0
    return {
        "updates": len(samples),
        "aggregate_synchronized_updates_per_second": update_rate,
        "effective_linear_projection_tflops_per_second": (
            linear_flops_per_update * update_rate / 1.0e12
        ),
        "median_cuda_effective_linear_projection_tflops_per_second": (
            linear_flops_per_update / median_cuda_seconds / 1.0e12
        ),
        "wall_update_milliseconds_median": 1000.0 * statistics.median(wall),
        "wall_update_milliseconds_minimum": 1000.0 * min(wall),
        "wall_update_milliseconds_maximum": 1000.0 * max(wall),
        "cuda_update_milliseconds_median": statistics.median(cuda),
        "cuda_update_milliseconds_minimum": min(cuda),
        "cuda_update_milliseconds_maximum": max(cuda),
    }


def _run_treatment(
    treatment: Treatment,
    config: BenchmarkConfig,
    root: str,
    device: torch.device,
) -> dict[str, object]:
    raw_stack = _make_stack(root, config, treatment.backend, device)
    resources = _resources(raw_stack)
    flop_budget = _linear_flop_budget(raw_stack, config)
    inputs = _make_inputs(root, config, device)
    objective = _compile_objective(BlockVjpObjective(raw_stack), treatment.mode)
    optimizer = torch.optim.AdamW(
        raw_stack.parameters(), lr=config.learning_rate, weight_decay=1e-4
    )
    warmup_started = time.perf_counter()
    for _ in range(config.warmup_updates):
        _ = _training_update(objective, raw_stack, optimizer, inputs)
    torch.cuda.synchronize(device)
    warmup_seconds = time.perf_counter() - warmup_started

    raw_stack = _make_stack(root, config, treatment.backend, device)
    if _resources(raw_stack) != resources:
        raise AssertionError("model resources changed across warmup rewind")
    inputs = _make_inputs(root, config, device)
    objective = _compile_objective(BlockVjpObjective(raw_stack), treatment.mode)
    optimizer = torch.optim.AdamW(
        raw_stack.parameters(), lr=config.learning_rate, weight_decay=1e-4
    )
    torch.cuda.reset_peak_memory_stats(device)
    samples: list[dict[str, float]] = []
    for update in range(1, config.measured_updates + 1):
        torch.cuda.synchronize(device)
        started_event = torch.cuda.Event(enable_timing=True)
        finished_event = torch.cuda.Event(enable_timing=True)
        wall_started = time.perf_counter()
        started_event.record()
        scalar = _training_update(objective, raw_stack, optimizer, inputs)
        finished_event.record()
        finished_event.synchronize()
        samples.append(
            {
                "update": float(update),
                "objective": float(scalar.item()),
                "wall_seconds": time.perf_counter() - wall_started,
                "cuda_milliseconds": float(started_event.elapsed_time(finished_event)),
            }
        )
    return {
        "identity": treatment.identity,
        "replication": treatment.replication,
        "backend": treatment.backend,
        "mode": treatment.mode,
        "resources": asdict(resources),
        "linear_flop_budget": asdict(flop_budget),
        "warmup_updates": config.warmup_updates,
        "warmup_seconds_including_lazy_compilation": warmup_seconds,
        "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(device),
        "aggregate": _aggregate(
            samples, flop_budget.forward_backward_real_equivalent_flops
        ),
        "raw_update_samples": samples,
    }


def _comparisons(results: list[dict[str, object]]) -> list[dict[str, object]]:
    comparisons: list[dict[str, object]] = []
    for replication in sorted({cast(int, item["replication"]) for item in results}):
        for mode in MODES:
            by_backend = {
                cast(str, item["backend"]): cast(
                    dict[str, float | int], item["aggregate"]
                )
                for item in results
                if item["replication"] == replication and item["mode"] == mode
            }
            split_rate = float(
                by_backend["split_real_linear"][
                    "aggregate_synchronized_updates_per_second"
                ]
            )
            native_rate = float(
                by_backend["native_complex_linear"][
                    "aggregate_synchronized_updates_per_second"
                ]
            )
            comparisons.append(
                {
                    "replication": replication,
                    "mode": mode,
                    "split_real_updates_per_second": split_rate,
                    "native_complex_updates_per_second": native_rate,
                    "native_over_split_real_throughput_ratio": native_rate / split_rate,
                }
            )
    return comparisons


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replications", type=int, default=3)
    parser.add_argument("--warmup-updates", type=int, default=5)
    parser.add_argument("--measured-updates", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--sequence-length", type=int, default=64)
    parser.add_argument("--complex-width", type=int, default=48)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    config = BenchmarkConfig(
        replications=args.replications,
        warmup_updates=args.warmup_updates,
        measured_updates=args.measured_updates,
        batch_size=args.batch_size,
        sequence_length=args.sequence_length,
        complex_width=args.complex_width,
        layers=args.layers,
        heads=args.heads,
        learning_rate=args.learning_rate,
    )
    output_root = cast(Path, args.output_root)
    stamp = timestamp_nyc()
    source_closure = SourceClosure.capture(ROOT, SOURCE_PATHS)
    roots = fresh_named_seed_roots(
        tuple(f"replication_{index}" for index in range(config.replications))
        + ("treatment_order",)
    )
    start = {
        "format": "complex_cartesian_phase_block_start.v4",
        "author": AUTHOR,
        "config": asdict(config),
        "seed_provenance": SEED_PROVENANCE,
        "roots": roots,
        "source_closure": source_closure.payload(),
        "question": (
            "same actual phase-coupled block mathematics; split-real four-linear "
            "versus native-complex linear backend"
        ),
    }
    start_path, start_payload = _write_json(
        output_root, "complex_cartesian_phase_block_start", stamp, start
    )
    toolchain = configure_official_torch_runtime()
    configure_deterministic_runtime()
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda")
    parity = _parity_gate(roots["replication_0"], config, device)
    treatments = [
        Treatment(replication, backend, mode)
        for replication in range(config.replications)
        for mode in MODES
        for backend in BACKENDS
    ]
    random.Random(int(roots["treatment_order"][:16], 16)).shuffle(treatments)
    results: list[dict[str, object]] = []
    for index, treatment in enumerate(treatments, start=1):
        print(f"[{index}/{len(treatments)}] {treatment.identity}", flush=True)
        result = _run_treatment(
            treatment,
            config,
            roots[f"replication_{treatment.replication}"],
            device,
        )
        results.append(result)
        print(json.dumps(result["aggregate"], sort_keys=True), flush=True)
    payload = {
        "format": "complex_cartesian_phase_block_result.v4",
        "author": AUTHOR,
        "config": asdict(config),
        "toolchain": toolchain,
        "model_math": {
            "stack": (
                "3x PolarNativeBlock: phase coupling, Hermitian causal attention, "
                "radial/phase feed-forward, residuals, final PolarRMSNorm and "
                "diagonal unitary gauge"
            ),
            "authoritative_state": "Cartesian complex value plus variation envelope",
            "input": "fixed unit phasors, lawful modular coordinates",
            "backward_scalarization": "fixed output cotangent VJP",
            "flop_convention": (
                "ComplexLinear projections only: 8 real FLOPs per complex MAC; "
                "three GEMM-equivalent passes for forward, input gradient, and "
                "weight gradient. Non-GEMM block and optimizer work is timed but "
                "excluded from the FLOP numerator."
            ),
            "optimizer": "AdamW(lr, weight_decay=1e-4), clip_norm=1.0",
            "changed_variable": "ComplexLinear implementation only",
        },
        "seed_provenance": SEED_PROVENANCE,
        "roots": roots,
        "treatment_order": [treatment.identity for treatment in treatments],
        "parity_gate": parity,
        "timing_protocol": (
            "device-synchronized every update; includes actual block forward, fixed "
            "VJP scalarization, backward, gradient clipping, and AdamW"
        ),
        "comparisons": _comparisons(results),
        "source_closure": source_closure.payload(),
        "results": results,
    }
    result_path, result_payload = _write_json(
        output_root, "complex_cartesian_phase_block_result", stamp, payload
    )
    source_snapshots = snapshot_source_closure(
        output_root,
        ROOT,
        source_closure,
        description_prefix="complex_cartesian_phase_block_source",
        format_version=ARTIFACT_VERSION,
        stamp=stamp,
    )
    bundle = write_bundle(
        output_root,
        description="complex_cartesian_phase_block_bundle",
        format_version=ARTIFACT_VERSION,
        stamp=stamp,
        members=(
            BundleMember(f"outputs/{start_path.name}", start_payload),
            BundleMember(f"outputs/{result_path.name}", result_payload),
            *(
                BundleMember(
                    f"sources/{snapshot.artifact_path.name}",
                    snapshot.artifact_path.read_bytes(),
                )
                for snapshot in source_snapshots
            ),
        ),
    )
    print(
        json.dumps(
            {
                "start": str(start_path),
                "result": str(result_path),
                "bundle": str(bundle),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
