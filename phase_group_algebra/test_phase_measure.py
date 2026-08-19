"""Exact, derivative, and explicit benchmark checks for phase-measure memory.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import time
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import cast

import torch
from phase_measure import (
    PhaseMeasureConfig,
    PhaseMeasureMemory,
    bind,
    encode_measure,
    finite_difference,
    query,
    translate,
)

from phase_the_first.evidence import (
    atomic_write,
    content_addressed_path,
    timestamp_nyc,
)

ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_ROOT = ROOT.parent / "runs/phase_measure"
ARTIFACT_VERSION = 1


def relative_error(x: torch.Tensor, y: torch.Tensor) -> float:
    relative = cast(
        torch.Tensor,
        ((x - y).abs().norm() / y.abs().norm().clamp_min(1e-30)).detach(),
    )
    return cast(float, relative.item())


def median_time(function: Callable[[], object], repeats: int = 7) -> float:
    elapsed: list[float] = []
    for _ in range(repeats):
        started = time.perf_counter()
        function()
        elapsed.append(time.perf_counter() - started)
    return sorted(elapsed)[len(elapsed) // 2]


@contextmanager
def _torch_threads(count: int) -> Generator[None, None, None]:
    previous = torch.get_num_threads()
    torch.set_num_threads(count)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def exact_algebra_checks() -> dict[str, float]:
    generator = torch.Generator(device="cpu").manual_seed(20260804)
    modulus = 105
    moments = modulus
    support = 7
    points_x = torch.randperm(modulus, generator=generator)[:support]
    points_y = torch.randperm(modulus, generator=generator)[:support]
    weights_x = torch.randn(support, generator=generator, dtype=torch.float64)
    weights_y = torch.randn(support, generator=generator, dtype=torch.float64)
    measure_x = encode_measure(
        points_x,
        weights_x,
        None,
        moments,
        modulus,
        dtype=torch.complex128,
    )
    measure_y = encode_measure(
        points_y,
        weights_y,
        None,
        moments,
        modulus,
        dtype=torch.complex128,
    )

    dense_x = torch.zeros(modulus, dtype=torch.float64)
    dense_y = torch.zeros(modulus, dtype=torch.float64)
    dense_x[points_x] = weights_x
    dense_y[points_y] = weights_y
    dense_convolution = torch.zeros(modulus, dtype=torch.float64)
    for left in range(modulus):
        for right in range(modulus):
            dense_convolution[(left + right) % modulus] += (
                dense_x[left] * dense_y[right]
            )
    convolution_moments = encode_measure(
        torch.arange(modulus),
        dense_convolution,
        None,
        moments,
        modulus,
        dtype=torch.complex128,
    )

    shift = 17
    shifted_dense = torch.roll(dense_x, shift)
    shifted_moments = encode_measure(
        torch.arange(modulus),
        shifted_dense,
        None,
        moments,
        modulus,
        dtype=torch.complex128,
    )
    difference_moments = encode_measure(
        torch.arange(modulus),
        shifted_dense - dense_x,
        None,
        moments,
        modulus,
        dtype=torch.complex128,
    )
    return {
        "dense_convolution_relative_error": relative_error(
            bind(measure_x, measure_y), convolution_moments
        ),
        "translation_relative_error": relative_error(
            translate(measure_x, shift, modulus), shifted_moments
        ),
        "finite_difference_relative_error": relative_error(
            finite_difference(measure_x, shift, modulus), difference_moments
        ),
    }


def derivative_checks() -> dict[str, float]:
    generator = torch.Generator(device="cpu").manual_seed(20260805)
    tokens, width, moments, modulus = 257, 32, 64, 1_133_927
    points = torch.randint(
        0,
        modulus,
        (tokens,),
        generator=generator,
        dtype=torch.int64,
    )
    weights = torch.randn(
        tokens,
        generator=generator,
        dtype=torch.float64,
        requires_grad=True,
    )
    values = torch.randn(
        tokens,
        width,
        generator=generator,
        dtype=torch.float64,
        requires_grad=True,
    )
    cell = PhaseMeasureMemory(
        PhaseMeasureConfig(modulus, moments, width, torch.complex128)
    )
    vectorized = cell(points, weights, values)
    streamed = cell.stream(points, weights, values)
    stream_error = relative_error(vectorized, streamed)

    theta = torch.tensor(1234.25, dtype=torch.float64, requires_grad=True)
    target = torch.randn(width, generator=generator, dtype=torch.complex128)

    def loss_fn(
        current_weights: torch.Tensor,
        current_values: torch.Tensor,
        translation: torch.Tensor,
    ) -> torch.Tensor:
        state = cell(points, current_weights, current_values)
        moved = translate(state, translation, modulus)
        output = query(moved, 7777.5, modulus)
        return ((output - target).abs() ** 2).mean()

    loss = loss_fn(weights, values, theta)
    gradients = torch.autograd.grad(
        loss,
        (weights, values, theta),
        create_graph=True,
    )
    direction_weights = torch.randn_like(weights)
    direction_values = torch.randn_like(values)
    direction_theta = torch.randn_like(theta)
    analytic_jvp = (
        (gradients[0] * direction_weights).sum()
        + (gradients[1] * direction_values).sum()
        + gradients[2] * direction_theta
    )
    step = 2e-5
    with torch.no_grad():
        plus = loss_fn(
            weights + step * direction_weights,
            values + step * direction_values,
            theta + step * direction_theta,
        )
        minus = loss_fn(
            weights - step * direction_weights,
            values - step * direction_values,
            theta - step * direction_theta,
        )
    finite_jvp = (plus - minus) / (2 * step)
    jvp_error = float(
        ((analytic_jvp - finite_jvp).abs() / finite_jvp.abs().clamp_min(1e-30)).detach()
    )

    hessian_vector = torch.autograd.grad(
        analytic_jvp,
        (weights, values, theta),
        retain_graph=False,
    )
    with torch.no_grad():
        weights_plus = (weights + step * direction_weights).requires_grad_(True)
        values_plus = (values + step * direction_values).requires_grad_(True)
        theta_plus = (theta + step * direction_theta).requires_grad_(True)
        weights_minus = (weights - step * direction_weights).requires_grad_(True)
        values_minus = (values - step * direction_values).requires_grad_(True)
        theta_minus = (theta - step * direction_theta).requires_grad_(True)
    gradient_plus = torch.autograd.grad(
        loss_fn(weights_plus, values_plus, theta_plus),
        (weights_plus, values_plus, theta_plus),
    )
    gradient_minus = torch.autograd.grad(
        loss_fn(weights_minus, values_minus, theta_minus),
        (weights_minus, values_minus, theta_minus),
    )
    finite_hessian_vector = tuple(
        (plus_value - minus_value) / (2 * step)
        for plus_value, minus_value in zip(
            gradient_plus,
            gradient_minus,
            strict=True,
        )
    )
    numerator = math.sqrt(
        sum(
            float((actual - expected).square().sum())
            for actual, expected in zip(
                hessian_vector,
                finite_hessian_vector,
                strict=True,
            )
        )
    )
    denominator = math.sqrt(
        sum(float(expected.square().sum()) for expected in finite_hessian_vector)
    )
    return {
        "stream_vectorized_relative_error": stream_error,
        "jvp_relative_error": jvp_error,
        "hvp_relative_error": numerator / max(denominator, 1e-30),
    }


def benchmark_rows() -> list[tuple[int, float, float, float]]:
    generator = torch.Generator(device="cpu").manual_seed(20260806)
    width, moments, modulus = 32, 64, 1_133_927
    rows: list[tuple[int, float, float, float]] = []
    for tokens in (128, 512, 2048, 8192):
        points = torch.randint(
            0,
            modulus,
            (tokens,),
            generator=generator,
            dtype=torch.int64,
        )
        weights = torch.randn(
            tokens,
            generator=generator,
            dtype=torch.float32,
            requires_grad=True,
        )
        values = torch.randn(
            tokens,
            width,
            generator=generator,
            dtype=torch.float32,
            requires_grad=True,
        )
        cell = PhaseMeasureMemory(
            PhaseMeasureConfig(modulus, moments, width, torch.complex64)
        )
        target = torch.randn(width, generator=generator, dtype=torch.complex64)

        forward_only = partial(
            _benchmark_loss,
            cell,
            points,
            weights,
            values,
            target,
            modulus,
        )
        forward_only()
        forward_seconds = median_time(forward_only, 9)
        backward_seconds = median_time(
            partial(_benchmark_backward, forward_only, weights, values),
            7,
        )
        direction_weights = torch.randn_like(weights)
        direction_values = torch.randn_like(values)
        hessian_seconds = median_time(
            partial(
                _benchmark_hvp,
                forward_only,
                weights,
                values,
                direction_weights,
                direction_values,
            ),
            5,
        )
        rows.append((tokens, forward_seconds, backward_seconds, hessian_seconds))
    return rows


def _assert_checks(checks: dict[str, float]) -> None:
    assert checks["dense_convolution_relative_error"] < 2e-12
    assert checks["translation_relative_error"] < 2e-12
    assert checks["finite_difference_relative_error"] < 2e-12
    assert checks["stream_vectorized_relative_error"] < 5e-14
    assert checks["jvp_relative_error"] < 2e-6
    assert checks["hvp_relative_error"] < 5e-5


def test_exact_phase_measure_algebra() -> None:
    with _torch_threads(1):
        checks = exact_algebra_checks()
    assert checks["dense_convolution_relative_error"] < 2e-12
    assert checks["translation_relative_error"] < 2e-12
    assert checks["finite_difference_relative_error"] < 2e-12


def test_phase_measure_streaming_jvp_and_hvp() -> None:
    with _torch_threads(1):
        checks = derivative_checks()
    assert checks["stream_vectorized_relative_error"] < 5e-14
    assert checks["jvp_relative_error"] < 2e-6
    assert checks["hvp_relative_error"] < 5e-5


def _benchmark_loss(
    cell: PhaseMeasureMemory,
    points: torch.Tensor,
    weights: torch.Tensor,
    values: torch.Tensor,
    target: torch.Tensor,
    modulus: int,
) -> torch.Tensor:
    state = cell(points, weights, values)
    output = query(state, 4000.0, modulus)
    return ((output - target).abs() ** 2).mean()


def _benchmark_backward(
    forward: Callable[[], torch.Tensor],
    weights: torch.Tensor,
    values: torch.Tensor,
) -> None:
    loss = forward()
    torch.autograd.grad(loss, (weights, values), create_graph=False)


def _benchmark_hvp(
    forward: Callable[[], torch.Tensor],
    weights: torch.Tensor,
    values: torch.Tensor,
    direction_weights: torch.Tensor,
    direction_values: torch.Tensor,
) -> None:
    loss = forward()
    gradients = torch.autograd.grad(
        loss,
        (weights, values),
        create_graph=True,
    )
    directional = (gradients[0] * direction_weights).sum() + (
        gradients[1] * direction_values
    ).sum()
    torch.autograd.grad(
        directional,
        (weights, values),
        create_graph=False,
    )


def _csv_bytes(header: Sequence[str], rows: Sequence[Sequence[object]]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(header)
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def _write_csv(
    output_root: Path,
    *,
    description: str,
    stamp: str,
    payload: bytes,
) -> Path:
    path = content_addressed_path(
        output_root,
        description=description,
        format_version=ARTIFACT_VERSION,
        stamp=stamp,
        payload=payload,
        suffix=".csv",
    )
    atomic_write(path, payload)
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root).resolve()
    with _torch_threads(1):
        checks = exact_algebra_checks() | derivative_checks()
        _assert_checks(checks)
        timings = benchmark_rows()
    stamp = timestamp_nyc()
    check_payload = _csv_bytes(
        ("metric", "value"),
        tuple(sorted(checks.items())),
    )
    timing_payload = _csv_bytes(
        (
            "tokens",
            "forward_seconds",
            "forward_backward_seconds",
            "forward_hvp_seconds",
        ),
        timings,
    )
    check_path = _write_csv(
        output_root,
        description="torch_phase_measure_checks",
        stamp=stamp,
        payload=check_payload,
    )
    timing_path = _write_csv(
        output_root,
        description="torch_phase_measure_timings",
        stamp=stamp,
        payload=timing_payload,
    )
    print(
        json.dumps(
            {
                "checks": str(check_path),
                "status": "passed",
                "timings": str(timing_path),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
