from __future__ import annotations

import csv
import math
from pathlib import Path
import time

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

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)
torch.manual_seed(20260804)
torch.set_num_threads(5)


def relative_error(x: torch.Tensor, y: torch.Tensor) -> float:
    return float(((x - y).abs().norm() / y.abs().norm().clamp_min(1e-30)).detach())


def median_time(fn, repeats: int = 7) -> float:
    xs = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        xs.append(time.perf_counter() - t0)
    return sorted(xs)[len(xs) // 2]


# Exact algebra against dense circular convolution on a small cyclic group.
N_small = 105
K = N_small
S = 7
points_x = torch.randperm(N_small)[:S]
points_y = torch.randperm(N_small)[:S]
weights_x = torch.randn(S, dtype=torch.float64)
weights_y = torch.randn(S, dtype=torch.float64)
mx = encode_measure(points_x, weights_x, None, K, N_small, dtype=torch.complex128)
my = encode_measure(points_y, weights_y, None, K, N_small, dtype=torch.complex128)

x_dense = torch.zeros(N_small, dtype=torch.float64)
y_dense = torch.zeros(N_small, dtype=torch.float64)
x_dense[points_x] = weights_x
y_dense[points_y] = weights_y
conv_dense = torch.zeros(N_small, dtype=torch.float64)
for i in range(N_small):
    for j in range(N_small):
        conv_dense[(i + j) % N_small] += x_dense[i] * y_dense[j]
conv_moments = encode_measure(torch.arange(N_small), conv_dense, None, K, N_small, dtype=torch.complex128)
assert relative_error(bind(mx, my), conv_moments) < 2e-12

shift = 17
shifted_dense = torch.roll(x_dense, shift)
shifted_moments = encode_measure(torch.arange(N_small), shifted_dense, None, K, N_small, dtype=torch.complex128)
assert relative_error(translate(mx, shift, N_small), shifted_moments) < 2e-12

diff_dense = shifted_dense - x_dense
diff_moments = encode_measure(torch.arange(N_small), diff_dense, None, K, N_small, dtype=torch.complex128)
assert relative_error(finite_difference(mx, shift, N_small), diff_moments) < 2e-12

# Vectorized and streaming implementations agree.
T, D, K, N_large = 257, 32, 64, 1_133_927
points = torch.randint(0, N_large, (T,), dtype=torch.int64)
weights = torch.randn(T, dtype=torch.float64, requires_grad=True)
values = torch.randn(T, D, dtype=torch.float64, requires_grad=True)
cell = PhaseMeasureMemory(PhaseMeasureConfig(N_large, K, D, torch.complex128))
vectorized = cell(points, weights, values)
streamed = cell.stream(points, weights, values)
stream_error = relative_error(vectorized, streamed)
assert stream_error < 5e-14

# Gradient and HVP checks with a continuous semantic translation.
theta = torch.tensor(1234.25, dtype=torch.float64, requires_grad=True)
target = torch.randn(D, dtype=torch.complex128)

def loss_fn(w: torch.Tensor, v: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    state = cell(points, w, v)
    moved = translate(state, h, N_large)
    out = query(moved, 7777.5, N_large)
    return ((out - target).abs() ** 2).mean()

loss = loss_fn(weights, values, theta)
grads = torch.autograd.grad(loss, (weights, values, theta), create_graph=True)

# Directional derivative against centered finite difference.
dw = torch.randn_like(weights)
dv = torch.randn_like(values)
dh = torch.randn_like(theta)
analytic_jvp = (grads[0] * dw).sum() + (grads[1] * dv).sum() + grads[2] * dh
step = 2e-5
with torch.no_grad():
    plus = loss_fn(weights + step * dw, values + step * dv, theta + step * dh)
    minus = loss_fn(weights - step * dw, values - step * dv, theta - step * dh)
finite_jvp = (plus - minus) / (2 * step)
jvp_error = float(((analytic_jvp - finite_jvp).abs() / finite_jvp.abs().clamp_min(1e-30)).detach())
assert jvp_error < 2e-6

# HVP against finite difference of gradients.
hvp = torch.autograd.grad(analytic_jvp, (weights, values, theta), retain_graph=False)
with torch.no_grad():
    wp = (weights + step * dw).requires_grad_(True)
    vp = (values + step * dv).requires_grad_(True)
    hp = (theta + step * dh).requires_grad_(True)
    wm = (weights - step * dw).requires_grad_(True)
    vm = (values - step * dv).requires_grad_(True)
    hm = (theta - step * dh).requires_grad_(True)
gp = torch.autograd.grad(loss_fn(wp, vp, hp), (wp, vp, hp))
gm = torch.autograd.grad(loss_fn(wm, vm, hm), (wm, vm, hm))
fd_hvp = tuple((a - b) / (2 * step) for a, b in zip(gp, gm))
hvp_num = math.sqrt(sum(float((a - b).square().sum()) for a, b in zip(hvp, fd_hvp)))
hvp_den = math.sqrt(sum(float(b.square().sum()) for b in fd_hvp))
hvp_error = hvp_num / max(hvp_den, 1e-30)
assert hvp_error < 5e-5

# Timing forward, backward, and HVP across lengths.
rows = []
for T in (128, 512, 2048, 8192):
    points_t = torch.randint(0, N_large, (T,), dtype=torch.int64)
    w_t = torch.randn(T, dtype=torch.float32, requires_grad=True)
    v_t = torch.randn(T, D, dtype=torch.float32, requires_grad=True)
    cell_t = PhaseMeasureMemory(PhaseMeasureConfig(N_large, K, D, torch.complex64))
    target_t = torch.randn(D, dtype=torch.complex64)

    def forward_only():
        state = cell_t(points_t, w_t, v_t)
        out = query(state, 4000.0, N_large)
        return ((out - target_t).abs() ** 2).mean()

    forward_only()  # warmup
    fwd = median_time(lambda: forward_only(), 9)

    def forward_backward():
        loss_t = forward_only()
        torch.autograd.grad(loss_t, (w_t, v_t), create_graph=False)

    bwd = median_time(forward_backward, 7)

    direction_w = torch.randn_like(w_t)
    direction_v = torch.randn_like(v_t)

    def forward_hvp():
        loss_t = forward_only()
        g = torch.autograd.grad(loss_t, (w_t, v_t), create_graph=True)
        directional = (g[0] * direction_w).sum() + (g[1] * direction_v).sum()
        torch.autograd.grad(directional, (w_t, v_t), create_graph=False)

    hvp_t = median_time(forward_hvp, 5)
    rows.append((T, fwd, bwd, hvp_t))

with (OUT / "torch_phase_measure_timings.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["tokens", "forward_seconds", "forward_backward_seconds", "forward_hvp_seconds"])
    writer.writerows(rows)

with (OUT / "torch_phase_measure_checks.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["metric", "value"])
    writer.writerow(["dense_convolution_relative_error", relative_error(bind(mx, my), conv_moments)])
    writer.writerow(["translation_relative_error", relative_error(translate(mx, shift, N_small), shifted_moments)])
    writer.writerow(["finite_difference_relative_error", relative_error(finite_difference(mx, shift, N_small), diff_moments)])
    writer.writerow(["stream_vectorized_relative_error", stream_error])
    writer.writerow(["jvp_relative_error", jvp_error])
    writer.writerow(["hvp_relative_error", hvp_error])

print("phase-measure autograd checks PASS")
print("stream error", stream_error, "JVP", jvp_error, "HVP", hvp_error)
print(rows)
