from __future__ import annotations

import json
from pathlib import Path

import torch

from phase_memory_cells import safe_unit


def complex_memory(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    state = torch.einsum("btd,btv->bdv", k.conj(), v.to(k.dtype))
    return torch.einsum("bd,bdv->bv", q, state)


def explicit_real_pair_memory(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    qr, qi = q.real, q.imag
    kr, ki = k.real, k.imag
    a = torch.einsum("btd,btv->bdv", kr, v)
    b = torch.einsum("btd,btv->bdv", ki, v)
    yr = torch.einsum("bd,bdv->bv", qr, a) + torch.einsum("bd,bdv->bv", qi, b)
    yi = torch.einsum("bd,bdv->bv", qi, a) - torch.einsum("bd,bdv->bv", qr, b)
    return torch.complex(yr, yi)


def main(out: Path) -> None:
    torch.manual_seed(991)
    b, t, d, vdim = 7, 13, 11, 5
    q = torch.randn(b, d, dtype=torch.complex64)
    k = torch.randn(b, t, d, dtype=torch.complex64)
    v = torch.randn(b, t, vdim)
    zc = complex_memory(q, k, v)
    zr = explicit_real_pair_memory(q, k, v)
    pair_error = (zc - zr).abs().max().item()

    # The equivalence is not only forward algebra. Compare reverse-mode
    # derivatives of the same real scalar objective with respect to every
    # input tensor.
    qc = q.detach().clone().requires_grad_(True)
    kc = k.detach().clone().requires_grad_(True)
    vc = v.detach().clone().requires_grad_(True)
    zc_grad = complex_memory(qc, kc, vc)
    lc = (zc_grad.real.square() + 0.7 * zc_grad.imag.square()).mean()
    gc = torch.autograd.grad(lc, (qc, kc, vc))

    qr = q.detach().clone().requires_grad_(True)
    kr = k.detach().clone().requires_grad_(True)
    vr = v.detach().clone().requires_grad_(True)
    zr_grad = explicit_real_pair_memory(qr, kr, vr)
    lr = (zr_grad.real.square() + 0.7 * zr_grad.imag.square()).mean()
    gr = torch.autograd.grad(lr, (qr, kr, vr))
    gradient_errors = [float((a - b).abs().max()) for a, b in zip(gc, gr)]

    qp = safe_unit(q)
    kp = safe_unit(k)
    base = complex_memory(qp, kp, v)
    qscale = torch.exp(torch.randn(b, d))
    kscale = torch.exp(torch.randn(b, t, d))
    scaled = complex_memory(safe_unit(q * qscale), safe_unit(k * kscale), v)
    scale_error = (base - scaled).abs().max().item()

    result = {
        "complex_vs_explicit_real_pair_max_abs_error": pair_error,
        "phase_positive_rescaling_invariance_max_abs_error": scale_error,
        "complex_vs_explicit_real_pair_query_grad_max_abs_error": gradient_errors[0],
        "complex_vs_explicit_real_pair_key_grad_max_abs_error": gradient_errors[1],
        "complex_vs_explicit_real_pair_value_grad_max_abs_error": gradient_errors[2],
        "real_scalar_state_complex": 2 * d * vdim,
        "real_scalar_state_explicit_pair": 2 * d * vdim,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True))
    print(json.dumps(result, indent=2, sort_keys=True))
    if pair_error > 2e-5 or scale_error > 2e-5 or max(gradient_errors) > 2e-5:
        raise SystemExit("equivalence audit failed")


if __name__ == "__main__":
    main(Path("results/phase_memory/equivalence_audit.json"))
