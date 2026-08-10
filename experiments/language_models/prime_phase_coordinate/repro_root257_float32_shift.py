"""Minimize a possible Torch float32 shifted-cosine corruption.

Author: Carter Schonwald
"""

from __future__ import annotations

import json
import math

import torch

WIDTH = 263
ANGLE = math.tau / 257.0


def errors(phases: torch.Tensor, angle: torch.Tensor | float) -> dict[str, float]:
    direct = torch.cos(phases - angle)
    angle_tensor = torch.as_tensor(angle, dtype=phases.dtype, device=phases.device)
    factored = torch.cos(phases) * torch.cos(angle_tensor) + torch.sin(
        phases
    ) * torch.sin(angle_tensor)
    return {
        "term_max_abs": float((direct - factored).detach().abs().max()),
        "sum_abs": float((direct.sum() - factored.sum()).detach().abs()),
    }


def broadcast_matrix_errors(phases: torch.Tensor) -> dict[str, float | str | bool]:
    angles = math.tau * torch.arange(1, 257, dtype=phases.dtype) / 257.0
    phases_before = phases.detach().clone()
    angles_before = angles.clone()
    shifted = phases[..., :, None] - angles[None, None, None, :]
    phases_after_subtract = phases.detach().clone()
    angles_after_subtract = angles.clone()
    shifted_before_cosine = shifted.detach().clone()
    direct_terms = torch.cos(shifted)
    shifted_after_cosine = shifted.detach().clone()
    broadcast_sums = direct_terms.sum(dim=-2)
    contiguous_last_axis_sums = direct_terms.transpose(-2, -1).contiguous().sum(dim=-1)
    numpy_sums = torch.from_numpy(direct_terms.detach().numpy().sum(axis=-2))
    scalar_sums = torch.stack(
        tuple(torch.cos(phases - angle).sum(dim=-1) for angle in angles), dim=-1
    )
    cosine_sum = torch.cos(phases).sum(dim=-1)
    sine_sum = torch.sin(phases).sum(dim=-1)
    factored_sums = cosine_sum[..., None] * torch.cos(angles) + sine_sum[
        ..., None
    ] * torch.sin(angles)
    return {
        "broadcast_vs_scalar_max_abs": float(
            (broadcast_sums - scalar_sums).detach().abs().max()
        ),
        "broadcast_vs_factored_max_abs": float(
            (broadcast_sums - factored_sums).detach().abs().max()
        ),
        "broadcast_vs_numpy_max_abs": float(
            (broadcast_sums.detach() - numpy_sums).abs().max()
        ),
        "contiguous_last_axis_vs_numpy_max_abs": float(
            (contiguous_last_axis_sums.detach() - numpy_sums).abs().max()
        ),
        "scalar_vs_factored_max_abs": float(
            (scalar_sums - factored_sums).detach().abs().max()
        ),
        "candidate_zero_terms_vs_scalar_max_abs": float(
            (direct_terms[..., 0] - torch.cos(phases - angles[0])).detach().abs().max()
        ),
        "ones_nonlast_sum_max_abs_error": float(
            (torch.ones_like(direct_terms).sum(dim=-2) - WIDTH).abs().max()
        ),
        "direct_terms_abs_max": float(direct_terms.detach().abs().max()),
        "broadcast_sums_abs_max": float(broadcast_sums.detach().abs().max()),
        "numpy_sums_abs_max": float(numpy_sums.abs().max()),
        "direct_terms_shape": str(tuple(direct_terms.shape)),
        "direct_terms_stride": str(tuple(direct_terms.stride())),
        "phases_mutation_after_subtract_max_abs": float(
            (phases_after_subtract - phases_before).abs().max()
        ),
        "phases_mutation_after_all_max_abs": float(
            (phases.detach() - phases_before).abs().max()
        ),
        "angles_mutation_after_subtract_max_abs": float(
            (angles_after_subtract - angles_before).abs().max()
        ),
        "angles_mutation_after_all_max_abs": float(
            (angles - angles_before).abs().max()
        ),
        "shifted_mutation_after_cosine_max_abs": float(
            (shifted_after_cosine - shifted_before_cosine).abs().max()
        ),
        "shifted_aliases_phases_storage": (
            shifted.untyped_storage().data_ptr() == phases.untyped_storage().data_ptr()
        ),
        "direct_aliases_shifted_storage": (
            direct_terms.untyped_storage().data_ptr()
            == shifted.untyped_storage().data_ptr()
        ),
    }


def main() -> None:
    index = torch.arange(WIDTH, dtype=torch.float64)
    base64 = math.tau * torch.remainder(73.0 * index + 19.0, 521.0) / 521.0 - math.pi
    records: dict[str, object] = {
        "torch": torch.__version__,
        "torch_git": torch.version.git_version,
        "angle": ANGLE,
    }
    root_angles = math.tau * torch.arange(1, 257, dtype=torch.float32) / 257.0
    root_before = root_angles.clone()
    root_cosine = torch.cos(root_angles)
    records["root_mutation_after_cos_max_abs"] = float(
        (root_angles - root_before).abs().max()
    )
    records["root_cosine_aliases_input_storage"] = (
        root_cosine.untyped_storage().data_ptr()
        == root_angles.untyped_storage().data_ptr()
    )
    root_after_cos = root_angles.clone()
    root_sine = torch.sin(root_angles)
    records["root_mutation_after_sin_max_abs"] = float(
        (root_angles - root_after_cos).abs().max()
    )
    records["root_sine_aliases_input_storage"] = (
        root_sine.untyped_storage().data_ptr()
        == root_angles.untyped_storage().data_ptr()
    )
    random64 = (
        math.tau
        * torch.rand(
            (2, 3, WIDTH),
            generator=torch.Generator().manual_seed(0x257),
            dtype=torch.float64,
        )
        - math.pi
    )
    sources = {
        "deterministic_1d": base64,
        "deterministic_3d": base64.expand(2, 3, -1).clone(),
        "random_3d": random64,
        "random32_native": (
            math.tau
            * torch.rand((2, 3, WIDTH), generator=torch.Generator().manual_seed(0x257))
            - math.pi
        ),
    }
    for source_name, source in sources.items():
        for dtype in (torch.float32, torch.float64):
            base = source.to(dtype=dtype)
            for requires_grad in (False, True):
                phases = base.clone().requires_grad_(requires_grad)
                prefix = f"{source_name}_{dtype}_{'grad' if requires_grad else 'plain'}"
                records[f"{prefix}_python_angle"] = errors(phases, ANGLE)
                records[f"{prefix}_tensor_angle"] = errors(
                    phases, torch.tensor(ANGLE, dtype=dtype)
                )
                records[f"{prefix}_expanded_angle"] = errors(
                    phases, torch.full_like(phases, ANGLE)
                )
                if source_name == "random32_native":
                    records[f"{prefix}_broadcast_matrix"] = broadcast_matrix_errors(
                        phases
                    )
    print(json.dumps(records, sort_keys=True))


if __name__ == "__main__":
    main()
