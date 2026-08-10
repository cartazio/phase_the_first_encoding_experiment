"""Independent NumPy/Torch oracle for the root-257 resultant identity.

Author: Carter Schonwald
"""

from __future__ import annotations

import json
import math

import numpy as np
import torch

RESIDUAL_WIDTH = 263
ROOT_ORDER = 257


def deterministic_phases_numpy() -> np.ndarray:
    indices = np.arange(RESIDUAL_WIDTH, dtype=np.int64)
    residues = (73 * indices + 19) % 521
    return math.tau * residues.astype(np.float64) / 521.0 - math.pi


def main() -> None:
    phases = deterministic_phases_numpy()
    candidates = math.tau * np.arange(1, ROOT_ORDER, dtype=np.float64) / ROOT_ORDER
    explicit_numpy = np.cos(phases[:, None] - candidates[None, :]).sum(axis=0)
    cosine_sum_numpy = np.cos(phases).sum()
    sine_sum_numpy = np.sin(phases).sum()
    factored_numpy = cosine_sum_numpy * np.cos(candidates) + sine_sum_numpy * np.sin(
        candidates
    )
    numpy_error = float(np.max(np.abs(explicit_numpy - factored_numpy)))

    phases_torch = torch.from_numpy(phases)
    candidates_torch = torch.from_numpy(candidates)
    explicit_torch = torch.stack(
        [
            torch.cos(phases_torch - candidate).sum()
            for candidate in candidates_torch.unbind()
        ]
    )
    factored_torch = torch.cos(phases_torch).sum() * torch.cos(
        candidates_torch
    ) + torch.sin(phases_torch).sum() * torch.sin(candidates_torch)
    torch_error = float((explicit_torch - factored_torch).abs().max())
    cross_error = float(
        np.max(np.abs(explicit_numpy - explicit_torch.detach().numpy()))
    )
    record = {
        "numpy_explicit_vs_factored_max_abs": numpy_error,
        "torch_float64_explicit_vs_factored_max_abs": torch_error,
        "numpy_vs_torch_explicit_max_abs": cross_error,
        "residual_width": RESIDUAL_WIDTH,
        "root_order": ROOT_ORDER,
    }
    print(json.dumps(record, sort_keys=True))
    tolerance = 2.0e-12
    if max(numpy_error, torch_error, cross_error) > tolerance:
        raise AssertionError(record)


if __name__ == "__main__":
    main()
