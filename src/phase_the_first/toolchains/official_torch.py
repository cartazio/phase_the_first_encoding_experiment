"""Admission and semantic verification for the official PyTorch nightly.

Author: Carter Schonwald
"""

from __future__ import annotations

import torch
from packaging.specifiers import SpecifierSet
from packaging.version import InvalidVersion, Version
from torch import Tensor

TORCH_VERSION_SPECIFIER = ">=2.15.0.dev20260818,<2.16.0.dev0"
TORCH_NIGHTLY_INDEX_URL = "https://download.pytorch.org/whl/nightly/cu132"
INDUCTOR_FIX_COMMIT = "0ff4b33e3d38cb3d3671c9ac20bf9ef32e8bbe15"
FIRST_ADMITTED_NIGHTLY = "2.15.0.dev20260818"
_ADMITTED_TORCH_VERSIONS = SpecifierSet(
    TORCH_VERSION_SPECIFIER,
    prereleases=True,
)
_REGRESSION_WIDTH = 342
_CPU_INTRAOP_THREADS = 1


def validate_official_torch_version(version: str) -> Version:
    """Require the first fixed 2.15 nightly or a later 2.15-series build."""

    try:
        parsed = Version(version)
    except InvalidVersion as error:
        raise RuntimeError(f"Torch has an invalid version: {version!r}") from error
    if parsed not in _ADMITTED_TORCH_VERSIONS:
        raise RuntimeError(
            f"Torch {version!r} is outside required range {TORCH_VERSION_SPECIFIER!r}"
        )
    return parsed


def configure_official_torch_runtime() -> dict[str, object]:
    """Validate the official runtime and enter the experiment CPU-thread mode."""

    version = validate_official_torch_version(torch.__version__)
    git_commit = torch.version.git_version
    if len(git_commit) != 40:
        raise RuntimeError("Torch does not expose a full Git commit identity")
    cuda_version = torch.version.cuda
    if not isinstance(cuda_version, str) or not cuda_version:
        raise RuntimeError("Torch is not a CUDA build")
    if not torch.cuda.is_available():
        raise RuntimeError("official Torch nightly cannot access CUDA")
    torch.set_num_threads(_CPU_INTRAOP_THREADS)
    if torch.get_num_threads() != _CPU_INTRAOP_THREADS:
        raise RuntimeError("Torch failed to enter the required CPU thread mode")
    return {
        "version": str(version),
        "version_specifier": TORCH_VERSION_SPECIFIER,
        "git_commit": git_commit,
        "cuda_version": cuda_version,
        "device": torch.cuda.get_device_name(),
        "cpu_intraop_threads": torch.get_num_threads(),
        "inductor_fix_commit": INDUCTOR_FIX_COMMIT,
        "first_admitted_nightly": FIRST_ADMITTED_NIGHTLY,
        "nightly_index": TORCH_NIGHTLY_INDEX_URL,
    }


def _inductor_noncontiguous_reshape_model(
    x: Tensor,
    offset: Tensor,
    weight: Tensor,
) -> Tensor:
    query, key, value = (
        part.view(2, 3, 1, _REGRESSION_WIDTH) + offset
        for part in (x @ weight.T).chunk(3, -1)
    )
    query_sigmoid = torch.sigmoid(query).transpose(1, 2)
    query_tanh = torch.tanh(query).transpose(1, 2)
    key_sigmoid = torch.sigmoid(key).transpose(1, 2)
    key_tanh = torch.tanh(key).transpose(1, 2)
    scores = (
        query_sigmoid @ key_sigmoid.transpose(-2, -1)
        + query_tanh @ key_tanh.transpose(-2, -1)
        - query_sigmoid @ key_tanh.transpose(-2, -1)
    )
    return scores @ value.transpose(1, 2)


def verify_inductor_noncontiguous_reshape() -> dict[str, object]:
    """Compare eager and compiled gradients for upstream regression #192575."""

    torch.manual_seed(0xC0FFEE)
    inputs = (
        torch.randn(2, 3, 1, device="cuda"),
        torch.randn(2, 3, 1, _REGRESSION_WIDTH, device="cuda"),
        torch.randn(3 * _REGRESSION_WIDTH, 1, device="cuda"),
    )
    cotangent = torch.randn_like(_inductor_noncontiguous_reshape_model(*inputs))
    eager_inputs = tuple(value.clone().requires_grad_() for value in inputs)
    compiled_inputs = tuple(value.clone().requires_grad_() for value in inputs)
    expected = torch.autograd.grad(
        _inductor_noncontiguous_reshape_model(*eager_inputs),
        eager_inputs,
        cotangent,
    )
    compiled = torch.compile(_inductor_noncontiguous_reshape_model, fullgraph=True)
    actual = torch.autograd.grad(
        compiled(*compiled_inputs),
        compiled_inputs,
        cotangent,
    )
    maximum_absolute_error = 0.0
    for actual_gradient, expected_gradient in zip(actual, expected, strict=True):
        torch.testing.assert_close(
            actual_gradient,
            expected_gradient,
            atol=2.0e-3,
            rtol=1.0e-5,
        )
        maximum_absolute_error = max(
            maximum_absolute_error,
            float((actual_gradient - expected_gradient).abs().max().item()),
        )
    torch.cuda.synchronize()
    return {
        "regression": "pytorch/pytorch#192575",
        "width": _REGRESSION_WIDTH,
        "gradients_checked": len(actual),
        "maximum_absolute_error": maximum_absolute_error,
    }
