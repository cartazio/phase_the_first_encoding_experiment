# pyright: strict

"""Verify compiled unit-vector normalization and its CUDA device assertion.

Run ``--case valid`` in an ordinary process. Run ``--case zero`` only in a
disposable subprocess: the expected device assertion invalidates that CUDA
context.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
from typing import Literal, cast

import torch
from torch import Tensor

from phase_the_first.unit_complex_vector import UnitComplexVector

type ProbeCase = Literal["valid", "zero"]


def normalize_to_tensor(value: Tensor) -> Tensor:
    return UnitComplexVector.from_complex(value).value


def parse_args() -> ProbeCase:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=("valid", "zero"), required=True)
    raw = parser.parse_args()
    return cast(ProbeCase, raw.case)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    case = parse_args()
    compiled = torch.compile(normalize_to_tensor, fullgraph=True)
    value = torch.zeros(4, 8, dtype=torch.complex64, device="cuda")
    if case == "valid":
        value[:, 0] = torch.tensor(1.0, dtype=value.dtype, device=value.device)
    output = compiled(value)
    torch.cuda.synchronize()
    if case == "zero":
        raise AssertionError("zero input did not trigger a CUDA device assertion")
    norms = torch.sqrt(output.abs().square().sum(dim=-1))
    torch.testing.assert_close(norms, torch.ones_like(norms))
    print("compiled valid input preserved unit norm")


if __name__ == "__main__":
    main()
