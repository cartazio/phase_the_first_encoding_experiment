"""Small reproducer for an incorrect Inductor gradient.

Run from the repository root:

    uv run python experiments/compiler_reproducers/inductor_scalar_fusion_repro.py

With PyTorch 2.13.0+cu130 on an RTX 3060, the final ``assert_close`` fails: all
six gradient elements differ and the maximum relative difference is about 0.29.
"""

import torch
from torch import Tensor

WIDTH = 344


def model(x: Tensor, offset: Tensor, weight: Tensor) -> Tensor:
    parts = (x @ weight.T).chunk(3, -1)
    query, key, value = (part.view(2, 3, 1, WIDTH) + offset for part in parts)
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


def main() -> None:
    torch.manual_seed(0xC0FFEE)
    inputs = (
        torch.randn(2, 3, 1, device="cuda"),
        torch.randn(2, 3, 1, WIDTH, device="cuda"),
        torch.randn(3 * WIDTH, 1, device="cuda"),
    )
    cotangent = torch.randn_like(model(*inputs))
    eager_inputs = tuple(x.clone().requires_grad_() for x in inputs)
    compiled_inputs = tuple(x.clone().requires_grad_() for x in inputs)
    expected = torch.autograd.grad(model(*eager_inputs), eager_inputs, cotangent)[0]
    compiled = torch.compile(model, fullgraph=True)
    actual = torch.autograd.grad(
        compiled(*compiled_inputs), compiled_inputs, cotangent
    )[0]
    torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    main()
