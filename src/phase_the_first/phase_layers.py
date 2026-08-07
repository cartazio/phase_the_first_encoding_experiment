"""Small shared neural layers used by phase-native architectures.

Author: Carter Schonwald
"""

from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor, nn

LEDGER_VALUES_PER_HEAD = 6


class TypedSwiGLU(nn.Module):
    """Euclidean computation whose target geometry is explicit at the edge."""

    def __init__(
        self,
        input_dimensions: int,
        hidden_dimensions: int,
        output_dimensions: int,
    ) -> None:
        super().__init__()
        self.gate_value = nn.Linear(input_dimensions, 2 * hidden_dimensions)
        self.output = nn.Linear(hidden_dimensions, output_dimensions, bias=False)

    def forward(self, features: Tensor) -> Tensor:
        gate, value = self.gate_value(features).chunk(2, dim=-1)
        return self.output(F.silu(gate) * value)
