"""Shared typed boundary for checkpointable byte language models."""

from __future__ import annotations

from abc import ABC, abstractmethod

from torch import Tensor, nn

from .geometry import DecoderLogits, ResidualLayout


class ByteLanguageModel(nn.Module, ABC):
    """Minimal model law required by the shared byte-LM trainer."""

    layout: ResidualLayout

    @abstractmethod
    def forward(self, tokens: Tensor, position: Tensor, document: Tensor) -> DecoderLogits:
        raise NotImplementedError

    @abstractmethod
    def retract_phase_parameters_(self) -> None:
        raise NotImplementedError
