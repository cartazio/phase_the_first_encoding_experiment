"""Recipe-driven recurrent layers for exact cyclic operator identification.

The benchmark fixes composition to addition in ``C_n`` and trains only the
arguments supplied to that fold.  Continuous arms expose several coordinate
systems used by trained phase models in this repository.  Exact-router arms
differentiate through mixtures of exact candidate actions and harden to one
candidate per input symbol for evaluation.

Author: Carter Schonwald
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Protocol, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class RecipeFamily(str, Enum):
    ANGLE = "angle"
    PAIRED_REAL = "paired_real"
    PROJECTIVE = "projective"
    FOURIER = "fourier"
    SOFT_EXACT = "soft_exact"
    RADIAL_EXACT = "radial_exact"
    PERIODIC_TANGENT = "periodic_tangent"
    SPLIT_PHASE_SCALAR = "split_phase_scalar"
    REAL_RECURRENT = "real_recurrent"


class PostStepOperation(str, Enum):
    NONE = "none"
    NEAREST_ROOT = "nearest_root"
    RADIAL_PROX = "radial_prox"


@dataclass(frozen=True)
class CyclicLayerRecipe:
    name: str
    family: RecipeFamily
    lattice_coefficient: float = 0.0
    entropy_coefficient: float = 0.0
    temperature: float = 1.0
    anneal_temperature: bool = False
    fourier_frequencies: tuple[int, ...] = (1, 2, 4, 8)
    shared_fourier_argument: bool = False
    hidden_width: int = 32
    post_step: PostStepOperation = PostStepOperation.NONE
    post_step_threshold: float = 0.0


DEFAULT_RECIPES: tuple[CyclicLayerRecipe, ...] = (
    CyclicLayerRecipe("angle_free", RecipeFamily.ANGLE),
    CyclicLayerRecipe(
        "angle_lattice_1e-3", RecipeFamily.ANGLE, lattice_coefficient=1.0e-3
    ),
    CyclicLayerRecipe(
        "angle_lattice_1e-2", RecipeFamily.ANGLE, lattice_coefficient=1.0e-2
    ),
    CyclicLayerRecipe(
        "angle_projected", RecipeFamily.ANGLE, post_step=PostStepOperation.NEAREST_ROOT
    ),
    CyclicLayerRecipe("paired_real_free", RecipeFamily.PAIRED_REAL),
    CyclicLayerRecipe(
        "paired_real_lattice", RecipeFamily.PAIRED_REAL, lattice_coefficient=1.0e-2
    ),
    CyclicLayerRecipe("projective_free", RecipeFamily.PROJECTIVE),
    CyclicLayerRecipe(
        "projective_lattice", RecipeFamily.PROJECTIVE, lattice_coefficient=1.0e-2
    ),
    CyclicLayerRecipe(
        "fourier_shared_argument",
        RecipeFamily.FOURIER,
        shared_fourier_argument=True,
    ),
    CyclicLayerRecipe("fourier_independent", RecipeFamily.FOURIER),
    CyclicLayerRecipe(
        "fourier_independent_lattice",
        RecipeFamily.FOURIER,
        lattice_coefficient=1.0e-2,
    ),
    CyclicLayerRecipe("soft_exact_t1", RecipeFamily.SOFT_EXACT),
    CyclicLayerRecipe(
        "soft_exact_annealed",
        RecipeFamily.SOFT_EXACT,
        temperature=2.0,
        anneal_temperature=True,
        entropy_coefficient=1.0e-3,
    ),
    CyclicLayerRecipe(
        "radial_exact_prox_1e-3",
        RecipeFamily.RADIAL_EXACT,
        post_step=PostStepOperation.RADIAL_PROX,
        post_step_threshold=1.0e-3,
    ),
    CyclicLayerRecipe(
        "radial_exact_prox_1e-2",
        RecipeFamily.RADIAL_EXACT,
        post_step=PostStepOperation.RADIAL_PROX,
        post_step_threshold=1.0e-2,
    ),
    CyclicLayerRecipe("periodic_tangent", RecipeFamily.PERIODIC_TANGENT),
    CyclicLayerRecipe("split_phase_scalar", RecipeFamily.SPLIT_PHASE_SCALAR),
    CyclicLayerRecipe("real_recurrent", RecipeFamily.REAL_RECURRENT),
)


@dataclass(frozen=True)
class CyclicTask:
    modulus: int
    vocabulary_size: int
    teacher_arguments: Tensor

    def __post_init__(self) -> None:
        if self.modulus < 3:
            raise ValueError("cyclic modulus must be at least three")
        if self.vocabulary_size < 2:
            raise ValueError("vocabulary must contain at least two operators")
        if self.teacher_arguments.shape != (self.vocabulary_size,):
            raise ValueError("teacher arguments must have one entry per token")
        if self.teacher_arguments.dtype != torch.int64:
            raise TypeError("teacher arguments must use int64 residues")
        if not bool(
            (
                (self.teacher_arguments >= 0) & (self.teacher_arguments < self.modulus)
            ).all()
        ):
            raise ValueError("teacher arguments must be canonical residues")

    def targets(self, tokens: Tensor) -> Tensor:
        if tokens.dtype != torch.int64:
            raise TypeError("tokens must use int64")
        return self.teacher_arguments[tokens].sum(dim=-1).remainder(self.modulus)


class CyclicLayerModel(nn.Module):
    """Shared result and intervention interface for every search recipe."""

    modulus: int
    vocabulary_size: int
    root_angles: Tensor

    def __init__(self, modulus: int, vocabulary_size: int) -> None:
        super().__init__()
        self.modulus = modulus
        self.vocabulary_size = vocabulary_size
        roots = math.tau * torch.arange(modulus, dtype=torch.float64) / modulus
        self.register_buffer("root_angles", roots)

    def forward(self, tokens: Tensor, *, hard: bool, progress: float = 1.0) -> Tensor:
        raise NotImplementedError

    def regularization(self, *, progress: float = 1.0) -> Tensor:
        parameter = next(self.parameters())
        return parameter.new_zeros(())

    def hard_arguments(self) -> Tensor | None:
        return None

    def post_step(self) -> None:
        return None

    def _circular_logits(self, phase: Tensor) -> Tensor:
        roots = self.root_angles.to(dtype=phase.dtype, device=phase.device)
        return 8.0 * torch.cos(phase[..., None] - roots)


def _nearest_root_indices(phase: Tensor, modulus: int) -> Tensor:
    return torch.round(phase * modulus / math.tau).to(torch.int64).remainder(modulus)


def _lattice_energy(phase: Tensor, modulus: int) -> Tensor:
    return (1.0 - torch.cos(modulus * phase)).mean()


class AngleFold(CyclicLayerModel):
    def __init__(
        self, recipe: CyclicLayerRecipe, modulus: int, vocabulary_size: int
    ) -> None:
        super().__init__(modulus, vocabulary_size)
        self.recipe = recipe
        self.arguments = nn.Parameter(torch.empty(vocabulary_size, dtype=torch.float64))
        nn.init.uniform_(self.arguments, -math.pi, math.pi)

    def forward(self, tokens: Tensor, *, hard: bool, progress: float = 1.0) -> Tensor:
        del progress
        if hard:
            arguments = (
                math.tau
                * _nearest_root_indices(self.arguments, self.modulus).to(
                    self.arguments.dtype
                )
                / self.modulus
            )
        else:
            arguments = self.arguments
        phase = arguments[tokens].sum(dim=-1)
        return self._circular_logits(phase)

    def regularization(self, *, progress: float = 1.0) -> Tensor:
        del progress
        return self.recipe.lattice_coefficient * _lattice_energy(
            self.arguments, self.modulus
        )

    def hard_arguments(self) -> Tensor:
        return _nearest_root_indices(self.arguments, self.modulus)

    @torch.no_grad()
    def post_step(self) -> None:
        if self.recipe.post_step is PostStepOperation.NEAREST_ROOT:
            roots = _nearest_root_indices(self.arguments, self.modulus)
            self.arguments.copy_(
                math.tau * roots.to(self.arguments.dtype) / self.modulus
            )


class PairedRealFold(CyclicLayerModel):
    def __init__(
        self, recipe: CyclicLayerRecipe, modulus: int, vocabulary_size: int
    ) -> None:
        super().__init__(modulus, vocabulary_size)
        self.recipe = recipe
        self.arguments = nn.Parameter(
            torch.empty(vocabulary_size, 2, dtype=torch.float64)
        )
        nn.init.normal_(self.arguments, std=0.5)

    def _phase(self) -> Tensor:
        return torch.atan2(self.arguments[:, 1], self.arguments[:, 0])

    def forward(self, tokens: Tensor, *, hard: bool, progress: float = 1.0) -> Tensor:
        del progress
        phase = self._phase()
        if hard:
            phase = (
                math.tau
                * _nearest_root_indices(phase, self.modulus).to(phase.dtype)
                / self.modulus
            )
        return self._circular_logits(phase[tokens].sum(dim=-1))

    def regularization(self, *, progress: float = 1.0) -> Tensor:
        del progress
        phase = self._phase()
        radius = cast(Tensor, torch.linalg.vector_norm(self.arguments, dim=-1))
        unit_penalty = (radius - 1.0).square().mean()
        return (
            1.0e-3 * unit_penalty
            + self.recipe.lattice_coefficient * _lattice_energy(phase, self.modulus)
        )

    def hard_arguments(self) -> Tensor:
        return _nearest_root_indices(self._phase(), self.modulus)


class ProjectiveFold(CyclicLayerModel):
    def __init__(
        self, recipe: CyclicLayerRecipe, modulus: int, vocabulary_size: int
    ) -> None:
        super().__init__(modulus, vocabulary_size)
        self.recipe = recipe
        self.half_arguments = nn.Parameter(
            torch.empty(vocabulary_size, dtype=torch.float64)
        )
        nn.init.uniform_(self.half_arguments, 0.0, math.pi)

    def forward(self, tokens: Tensor, *, hard: bool, progress: float = 1.0) -> Tensor:
        del progress
        if hard:
            indices = (
                torch.round(self.half_arguments * self.modulus / math.pi)
                .to(torch.int64)
                .remainder(self.modulus)
            )
            half_arguments = (
                math.pi * indices.to(self.half_arguments.dtype) / self.modulus
            )
        else:
            half_arguments = self.half_arguments
        doubled_phase = 2.0 * half_arguments[tokens].sum(dim=-1)
        return self._circular_logits(doubled_phase)

    def regularization(self, *, progress: float = 1.0) -> Tensor:
        del progress
        return (
            self.recipe.lattice_coefficient
            * (1.0 - torch.cos(2.0 * self.modulus * self.half_arguments)).mean()
        )

    def hard_arguments(self) -> Tensor:
        return (
            torch.round(self.half_arguments * self.modulus / math.pi)
            .to(torch.int64)
            .remainder(self.modulus)
        )


class FourierFold(CyclicLayerModel):
    frequencies: Tensor

    def __init__(
        self, recipe: CyclicLayerRecipe, modulus: int, vocabulary_size: int
    ) -> None:
        super().__init__(modulus, vocabulary_size)
        self.recipe = recipe
        frequencies = torch.tensor(recipe.fourier_frequencies, dtype=torch.int64)
        if bool((frequencies <= 0).any()) or bool((frequencies >= modulus).any()):
            raise ValueError("Fourier frequencies must lie in 1..modulus-1")
        self.register_buffer("frequencies", frequencies)
        width = 1 if recipe.shared_fourier_argument else len(recipe.fourier_frequencies)
        self.arguments = nn.Parameter(
            torch.empty(vocabulary_size, width, dtype=torch.float64)
        )
        nn.init.uniform_(self.arguments, -math.pi, math.pi)

    def _character_arguments(self) -> Tensor:
        if self.recipe.shared_fourier_argument:
            return self.arguments * self.frequencies.to(self.arguments.dtype)[None, :]
        return self.arguments

    def _decoded_argument(self) -> Tensor:
        phases = self._character_arguments()
        roots = self.root_angles.to(dtype=phases.dtype, device=phases.device)
        expected = roots[:, None] * self.frequencies.to(phases.dtype)[None, :]
        errors = 1.0 - torch.cos(phases[:, None, :] - expected[None, :, :])
        return errors.mean(dim=-1).argmin(dim=-1)

    def forward(self, tokens: Tensor, *, hard: bool, progress: float = 1.0) -> Tensor:
        del progress
        roots = self.root_angles.to(
            dtype=self.arguments.dtype, device=self.arguments.device
        )
        frequencies = self.frequencies.to(self.arguments.dtype)
        if hard:
            indices = self._decoded_argument()
            phases = roots[indices, None] * frequencies[None, :]
        else:
            phases = self._character_arguments()
        state = phases[tokens].sum(dim=-2)
        candidate = roots[:, None] * frequencies[None, :]
        return 8.0 * torch.cos(state[:, None, :] - candidate[None, :, :]).mean(dim=-1)

    def regularization(self, *, progress: float = 1.0) -> Tensor:
        del progress
        if self.recipe.lattice_coefficient == 0.0:
            return self.arguments.new_zeros(())
        phases = self._character_arguments()
        return self.recipe.lattice_coefficient * _lattice_energy(phases, self.modulus)

    def hard_arguments(self) -> Tensor:
        return self._decoded_argument()


class SoftExactFold(CyclicLayerModel):
    def __init__(
        self, recipe: CyclicLayerRecipe, modulus: int, vocabulary_size: int
    ) -> None:
        super().__init__(modulus, vocabulary_size)
        self.recipe = recipe
        self.router_logits = nn.Parameter(
            torch.zeros(vocabulary_size, modulus, dtype=torch.float64)
        )
        nn.init.normal_(self.router_logits, std=0.02)

    def _temperature(self, progress: float) -> float:
        if not self.recipe.anneal_temperature:
            return self.recipe.temperature
        return max(0.1, self.recipe.temperature * (1.0 - progress) + 0.1 * progress)

    def _probabilities(self, progress: float) -> Tensor:
        return F.softmax(self.router_logits / self._temperature(progress), dim=-1)

    def forward(self, tokens: Tensor, *, hard: bool, progress: float = 1.0) -> Tensor:
        if hard:
            arguments = self.router_logits.argmax(dim=-1)
            phase = (
                math.tau * arguments[tokens].to(self.router_logits.dtype) / self.modulus
            ).sum(dim=-1)
            return self._circular_logits(phase)
        probabilities = self._probabilities(progress)
        roots = self.root_angles.to(
            dtype=self.router_logits.dtype, device=self.router_logits.device
        )
        real = probabilities @ torch.cos(roots)
        imaginary = probabilities @ torch.sin(roots)
        arguments = torch.atan2(imaginary, real)
        return self._circular_logits(arguments[tokens].sum(dim=-1))

    def regularization(self, *, progress: float = 1.0) -> Tensor:
        probabilities = self._probabilities(progress)
        entropy = -(probabilities * probabilities.clamp_min(1.0e-30).log()).sum(dim=-1)
        return self.recipe.entropy_coefficient * entropy.mean()

    def hard_arguments(self) -> Tensor:
        return self.router_logits.argmax(dim=-1)


class RadialExactFold(CyclicLayerModel):
    def __init__(
        self, recipe: CyclicLayerRecipe, modulus: int, vocabulary_size: int
    ) -> None:
        super().__init__(modulus, vocabulary_size)
        self.recipe = recipe
        self.coefficients = nn.Parameter(
            torch.empty(vocabulary_size, modulus, 2, dtype=torch.float64)
        )
        nn.init.normal_(self.coefficients, std=0.02)

    def _probabilities(self) -> Tensor:
        radius = cast(Tensor, torch.linalg.vector_norm(self.coefficients, dim=-1))
        return F.softmax(radius / self.recipe.temperature, dim=-1)

    def forward(self, tokens: Tensor, *, hard: bool, progress: float = 1.0) -> Tensor:
        del progress
        if hard:
            arguments = self.hard_arguments()
            assert arguments is not None
            phase = (
                math.tau * arguments[tokens].to(self.coefficients.dtype) / self.modulus
            ).sum(dim=-1)
            return self._circular_logits(phase)
        probabilities = self._probabilities()
        roots = self.root_angles.to(
            dtype=self.coefficients.dtype, device=self.coefficients.device
        )
        argument_phase = torch.atan2(
            probabilities @ torch.sin(roots), probabilities @ torch.cos(roots)
        )
        return self._circular_logits(argument_phase[tokens].sum(dim=-1))

    def hard_arguments(self) -> Tensor:
        radius = cast(Tensor, torch.linalg.vector_norm(self.coefficients, dim=-1))
        return radius.argmax(dim=-1)

    @torch.no_grad()
    def post_step(self) -> None:
        if self.recipe.post_step is not PostStepOperation.RADIAL_PROX:
            return
        radius = cast(Tensor, torch.linalg.vector_norm(self.coefficients, dim=-1))
        denominator = radius.clamp_min(torch.finfo(radius.dtype).tiny)
        scale = (radius - self.recipe.post_step_threshold).clamp_min(0.0) / denominator
        self.coefficients.mul_(scale[..., None])


class PeriodicTangentFold(CyclicLayerModel):
    def __init__(
        self, recipe: CyclicLayerRecipe, modulus: int, vocabulary_size: int
    ) -> None:
        super().__init__(modulus, vocabulary_size)
        self.recipe = recipe
        self.embedding = nn.Embedding(
            vocabulary_size, recipe.hidden_width, dtype=torch.float64
        )
        self.update = nn.Sequential(
            nn.Linear(
                recipe.hidden_width + 2, recipe.hidden_width, dtype=torch.float64
            ),
            nn.SiLU(),
            nn.Linear(recipe.hidden_width, 1, dtype=torch.float64),
        )

    def forward(self, tokens: Tensor, *, hard: bool, progress: float = 1.0) -> Tensor:
        del hard, progress
        phase = torch.zeros(tokens.shape[0], dtype=torch.float64, device=tokens.device)
        for token in tokens.unbind(dim=1):
            features = torch.cat(
                (
                    torch.cos(phase)[:, None],
                    torch.sin(phase)[:, None],
                    self.embedding(token),
                ),
                dim=-1,
            )
            phase = phase + math.pi * torch.tanh(self.update(features).squeeze(-1))
        return self._circular_logits(phase)


class SplitPhaseScalarFold(CyclicLayerModel):
    def __init__(
        self, recipe: CyclicLayerRecipe, modulus: int, vocabulary_size: int
    ) -> None:
        super().__init__(modulus, vocabulary_size)
        self.recipe = recipe
        self.phase_arguments = nn.Parameter(
            torch.empty(vocabulary_size, dtype=torch.float64)
        )
        self.scalar_gate = nn.Parameter(
            torch.zeros(vocabulary_size, dtype=torch.float64)
        )
        nn.init.uniform_(self.phase_arguments, -math.pi, math.pi)

    def _effective_arguments(self) -> Tensor:
        return self.phase_arguments * (0.5 + torch.sigmoid(self.scalar_gate))

    def forward(self, tokens: Tensor, *, hard: bool, progress: float = 1.0) -> Tensor:
        del progress
        arguments = self._effective_arguments()
        if hard:
            indices = _nearest_root_indices(arguments, self.modulus)
            arguments = math.tau * indices.to(arguments.dtype) / self.modulus
        return self._circular_logits(arguments[tokens].sum(dim=-1))

    def hard_arguments(self) -> Tensor:
        return _nearest_root_indices(self._effective_arguments(), self.modulus)


class RealRecurrentFold(CyclicLayerModel):
    def __init__(
        self, recipe: CyclicLayerRecipe, modulus: int, vocabulary_size: int
    ) -> None:
        super().__init__(modulus, vocabulary_size)
        self.recipe = recipe
        self.embedding = nn.Embedding(
            vocabulary_size, recipe.hidden_width, dtype=torch.float64
        )
        self.cell = nn.GRUCell(
            recipe.hidden_width, recipe.hidden_width, dtype=torch.float64
        )
        self.readout = nn.Linear(recipe.hidden_width, modulus, dtype=torch.float64)

    def forward(self, tokens: Tensor, *, hard: bool, progress: float = 1.0) -> Tensor:
        del hard, progress
        state = torch.zeros(
            tokens.shape[0],
            self.recipe.hidden_width,
            dtype=torch.float64,
            device=tokens.device,
        )
        for token in tokens.unbind(dim=1):
            state = self.cell(self.embedding(token), state)
        return self.readout(state)


class ModelFactory(Protocol):
    def __call__(
        self, recipe: CyclicLayerRecipe, modulus: int, vocabulary_size: int
    ) -> CyclicLayerModel: ...


_FACTORIES: dict[RecipeFamily, ModelFactory] = {
    RecipeFamily.ANGLE: AngleFold,
    RecipeFamily.PAIRED_REAL: PairedRealFold,
    RecipeFamily.PROJECTIVE: ProjectiveFold,
    RecipeFamily.FOURIER: FourierFold,
    RecipeFamily.SOFT_EXACT: SoftExactFold,
    RecipeFamily.RADIAL_EXACT: RadialExactFold,
    RecipeFamily.PERIODIC_TANGENT: PeriodicTangentFold,
    RecipeFamily.SPLIT_PHASE_SCALAR: SplitPhaseScalarFold,
    RecipeFamily.REAL_RECURRENT: RealRecurrentFold,
}


def build_model(
    recipe: CyclicLayerRecipe, *, modulus: int, vocabulary_size: int
) -> CyclicLayerModel:
    factory = _FACTORIES.get(recipe.family)
    if factory is None:
        raise ValueError(f"unsupported recipe family: {recipe.family}")
    return factory(recipe, modulus, vocabulary_size)


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
