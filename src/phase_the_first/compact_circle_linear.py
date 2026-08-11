"""Real operators whose learned coefficients are stored on circles.

The learned point is a product of circles. A fixed finite scale observes each
angle as one bounded real coefficient::

    W[o, i] = A_w * sin(theta[o, i])
    b[o]    = A_b * sin(beta[o])

The carried state and emitted logits may remain ordinary real tensors. The
module family covers dense affine maps, embedding tables, and affine RMSNorm
scales so a conventional transformer can be compactified without changing its
initial effective function or stored scalar count.

Retraction is evaluated in at least float32 before copying back. This matters:
parameter-dtype BF16 wrapping can inject branch-rounding motion much larger than
an optimizer step.

Author: Carter Schonwald + OpenAI GPT-5.6 Pro research helper
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .parameter_geometry import PhaseAngleParameterModule


def wrap_angles(angles: Tensor) -> Tensor:
    """Return the principal representative in ``[-pi, pi)`` using >=FP32 math."""
    working = angles if angles.dtype == torch.float64 else angles.float()
    wrapped = torch.remainder(working + math.pi, math.tau) - math.pi
    return wrapped.to(dtype=angles.dtype)


def quantize_angles(angles: Tensor, *, bits: int) -> Tensor:
    """Round circle coordinates to the nearest point of a uniform modular grid.

    ``bits`` names ``2**bits`` equally spaced roots. The result is wrapped to
    the same principal representative as :func:`wrap_angles`.
    """
    if bits < 1 or bits > 30:
        raise ValueError(f"phase-grid bits must be in [1, 30], got {bits}")
    levels = 1 << bits
    step = math.tau / levels
    working = angles if angles.dtype == torch.float64 else angles.float()
    principal = torch.remainder(working + math.pi, math.tau) - math.pi
    raw_indices = torch.round(principal / step).to(dtype=torch.int64)
    half_levels = levels // 2
    signed_indices = torch.remainder(raw_indices + half_levels, levels) - half_levels
    quantized = signed_indices.to(dtype=working.dtype) * step
    return quantized.to(dtype=angles.dtype)


def _angles_from_effective(
    values: Tensor,
    *,
    bound: float,
    interior_margin: float,
    description: str,
) -> Tensor:
    if not math.isfinite(bound) or bound <= 0.0:
        raise ValueError(f"{description} bound must be finite and positive")
    if not values.is_floating_point():
        raise TypeError(f"{description} values must be floating point")
    epsilon = torch.finfo(values.dtype).eps
    limit = 1.0 - interior_margin * epsilon
    ratio = values.detach() / bound
    if bool(torch.any(~torch.isfinite(ratio))):
        raise ValueError(f"cannot lift nonfinite {description}")
    if bool(torch.any(ratio.abs() > limit)):
        maximum = float(ratio.abs().max())
        raise ValueError(
            f"effective {description} is not safely inside the compact sine image: "
            f"max |value/A|={maximum:.8g}, required <= {limit:.8g}"
        )
    return torch.asin(ratio)


class CompactSineLinear(PhaseAngleParameterModule):
    """Real affine map with every trainable scalar stored on a circle."""

    weight_angles: nn.Parameter
    bias_angles: nn.Parameter | None
    _weight_bound: Tensor
    _bias_bound: Tensor | None

    def __init__(
        self,
        weight_angles: Tensor,
        bias_angles: Tensor | None,
        *,
        weight_bound: float,
        bias_bound: float | None,
    ) -> None:
        super().__init__()
        if weight_angles.ndim != 2 or min(weight_angles.shape) < 1:
            raise ValueError("weight angles must be a nonempty rank-two tensor")
        if not math.isfinite(weight_bound) or weight_bound <= 0.0:
            raise ValueError("weight bound must be finite and positive")
        if bias_angles is not None:
            if bias_angles.shape != (weight_angles.shape[0],):
                raise ValueError("bias angles must match the output extent")
            if (
                bias_bound is None
                or not math.isfinite(bias_bound)
                or bias_bound <= 0.0
            ):
                raise ValueError("a compact bias needs a finite positive bound")
        elif bias_bound is not None:
            raise ValueError("bias bound supplied without bias coordinates")

        self.in_features = int(weight_angles.shape[1])
        self.out_features = int(weight_angles.shape[0])
        self.weight_angles = nn.Parameter(weight_angles)
        if bias_angles is None:
            self.register_parameter("bias_angles", None)
        else:
            self.bias_angles = nn.Parameter(bias_angles)
        self.register_buffer(
            "_weight_bound",
            torch.tensor(
                weight_bound,
                dtype=weight_angles.dtype,
                device=weight_angles.device,
            ),
        )
        if bias_bound is None:
            self.register_buffer("_bias_bound", None)
        else:
            self.register_buffer(
                "_bias_bound",
                torch.tensor(
                    bias_bound,
                    dtype=weight_angles.dtype,
                    device=weight_angles.device,
                ),
            )

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        weight_bound: float = 1.0,
        bias_bound: float = 1.0,
        interior_margin: float = 16.0,
    ) -> CompactSineLinear:
        """Lift one effective affine map into circle coordinates.

        ``interior_margin`` is measured in ulps of the source dtype. A value at
        or too near the observation extremum is rejected instead of silently
        clamped because the circle observation Jacobian vanishes there.
        """
        weight_angles = _angles_from_effective(
            linear.weight,
            bound=weight_bound,
            interior_margin=interior_margin,
            description="linear weight",
        )
        linear_bias = linear.bias
        if linear_bias is None:
            bias_angles = None
            declared_bias_bound = None
        else:
            bias_angles = _angles_from_effective(
                linear_bias,
                bound=bias_bound,
                interior_margin=interior_margin,
                description="linear bias",
            )
            declared_bias_bound = bias_bound
        return cls(
            weight_angles,
            bias_angles,
            weight_bound=weight_bound,
            bias_bound=declared_bias_bound,
        )

    @property
    def weight_bound(self) -> float:
        return float(self._weight_bound)

    @property
    def bias_bound(self) -> float | None:
        return None if self._bias_bound is None else float(self._bias_bound)

    @property
    def effective_weight(self) -> Tensor:
        return self._weight_bound * torch.sin(self.weight_angles)

    @property
    def effective_bias(self) -> Tensor | None:
        if self.bias_angles is None:
            return None
        assert self._bias_bound is not None
        return self._bias_bound * torch.sin(self.bias_angles)

    def forward(self, features: Tensor) -> Tensor:
        return F.linear(features, self.effective_weight, self.effective_bias)

    def compact_parameters(self) -> tuple[nn.Parameter, ...]:
        if self.bias_angles is None:
            return (self.weight_angles,)
        return (self.weight_angles, self.bias_angles)

    @torch.no_grad()
    def retract_parameters_(self) -> None:
        self.weight_angles.copy_(wrap_angles(self.weight_angles))
        if self.bias_angles is not None:
            self.bias_angles.copy_(wrap_angles(self.bias_angles))

    @torch.no_grad()
    def quantize_parameters_(self, *, bits: int) -> None:
        self.weight_angles.copy_(quantize_angles(self.weight_angles, bits=bits))
        if self.bias_angles is not None:
            self.bias_angles.copy_(quantize_angles(self.bias_angles, bits=bits))

    def realized_step_families(self) -> tuple[tuple[nn.Parameter, float], ...]:
        """Return angle tensors and fixed observation derivative scales."""
        families: list[tuple[nn.Parameter, float]] = [
            (self.weight_angles, self.weight_bound)
        ]
        if self.bias_angles is not None:
            assert self.bias_bound is not None
            families.append((self.bias_angles, self.bias_bound))
        return tuple(families)


class CompactSineEmbedding(PhaseAngleParameterModule):
    """Embedding table with every stored entry represented by one circle angle."""

    weight_angles: nn.Parameter
    _weight_bound: Tensor

    def __init__(
        self,
        weight_angles: Tensor,
        *,
        weight_bound: float,
        padding_idx: int | None,
        scale_grad_by_freq: bool,
        sparse: bool,
    ) -> None:
        super().__init__()
        if weight_angles.ndim != 2 or min(weight_angles.shape) < 1:
            raise ValueError("embedding angles must be a nonempty rank-two tensor")
        if not math.isfinite(weight_bound) or weight_bound <= 0.0:
            raise ValueError("embedding bound must be finite and positive")
        self.num_embeddings = int(weight_angles.shape[0])
        self.embedding_dim = int(weight_angles.shape[1])
        self.padding_idx = padding_idx
        self.scale_grad_by_freq = scale_grad_by_freq
        self.sparse = sparse
        self.weight_angles = nn.Parameter(weight_angles)
        self.register_buffer(
            "_weight_bound",
            torch.tensor(
                weight_bound,
                dtype=weight_angles.dtype,
                device=weight_angles.device,
            ),
        )

    @classmethod
    def from_embedding(
        cls,
        embedding: nn.Embedding,
        *,
        weight_bound: float = 1.0,
        interior_margin: float = 16.0,
    ) -> CompactSineEmbedding:
        if embedding.max_norm is not None:
            raise ValueError(
                "cannot exactly compactify nn.Embedding(max_norm=...): its forward "
                "mutates the effective table"
            )
        angles = _angles_from_effective(
            embedding.weight,
            bound=weight_bound,
            interior_margin=interior_margin,
            description="embedding weight",
        )
        return cls(
            angles,
            weight_bound=weight_bound,
            padding_idx=embedding.padding_idx,
            scale_grad_by_freq=embedding.scale_grad_by_freq,
            sparse=embedding.sparse,
        )

    @property
    def weight_bound(self) -> float:
        return float(self._weight_bound)

    @property
    def effective_weight(self) -> Tensor:
        return self._weight_bound * torch.sin(self.weight_angles)

    def forward(self, tokens: Tensor) -> Tensor:
        return F.embedding(
            tokens,
            self.effective_weight,
            padding_idx=self.padding_idx,
            scale_grad_by_freq=self.scale_grad_by_freq,
            sparse=self.sparse,
        )

    def compact_parameters(self) -> tuple[nn.Parameter, ...]:
        return (self.weight_angles,)

    @torch.no_grad()
    def retract_parameters_(self) -> None:
        self.weight_angles.copy_(wrap_angles(self.weight_angles))

    @torch.no_grad()
    def quantize_parameters_(self, *, bits: int) -> None:
        self.weight_angles.copy_(quantize_angles(self.weight_angles, bits=bits))

    def realized_step_families(self) -> tuple[tuple[nn.Parameter, float], ...]:
        return ((self.weight_angles, self.weight_bound),)


class CompactSineRMSNorm(PhaseAngleParameterModule):
    """Affine RMSNorm whose learned scale vector is circle-valued."""

    weight_angles: nn.Parameter
    _weight_bound: Tensor

    def __init__(
        self,
        weight_angles: Tensor,
        *,
        weight_bound: float,
        eps: float | None,
    ) -> None:
        super().__init__()
        if weight_angles.ndim < 1 or min(weight_angles.shape) < 1:
            raise ValueError("RMSNorm angles must have a nonempty normalized shape")
        if not math.isfinite(weight_bound) or weight_bound <= 0.0:
            raise ValueError("RMSNorm bound must be finite and positive")
        self.normalized_shape = tuple(int(extent) for extent in weight_angles.shape)
        self.eps = eps
        self.weight_angles = nn.Parameter(weight_angles)
        self.register_buffer(
            "_weight_bound",
            torch.tensor(
                weight_bound,
                dtype=weight_angles.dtype,
                device=weight_angles.device,
            ),
        )

    @classmethod
    def from_rms_norm(
        cls,
        norm: nn.RMSNorm,
        *,
        weight_bound: float = 2.0,
        interior_margin: float = 16.0,
    ) -> CompactSineRMSNorm:
        if norm.weight is None:
            raise ValueError("non-affine RMSNorm has no learned scalar to compactify")
        angles = _angles_from_effective(
            norm.weight,
            bound=weight_bound,
            interior_margin=interior_margin,
            description="RMSNorm weight",
        )
        return cls(angles, weight_bound=weight_bound, eps=norm.eps)

    @property
    def weight_bound(self) -> float:
        return float(self._weight_bound)

    @property
    def effective_weight(self) -> Tensor:
        return self._weight_bound * torch.sin(self.weight_angles)

    def forward(self, features: Tensor) -> Tensor:
        return F.rms_norm(
            features,
            self.normalized_shape,
            self.effective_weight,
            self.eps,
        )

    def compact_parameters(self) -> tuple[nn.Parameter, ...]:
        return (self.weight_angles,)

    @torch.no_grad()
    def retract_parameters_(self) -> None:
        self.weight_angles.copy_(wrap_angles(self.weight_angles))

    @torch.no_grad()
    def quantize_parameters_(self, *, bits: int) -> None:
        self.weight_angles.copy_(quantize_angles(self.weight_angles, bits=bits))

    def realized_step_families(self) -> tuple[tuple[nn.Parameter, float], ...]:
        return ((self.weight_angles, self.weight_bound),)


CompactSineModule = CompactSineLinear | CompactSineEmbedding | CompactSineRMSNorm


@dataclass(frozen=True)
class CompactificationReport:
    replaced_linear_maps: int
    trainable_scalars_before: int
    trainable_scalars_after: int
    maximum_effective_discrepancy: float
    replaced_embeddings: int = 0
    replaced_rms_norms: int = 0


def _maximum_difference(left: Tensor, right: Tensor) -> float:
    return float((left.detach() - right.detach()).abs().max())


SupportBoundPolicy = Callable[[str, str], float | None]
"""Optional per-family support override for the compact lift.

Called with the qualified module path and the family role, one of
``linear_weight``, ``linear_bias``, ``embedding_weight``, or
``rms_norm_weight``. Returning ``None`` keeps the caller's default bound.
Support amplitudes are an allocation surface, not a constant of nature.
"""


def replace_linear_maps_with_compact_sine_(
    module: nn.Module,
    *,
    weight_bound: float = 1.0,
    bias_bound: float = 1.0,
    bound_policy: SupportBoundPolicy | None = None,
) -> CompactificationReport:
    """Recursively replace ordinary linear maps while preserving their operators."""
    before = sum(
        parameter.numel() for parameter in module.parameters() if parameter.requires_grad
    )
    discrepancies: list[float] = []
    replaced = 0

    def resolve(path: str, role: str, default: float) -> float:
        if bound_policy is None:
            return default
        override = bound_policy(path, role)
        return default if override is None else override

    def visit(parent: nn.Module, parent_path: str) -> None:
        nonlocal replaced
        for name, child in tuple(parent.named_children()):
            path = f"{parent_path}.{name}" if parent_path else name
            if isinstance(child, nn.Linear):
                compact = CompactSineLinear.from_linear(
                    child,
                    weight_bound=resolve(path, "linear_weight", weight_bound),
                    bias_bound=resolve(path, "linear_bias", bias_bound),
                )
                discrepancies.append(
                    _maximum_difference(compact.effective_weight, child.weight)
                )
                if child.bias is not None:
                    compact_bias = compact.effective_bias
                    assert compact_bias is not None
                    discrepancies.append(_maximum_difference(compact_bias, child.bias))
                setattr(parent, name, compact)
                replaced += 1
            else:
                visit(child, path)

    visit(module, "")
    after = sum(
        parameter.numel() for parameter in module.parameters() if parameter.requires_grad
    )
    return CompactificationReport(
        replaced_linear_maps=replaced,
        trainable_scalars_before=before,
        trainable_scalars_after=after,
        maximum_effective_discrepancy=max(discrepancies, default=0.0),
    )


def replace_supported_parameter_modules_with_compact_sine_(
    module: nn.Module,
    *,
    linear_weight_bound: float = 1.0,
    linear_bias_bound: float = 1.0,
    embedding_weight_bound: float = 1.0,
    rms_norm_weight_bound: float = 2.0,
    bound_policy: SupportBoundPolicy | None = None,
) -> CompactificationReport:
    """Compactify Linear, Embedding, and affine RMSNorm modules exactly.

    This is the conventional-transformer bridge. It preserves effective
    operators at the lift point, leaves no Euclidean trainable scalar in a model
    composed from these module families, and does not change stored scalar count.
    """
    before = sum(
        parameter.numel() for parameter in module.parameters() if parameter.requires_grad
    )
    discrepancies: list[float] = []
    replaced_linear = 0
    replaced_embedding = 0
    replaced_norm = 0

    def resolve(path: str, role: str, default: float) -> float:
        if bound_policy is None:
            return default
        override = bound_policy(path, role)
        return default if override is None else override

    def visit(parent: nn.Module, parent_path: str) -> None:
        nonlocal replaced_linear, replaced_embedding, replaced_norm
        for name, child in tuple(parent.named_children()):
            path = f"{parent_path}.{name}" if parent_path else name
            compact: CompactSineModule | None = None
            if isinstance(child, nn.Linear):
                compact = CompactSineLinear.from_linear(
                    child,
                    weight_bound=resolve(path, "linear_weight", linear_weight_bound),
                    bias_bound=resolve(path, "linear_bias", linear_bias_bound),
                )
                discrepancies.append(
                    _maximum_difference(compact.effective_weight, child.weight)
                )
                if child.bias is not None:
                    compact_bias = compact.effective_bias
                    assert compact_bias is not None
                    discrepancies.append(_maximum_difference(compact_bias, child.bias))
                replaced_linear += 1
            elif isinstance(child, nn.Embedding):
                compact = CompactSineEmbedding.from_embedding(
                    child,
                    weight_bound=resolve(
                        path, "embedding_weight", embedding_weight_bound
                    ),
                )
                discrepancies.append(
                    _maximum_difference(compact.effective_weight, child.weight)
                )
                replaced_embedding += 1
            elif isinstance(child, nn.RMSNorm) and child.weight is not None:
                compact = CompactSineRMSNorm.from_rms_norm(
                    child,
                    weight_bound=resolve(
                        path, "rms_norm_weight", rms_norm_weight_bound
                    ),
                )
                discrepancies.append(
                    _maximum_difference(compact.effective_weight, child.weight)
                )
                replaced_norm += 1

            if compact is None:
                visit(child, path)
            else:
                setattr(parent, name, compact)

    visit(module, "")
    after = sum(
        parameter.numel() for parameter in module.parameters() if parameter.requires_grad
    )
    return CompactificationReport(
        replaced_linear_maps=replaced_linear,
        replaced_embeddings=replaced_embedding,
        replaced_rms_norms=replaced_norm,
        trainable_scalars_before=before,
        trainable_scalars_after=after,
        maximum_effective_discrepancy=max(discrepancies, default=0.0),
    )


def compact_sine_modules(module: nn.Module) -> Iterator[CompactSineModule]:
    for child in module.modules():
        if isinstance(
            child,
            (CompactSineLinear, CompactSineEmbedding, CompactSineRMSNorm),
        ):
            yield child


def compact_angle_parameters(module: nn.Module) -> tuple[nn.Parameter, ...]:
    """Return every declared circle parameter exactly once."""
    seen: set[int] = set()
    result: list[nn.Parameter] = []
    for child in module.modules():
        declared = getattr(child, "compact_parameters", None)
        if not callable(declared):
            continue
        parameters = declared()
        if not isinstance(parameters, Iterable):
            raise TypeError("compact_parameters() must return an iterable")
        for parameter in parameters:
            if id(parameter) in seen:
                continue
            seen.add(id(parameter))
            result.append(parameter)
    return tuple(result)


def assert_all_trainable_parameters_are_compact(module: nn.Module) -> None:
    owned = {id(parameter) for parameter in compact_angle_parameters(module)}
    loose = [
        name
        for name, parameter in module.named_parameters()
        if parameter.requires_grad and id(parameter) not in owned
    ]
    if loose:
        raise AssertionError(
            f"trainable parameters outside declared compact domains: {loose}"
        )


@torch.no_grad()
def retract_compact_parameters_(module: nn.Module) -> None:
    for child in module.modules():
        retract = getattr(child, "retract_parameters_", None)
        if callable(retract):
            retract()


@torch.no_grad()
def quantize_compact_parameters_(module: nn.Module, *, bits: int) -> None:
    """Snap every declared angle tensor to one common roots-of-unity grid."""
    for parameter in compact_angle_parameters(module):
        parameter.copy_(quantize_angles(parameter, bits=bits))
