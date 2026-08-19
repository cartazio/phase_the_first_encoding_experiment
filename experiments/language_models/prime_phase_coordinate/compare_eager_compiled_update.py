"""Compare one eager and compiled accumulated optimizer update exactly.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from phase_the_first.geometry import Phase
from phase_the_first.phase_scalar_hybrid import optimizer_parameter_groups
from phase_the_first.prime_phase_language_model import (
    PrimePhaseByteInput,
    PrimePhaseByteOutput,
    PrimePhaseLanguageModel,
    PrimePhaseProjectiveReadoutInitialization,
    PrimePhaseRoot257ScaleParameterization,
)
from phase_the_first.semantic_coordinates import (
    LayerSequencePosition,
    TokenInputFacts,
    class_run_kind_phase,
    context_position_phase,
    sentence_in_paragraph_phase,
    word_in_sentence_phase,
)

LOGICAL_BATCH = 41
PHYSICAL_CAP = 10
SEQUENCE_LENGTH = 257


class Objective(nn.Module):
    def __init__(self, model: PrimePhaseLanguageModel, maximum_blocks: int) -> None:
        super().__init__()
        self.model = model
        self.maximum_blocks = maximum_blocks

    def forward(
        self,
        tokens: Tensor,
        targets: Tensor,
        facts: TokenInputFacts,
        context: LayerSequencePosition,
    ) -> Tensor:
        phase = self.model.embed(tokens, facts)
        for block_index, block in enumerate(self.model.blocks):
            if block_index >= self.maximum_blocks:
                break
            phase = block(phase, context)
        prediction = self.model.output(phase)
        return F.cross_entropy(prediction.byte.values.flatten(0, 1), targets.flatten())


class BlockwiseInductorObjective(Objective):
    """Compile each phase block independently while leaving embedding/readout eager."""

    def __init__(self, model: PrimePhaseLanguageModel, maximum_blocks: int) -> None:
        super().__init__(model, maximum_blocks)
        self.compiled_blocks: list[Callable[[Phase, LayerSequencePosition], Phase]] = [
            torch.compile(
                block,
                backend="inductor",
                fullgraph=True,
                dynamic=False,
            )
            for block in model.blocks[:maximum_blocks]
        ]

    def forward(
        self,
        tokens: Tensor,
        targets: Tensor,
        facts: TokenInputFacts,
        context: LayerSequencePosition,
    ) -> Tensor:
        phase = self.model.embed(tokens, facts)
        for block in self.compiled_blocks:
            phase = block(phase, context)
        prediction = self.model.output(phase)
        return F.cross_entropy(prediction.byte.values.flatten(0, 1), targets.flatten())


@dataclass(frozen=True)
class Treatment:
    losses: tuple[float, ...]
    model: PrimePhaseLanguageModel


def chunks() -> tuple[tuple[int, int], ...]:
    return tuple(
        (start, min(start + PHYSICAL_CAP, LOGICAL_BATCH))
        for start in range(0, LOGICAL_BATCH, PHYSICAL_CAP)
    )


def tensor_distance(left: list[Tensor], right: list[Tensor]) -> dict[str, float]:
    absolute_maxima: list[Tensor] = []
    difference_square_sum = torch.zeros((), device=left[0].device)
    reference_square_sum = torch.zeros((), device=left[0].device)
    dot_product = torch.zeros((), device=left[0].device)
    right_square_sum = torch.zeros((), device=left[0].device)
    for left_value, right_value in zip(left, right, strict=True):
        difference = left_value.float() - right_value.float()
        absolute_maxima.append(difference.abs().max())
        difference_square_sum += difference.square().sum()
        reference_square_sum += left_value.float().square().sum()
        right_square_sum += right_value.float().square().sum()
        dot_product += (left_value.float() * right_value.float()).sum()
    relative_l2 = torch.sqrt(
        difference_square_sum / reference_square_sum.clamp_min(1.0e-30)
    )
    cosine = dot_product / torch.sqrt(
        (reference_square_sum * right_square_sum).clamp_min(1.0e-30)
    )
    return {
        "cosine": cosine.item(),
        "maximum_absolute": torch.stack(absolute_maxima).max().item(),
        "relative_l2": relative_l2.item(),
    }


def named_gradient_diagnostics(
    eager_model: PrimePhaseLanguageModel,
    compiled_model: PrimePhaseLanguageModel,
) -> list[dict[str, float | str]]:
    diagnostics: list[dict[str, float | str]] = []
    for (eager_name, eager_parameter), (compiled_name, compiled_parameter) in zip(
        eager_model.named_parameters(), compiled_model.named_parameters(), strict=True
    ):
        if eager_name != compiled_name:
            raise ValueError("model parameter order differs between treatments")
        if eager_parameter.grad is None or compiled_parameter.grad is None:
            continue
        distance = tensor_distance([eager_parameter.grad], [compiled_parameter.grad])
        diagnostics.append({"parameter": eager_name, **distance})
    return sorted(
        diagnostics,
        key=lambda item: float(item["maximum_absolute"]),
        reverse=True,
    )


def run_treatment(
    model: PrimePhaseLanguageModel,
    tokens: Tensor,
    targets: Tensor,
    positions: Tensor,
    compile_backend: str | None,
    selected_chunks: tuple[tuple[int, int], ...],
    maximum_blocks: int,
) -> Treatment:
    objective: Callable[
        [Tensor, Tensor, TokenInputFacts, LayerSequencePosition], Tensor
    ] = Objective(model, maximum_blocks)
    if compile_backend == "inductor_blocks":
        objective = BlockwiseInductorObjective(model, maximum_blocks)
    elif compile_backend is not None:
        objective = torch.compile(
            objective,
            backend=compile_backend,
            fullgraph=True,
            dynamic=False,
        )
    counts = torch.full_like(positions, SEQUENCE_LENGTH)
    losses: list[float] = []
    for start, stop in selected_chunks:
        section = slice(start, stop)
        section_positions = positions[section]
        facts = TokenInputFacts(
            word_in_sentence_phase(section_positions, counts[section]),
            sentence_in_paragraph_phase(section_positions, counts[section]),
            class_run_kind_phase(tokens[section].remainder(4)),
        )
        context = LayerSequencePosition(context_position_phase(section_positions))
        loss = objective(tokens[section], targets[section], facts, context)
        ((stop - start) / LOGICAL_BATCH * loss).backward()
        losses.append(loss.detach().item())
    torch.cuda.synchronize()
    return Treatment(tuple(losses), model)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maximum-chunks", type=int, default=len(chunks()))
    parser.add_argument(
        "--backend",
        choices=("eager", "aot_eager", "inductor", "inductor_blocks"),
        default="inductor",
    )
    parser.add_argument(
        "--matmul-precision",
        choices=("high", "highest"),
        default="high",
    )
    parser.add_argument("--maximum-blocks", type=int, default=11)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument(
        "--byte-input",
        choices=tuple(treatment.value for treatment in PrimePhaseByteInput),
        default=PrimePhaseByteInput.CENTERED_ORTHOGONAL_BITS.value,
    )
    parser.add_argument(
        "--byte-output",
        choices=tuple(treatment.value for treatment in PrimePhaseByteOutput),
        default=PrimePhaseByteOutput.PROJECTIVE_BITS.value,
    )
    parser.add_argument(
        "--root257-scale-parameterization",
        choices=tuple(
            treatment.value for treatment in PrimePhaseRoot257ScaleParameterization
        ),
        default=PrimePhaseRoot257ScaleParameterization.LEARNED_RAW_INVERSE_RESIDUAL.value,
    )
    parser.add_argument(
        "--projective-readout-initialization",
        choices=tuple(
            treatment.value for treatment in PrimePhaseProjectiveReadoutInitialization
        ),
        default=(PrimePhaseProjectiveReadoutInitialization.UNIFORM_LOGITS_ZERO.value),
    )
    args = parser.parse_args()
    if not 1 <= args.maximum_chunks <= len(chunks()):
        raise ValueError("maximum chunks must lie within the logical batch")
    if not 0 <= args.maximum_blocks <= 11:
        raise ValueError("maximum blocks must lie within 0..11")
    selected_chunks = chunks()[: args.maximum_chunks]
    if not torch.cuda.is_available():
        raise RuntimeError("equivalence comparison requires CUDA")
    torch.use_deterministic_algorithms(args.deterministic, warn_only=False)
    torch.set_float32_matmul_precision(args.matmul_precision)
    torch.manual_seed(0xC0FFEE)
    torch.cuda.manual_seed_all(0xC0FFEE)
    device = torch.device("cuda")
    tokens = torch.randint(
        0, 256, (LOGICAL_BATCH, SEQUENCE_LENGTH), device=device, dtype=torch.int64
    )
    targets = torch.randint_like(tokens, 0, 256)
    positions = torch.arange(SEQUENCE_LENGTH, device=device).expand(LOGICAL_BATCH, -1)

    byte_input = PrimePhaseByteInput(args.byte_input)
    byte_output = PrimePhaseByteOutput(args.byte_output)
    root257_scale_parameterization = PrimePhaseRoot257ScaleParameterization(
        args.root257_scale_parameterization
    )
    projective_readout_initialization = PrimePhaseProjectiveReadoutInitialization(
        args.projective_readout_initialization
    )
    eager_model = PrimePhaseLanguageModel(
        byte_input=byte_input,
        byte_output=byte_output,
        root257_scale_parameterization=root257_scale_parameterization,
        projective_readout_initialization=projective_readout_initialization,
    ).to(device)
    compiled_model = PrimePhaseLanguageModel(
        byte_input=byte_input,
        byte_output=byte_output,
        root257_scale_parameterization=root257_scale_parameterization,
        projective_readout_initialization=projective_readout_initialization,
    ).to(device)
    compiled_model.load_state_dict(eager_model.state_dict())
    eager = run_treatment(
        eager_model,
        tokens,
        targets,
        positions,
        compile_backend=None,
        selected_chunks=selected_chunks,
        maximum_blocks=args.maximum_blocks,
    )
    compiled = run_treatment(
        compiled_model,
        tokens,
        targets,
        positions,
        compile_backend=args.backend,
        selected_chunks=selected_chunks,
        maximum_blocks=args.maximum_blocks,
    )

    eager_gradients = [
        parameter.grad
        for parameter in eager.model.parameters()
        if parameter.grad is not None
    ]
    compiled_gradients = [
        parameter.grad
        for parameter in compiled.model.parameters()
        if parameter.grad is not None
    ]
    gradient_distance = tensor_distance(eager_gradients, compiled_gradients)
    gradient_diagnostics = named_gradient_diagnostics(eager.model, compiled.model)

    for treatment in (eager, compiled):
        torch.nn.utils.clip_grad_norm_(
            treatment.model.parameters(), 1.0, error_if_nonfinite=True
        )
        optimizer = torch.optim.AdamW(
            optimizer_parameter_groups(treatment.model, weight_decay=0.1),
            lr=3.0e-4,
            betas=(0.9, 0.95),
            fused=True,
        )
        optimizer.step()
        treatment.model.project_parameters_()
    torch.cuda.synchronize()

    parameter_distance = tensor_distance(
        list(eager.model.parameters()), list(compiled.model.parameters())
    )
    loss_difference = max(
        abs(left - right)
        for left, right in zip(eager.losses, compiled.losses, strict=True)
    )
    print(
        json.dumps(
            {
                "chunks": selected_chunks,
                "byte_input": byte_input.value,
                "byte_output": byte_output.value,
                "root257_scale_parameterization": root257_scale_parameterization.value,
                "compile_backend": args.backend,
                "compiled_losses": compiled.losses,
                "deterministic_algorithms": args.deterministic,
                "eager_losses": eager.losses,
                "gradient_distance": gradient_distance,
                "largest_gradient_disagreements": gradient_diagnostics[:20],
                "matmul_precision": args.matmul_precision,
                "maximum_blocks": args.maximum_blocks,
                "maximum_loss_difference": loss_difference,
                "parameter_distance_after_step": parameter_distance,
                "parameter_count": sum(
                    parameter.numel() for parameter in eager.model.parameters()
                ),
                "weighted_eager_loss": sum(
                    (stop - start) / LOGICAL_BATCH * loss
                    for (start, stop), loss in zip(
                        selected_chunks, eager.losses, strict=True
                    )
                ),
                "weighted_compiled_loss": sum(
                    (stop - start) / LOGICAL_BATCH * loss
                    for (start, stop), loss in zip(
                        selected_chunks, compiled.losses, strict=True
                    )
                ),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
