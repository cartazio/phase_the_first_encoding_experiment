"""Prove the root-257 repeated-input and circular-resultant readout checks.

Author: Carter Schonwald
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from phase_the_first.character_convolution import RESIDUAL_PHASES
from phase_the_first.compact_matrix import MatrixParameterization
from phase_the_first.geometry import Phase
from phase_the_first.phase_codebooks import (
    ROOT257_ORDER,
    root257_ordered_byte_codebook,
)
from phase_the_first.phase_scalar_hybrid import (
    ParameterGeometry,
    classify_parameters,
    parameter_group_record,
)
from phase_the_first.prime_phase_language_model import (
    ROOT257_REPEATED_BYTE_PHASES,
    PrimePhaseByteInput,
    PrimePhaseByteOutput,
    PrimePhaseLanguageModel,
    PrimePhaseRoot257ScaleParameterization,
    Root257AccumulatedPositiveCircularVoteOutputHead,
    Root257SummedCircularOutputHead,
    accumulated_positive_vote_logits,
)
from phase_the_first.semantic_coordinates import (
    ClassRunKindPhase,
    SentenceInParagraphPhase,
    TokenInputFacts,
    WordInSentencePhase,
)


def check_codebook() -> None:
    codebook = root257_ordered_byte_codebook()
    if codebook.shape != (256, 1):
        raise AssertionError(f"root-257 codebook has wrong shape: {codebook.shape}")
    expected = (
        math.tau
        * torch.arange(1, ROOT257_ORDER, dtype=torch.float32)[:, None]
        / ROOT257_ORDER
    )
    if not torch.equal(codebook, expected):
        raise AssertionError("root-257 byte angles do not use roots 1 through 256")
    if bool((codebook == 0.0).any()):
        raise AssertionError("null root zero leaked into the literal-byte codebook")
    points = torch.cat((torch.cos(codebook), torch.sin(codebook)), dim=-1)
    if torch.unique(points, dim=0).shape[0] != 256:
        raise AssertionError("root-257 literal-byte points are not injective")


def facts(tokens: torch.Tensor) -> TokenInputFacts:
    shape = (*tokens.shape, 1)
    return TokenInputFacts(
        WordInSentencePhase(Phase(torch.full(shape, 0.1))),
        SentenceInParagraphPhase(Phase(torch.full(shape, 0.2))),
        ClassRunKindPhase(Phase(torch.full(shape, 0.3))),
    )


def check_repeated_input() -> None:
    tokens = torch.tensor([[0, 127, 255]], dtype=torch.int64)
    model = PrimePhaseLanguageModel(
        MatrixParameterization.EUCLIDEAN,
        PrimePhaseByteInput.REPEATED_ROOT257,
        PrimePhaseByteOutput.PROJECTIVE_BITS,
    )
    embedded = model.embed(tokens, facts(tokens)).radians
    expected = root257_ordered_byte_codebook()[tokens].expand(
        *tokens.shape, ROOT257_REPEATED_BYTE_PHASES
    )
    if not torch.equal(embedded[..., :ROOT257_REPEATED_BYTE_PHASES], expected):
        raise AssertionError("root-257 byte phase was not repeated across 260 lanes")
    expected_facts = torch.tensor((0.1, 0.2, 0.3)).expand(*tokens.shape, -1)
    if not torch.equal(embedded[..., ROOT257_REPEATED_BYTE_PHASES:], expected_facts):
        raise AssertionError("repeated root input changed the three semantic facts")


def check_resultant_oracle_and_gradients() -> None:
    generator = torch.Generator().manual_seed(0x257)
    radians = (
        math.tau * torch.rand((2, 3, 263), generator=generator) - math.pi
    ).requires_grad_(True)
    head = Root257SummedCircularOutputHead()
    prediction = head(Phase(radians))
    angles = root257_ordered_byte_codebook().squeeze(-1)
    scale = torch.exp(head.logit_log_scale)
    # Keep the independent oracle as scalar candidate reductions. The pinned
    # Torch build has a separately minimized threaded CPU reduction defect for
    # the large [B, L, R, V] materialization; this path avoids hiding the
    # algebraic check behind that unrelated runtime failure.
    explicit = scale * torch.stack(
        tuple(torch.cos(radians - angle).sum(dim=-1) for angle in angles), dim=-1
    )
    if not torch.allclose(prediction.byte.values, explicit, rtol=2.0e-6, atol=2.0e-6):
        differences = float((prediction.byte.values - explicit).detach().abs().max())
        raise AssertionError(
            f"resultant reduction differs from scalar vote oracle: {differences}"
        )
    probabilities = torch.softmax(prediction.byte.values, dim=-1)
    if not torch.allclose(
        probabilities.sum(dim=-1), torch.ones((2, 3)), rtol=0.0, atol=2.0e-6
    ):
        raise AssertionError("root-257 readout probabilities do not sum to one")
    targets = torch.tensor([[0, 1, 2], [253, 254, 255]])
    loss = F.cross_entropy(prediction.byte.values.flatten(0, 1), targets.flatten())
    loss.backward()
    if radians.grad is None or not bool(torch.isfinite(radians.grad).all()):
        raise AssertionError("root-257 circular votes produced invalid gradients")
    if not bool((radians.grad.abs().sum(dim=(0, 1)) > 0.0).all()):
        raise AssertionError("at least one residual voter received no gradient")
    scale_gradient = head.logit_log_scale.grad
    if scale_gradient is None or not bool(torch.isfinite(scale_gradient)):
        raise AssertionError("learned circular logit scale received no finite gradient")


def check_positive_vote_oracle_and_gradients() -> None:
    generator = torch.Generator().manual_seed(0x257BEEF)
    radians = (
        math.tau * torch.rand((2, 3, RESIDUAL_PHASES), generator=generator) - math.pi
    ).requires_grad_(True)
    head = Root257AccumulatedPositiveCircularVoteOutputHead()
    prediction = head(Phase(radians))
    angles = root257_ordered_byte_codebook().squeeze(-1)
    scale = torch.exp(head.logit_log_scale)
    # This candidate-at-a-time oracle is intentionally independent from the
    # broadcasted log-sum-exp implementation in the production head.
    positive_mass = torch.stack(
        tuple(
            torch.exp(scale * torch.cos(radians - angle)).sum(dim=-1)
            for angle in angles
        ),
        dim=-1,
    )
    explicit = torch.log(positive_mass) - math.log(RESIDUAL_PHASES)
    explicit = explicit - explicit.mean(dim=-1, keepdim=True)
    if not torch.allclose(prediction.byte.values, explicit, rtol=3.0e-6, atol=3.0e-6):
        differences = float((prediction.byte.values - explicit).detach().abs().max())
        raise AssertionError(
            f"positive-vote log-mass differs from scalar oracle: {differences}"
        )
    probabilities = torch.softmax(prediction.byte.values, dim=-1)
    if not bool((probabilities > 0.0).all()):
        raise AssertionError("positive circular votes produced non-positive mass")
    if not torch.allclose(
        probabilities.sum(dim=-1), torch.ones((2, 3)), rtol=0.0, atol=2.0e-6
    ):
        raise AssertionError("positive-vote probabilities do not sum to one")
    targets = torch.tensor([[0, 1, 2], [253, 254, 255]])
    loss = F.cross_entropy(prediction.byte.values.flatten(0, 1), targets.flatten())
    loss.backward()
    if radians.grad is None or not bool(torch.isfinite(radians.grad).all()):
        raise AssertionError("positive circular votes produced invalid gradients")
    if not bool((radians.grad.abs().sum(dim=(0, 1)) > 0.0).all()):
        raise AssertionError("at least one positive-mass voter received no gradient")
    scale_gradient = head.logit_log_scale.grad
    if scale_gradient is None or not bool(torch.isfinite(scale_gradient)):
        raise AssertionError("positive-vote concentration received no finite gradient")


def check_positive_and_negative_feedback_to_every_coordinate() -> None:
    generator = torch.Generator().manual_seed(0xA11C00D)
    affinity = torch.randn(
        (2, 3, RESIDUAL_PHASES, 256), generator=generator, requires_grad=True
    )
    logits = accumulated_positive_vote_logits(affinity, torch.ones(()))
    targets = torch.tensor([[0, 17, 127], [128, 254, 255]])
    loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
    loss.backward()
    feedback = affinity.grad
    if feedback is None or not bool(torch.isfinite(feedback).all()):
        raise AssertionError("voter/candidate feedback is absent or non-finite")
    target_mask = F.one_hot(targets, num_classes=256).bool()[..., None, :]
    target_mask = target_mask.expand_as(feedback)
    if not bool((feedback[target_mask] < 0.0).all()):
        raise AssertionError("not every voter received target-attractive feedback")
    if not bool((feedback[~target_mask] > 0.0).all()):
        raise AssertionError("not every voter received non-target-repulsive feedback")


def check_axis_independence() -> None:
    combinations = (
        (
            PrimePhaseByteInput.CENTERED_ORTHOGONAL_BITS,
            PrimePhaseByteOutput.PROJECTIVE_BITS,
        ),
        (
            PrimePhaseByteInput.REPEATED_ROOT257,
            PrimePhaseByteOutput.PROJECTIVE_BITS,
        ),
        (
            PrimePhaseByteInput.CENTERED_ORTHOGONAL_BITS,
            PrimePhaseByteOutput.SUMMED_ROOT257_CIRCULAR_LOGITS,
        ),
        (
            PrimePhaseByteInput.REPEATED_ROOT257,
            PrimePhaseByteOutput.SUMMED_ROOT257_CIRCULAR_LOGITS,
        ),
        (
            PrimePhaseByteInput.CENTERED_ORTHOGONAL_BITS,
            PrimePhaseByteOutput.ACCUMULATED_POSITIVE_ROOT257_CIRCULAR_VOTES,
        ),
        (
            PrimePhaseByteInput.REPEATED_ROOT257,
            PrimePhaseByteOutput.ACCUMULATED_POSITIVE_ROOT257_CIRCULAR_VOTES,
        ),
    )
    for byte_input, byte_output in combinations:
        scale_parameterization = (
            PrimePhaseRoot257ScaleParameterization.LEARNED_UNIT_CONCENTRATION
            if byte_output
            is PrimePhaseByteOutput.ACCUMULATED_POSITIVE_ROOT257_CIRCULAR_VOTES
            else PrimePhaseRoot257ScaleParameterization.LEARNED_RAW_INVERSE_RESIDUAL
        )
        model = PrimePhaseLanguageModel(
            MatrixParameterization.EUCLIDEAN,
            byte_input,
            byte_output,
            scale_parameterization,
        )
        if model.byte_input is not byte_input or model.byte_output is not byte_output:
            raise AssertionError("PrimePhase input/output axes were coupled")


def check_output_scale_optimizer_policy() -> None:
    treatments = (
        (
            Root257SummedCircularOutputHead(),
            PrimePhaseRoot257ScaleParameterization.LEARNED_RAW_INVERSE_RESIDUAL,
            torch.tensor(1.0 / RESIDUAL_PHASES),
        ),
        (
            Root257AccumulatedPositiveCircularVoteOutputHead(),
            PrimePhaseRoot257ScaleParameterization.LEARNED_UNIT_CONCENTRATION,
            torch.tensor(1.0),
        ),
    )
    for head, expected_parameterization, expected_scale in treatments:
        if head.scale_parameterization is not expected_parameterization:
            raise AssertionError(
                "root-257 output head lost its named scale parameterization"
            )
        if not torch.allclose(
            torch.exp(head.logit_log_scale), expected_scale, rtol=1.0e-6, atol=0.0
        ):
            raise AssertionError("root-257 output scale initialization differs")
        classified = classify_parameters(head)
        if len(classified) != 1:
            raise AssertionError(
                "root-257 output head has unexpected trainable parameters"
            )
        scale = classified[0]
        if (
            scale.name != "logit_log_scale"
            or scale.geometry is not ParameterGeometry.LOG_POSITIVE_SCALAR_GAIN
        ):
            raise AssertionError(
                "root-257 log scale lacks its declared parameter geometry"
            )
        groups = parameter_group_record(head, weight_decay=0.1)
        if len(groups) != 1 or groups[0]["weight_decay"] != 0.0:
            raise AssertionError("root-257 log scale must not receive weight decay")


def main() -> None:
    check_codebook()
    check_repeated_input()
    check_resultant_oracle_and_gradients()
    check_positive_vote_oracle_and_gradients()
    check_positive_and_negative_feedback_to_every_coordinate()
    check_axis_independence()
    check_output_scale_optimizer_policy()
    print(
        {
            "root_order": ROOT257_ORDER,
            "byte_candidates": 256,
            "repeated_byte_phases": ROOT257_REPEATED_BYTE_PHASES,
            "axis_cells": 6,
            "status": "passed",
        }
    )


if __name__ == "__main__":
    main()
