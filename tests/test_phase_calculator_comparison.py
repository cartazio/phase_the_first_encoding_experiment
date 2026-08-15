from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest
import torch

from phase_the_first.phase_calculator import (
    PhaseFullAdderCircuit,
    PositionwisePhaseFullAdderCircuit,
)
from phase_the_first.phase_calculator_recurrence import (
    MODEL_NAMES,
    ROOT_NAMES,
    CalculatorRecurrenceConfig,
    coefficient_max_abs_difference,
    load_or_elect_roots,
    restricted_load_model_states,
    restricted_restore_models,
    teacher_input_triple_counts,
)

ROOT_A = "ba2fcca42dce9d0206d7b535a074b5d02631bbf53d94e14e8a719cb2d54d5669"
ROOT_B = "02" * 32


def test_coefficient_difference_is_a_detached_scalar() -> None:
    left = torch.tensor([1.0, 3.0], requires_grad=True)
    right = torch.tensor([2.0, 1.0], requires_grad=True)

    assert coefficient_max_abs_difference(left, right) == 2.0


def test_historical_single_root_replay_is_explicitly_preserved(
    tmp_path: Path,
) -> None:
    replay = tmp_path / "historical_result.json"
    replay.write_text(
        json.dumps({"experiment_config": {"root_seed_hex": ROOT_A}}),
        encoding="utf-8",
    )

    roots, provenance = load_or_elect_roots(replay)

    assert roots == {
        "training_initialization": ROOT_A,
        "evaluation_pairs": ROOT_A,
    }
    assert provenance == f"explicit replay from {replay.resolve()}"
    config = CalculatorRecurrenceConfig(
        training_root_seed_hex=roots["training_initialization"],
        evaluation_root_seed_hex=roots["evaluation_pairs"],
    )
    assert config.initialization_seed == 6_446_507_887_583_222_627
    assert config.evaluation_seed == 7_087_680_003_305_630_430


def test_corrected_two_root_replay_keeps_domains_separate(tmp_path: Path) -> None:
    replay = tmp_path / "corrected_result.json"
    replay.write_text(
        json.dumps(
            {
                "seed_roots": {
                    "training_initialization": ROOT_A,
                    "evaluation_pairs": ROOT_B,
                }
            }
        ),
        encoding="utf-8",
    )

    roots, _provenance = load_or_elect_roots(replay)

    assert set(roots) == set(ROOT_NAMES)
    assert roots["training_initialization"] != roots["evaluation_pairs"]


def test_teacher_exposure_distinguishes_base_role_from_pooled_roles() -> None:
    exposure = teacher_input_triple_counts((2, 3, 4), maximum_width=8)
    roles = exposure["by_logical_role_and_input_triple"]
    shared = exposure["shared_by_input_triple"]
    balanced = exposure["cyclic_balanced_bank_by_cell_and_input_triple"]

    assert isinstance(roles, list)
    assert isinstance(shared, list)
    assert isinstance(balanced, list)
    typed_roles = cast(list[list[int]], roles)
    typed_shared = cast(list[int], shared)
    typed_balanced = cast(list[list[int]], balanced)
    assert all(count > 0 for count in typed_shared)
    assert all(count > 0 for count in typed_roles[0][:4])
    assert typed_roles[0][4:] == [0, 0, 0, 0]
    assert typed_balanced == [typed_shared] * 8


def test_restricted_checkpoint_loader_requires_the_complete_model_set() -> None:
    shared = PhaseFullAdderCircuit()
    bank = PositionwisePhaseFullAdderCircuit(maximum_width=8)
    states = {
        name: (shared.state_dict() if name == "shared" else bank.state_dict())
        for name in MODEL_NAMES
    }

    counts = restricted_load_model_states(states, maximum_width=8)
    restored = restricted_restore_models(states, maximum_width=8)

    assert counts == {
        "shared": 16,
        "prefix_unshared": 128,
        "balanced_independent": 128,
        "balanced_cloned": 128,
        "transported_shared": 128,
    }
    assert set(restored) == set(MODEL_NAMES)
    assert isinstance(restored["shared"], PhaseFullAdderCircuit)
    states.pop("transported_shared")
    with pytest.raises(ValueError, match="model set differs"):
        restricted_load_model_states(states, maximum_width=8)
