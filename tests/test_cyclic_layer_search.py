from __future__ import annotations

import pytest
import torch

from phase_the_first.cyclic_layer_search import (
    DEFAULT_RECIPES,
    CyclicTask,
    RecipeFamily,
    build_model,
)


def test_task_is_exact_cyclic_fold() -> None:
    teacher = torch.tensor([1, 4, 16], dtype=torch.int64)
    task = CyclicTask(17, 3, teacher)
    tokens = torch.tensor([[0, 1, 2], [2, 2, 1]], dtype=torch.int64)
    assert task.targets(tokens).tolist() == [4, 2]


@pytest.mark.parametrize("recipe", DEFAULT_RECIPES, ids=lambda recipe: recipe.name)
def test_every_recipe_has_finite_soft_and_hard_forward(recipe: object) -> None:
    typed_recipe = next(item for item in DEFAULT_RECIPES if item is recipe)
    torch.manual_seed(17)
    model = build_model(typed_recipe, modulus=17, vocabulary_size=4)
    tokens = torch.tensor([[0, 1, 2], [3, 2, 1]], dtype=torch.int64)
    for hard in (False, True):
        logits = model(tokens, hard=hard, progress=0.5)
        assert logits.shape == (2, 17)
        assert bool(torch.isfinite(logits).all())
    loss = torch.nn.functional.cross_entropy(
        model(tokens, hard=False, progress=0.5),
        torch.tensor([3, 7], dtype=torch.int64),
    ) + model.regularization(progress=0.5)
    loss.backward()
    assert any(parameter.grad is not None for parameter in model.parameters())


def test_exact_router_hard_path_composes_selected_residues() -> None:
    recipe = next(
        item for item in DEFAULT_RECIPES if item.family is RecipeFamily.SOFT_EXACT
    )
    model = build_model(recipe, modulus=17, vocabulary_size=3)
    with torch.no_grad():
        model.router_logits.fill_(-10.0)  # type: ignore[attr-defined]
        model.router_logits[0, 2] = 10.0  # type: ignore[attr-defined]
        model.router_logits[1, 5] = 10.0  # type: ignore[attr-defined]
        model.router_logits[2, 11] = 10.0  # type: ignore[attr-defined]
    tokens = torch.tensor([[0, 1, 2], [1, 1, 0]], dtype=torch.int64)
    assert model(tokens, hard=True).argmax(dim=-1).tolist() == [1, 12]
