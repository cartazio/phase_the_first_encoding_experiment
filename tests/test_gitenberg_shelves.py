"""Pure laws for commit-pinned GITenberg shelf preparation."""

from __future__ import annotations

from pathlib import Path

from phase_the_first.corpora.gitenberg_shelves import (
    canonical_text_path,
    exact_repository,
    normalize_text,
)


def test_repository_match_requires_exact_terminal_ebook_id() -> None:
    items: list[dict[str, object]] = [
        {
            "name": "The-Time-Machine_35",
            "full_name": "GITenberg/The-Time-Machine_35",
            "clone_url": "https://github.com/GITenberg/The-Time-Machine_35.git",
            "html_url": "https://github.com/GITenberg/The-Time-Machine_35",
        },
        {
            "name": "Shakespeare-s-England_35105",
            "full_name": "GITenberg/Shakespeare-s-England_35105",
            "clone_url": "https://github.com/GITenberg/Shakespeare-s-England_35105.git",
            "html_url": "https://github.com/GITenberg/Shakespeare-s-England_35105",
        },
    ]
    repository = exact_repository(35, items)
    assert repository is not None
    assert repository.full_name == "GITenberg/The-Time-Machine_35"


def test_non_gitenberg_owner_cannot_match() -> None:
    items: list[dict[str, object]] = [
        {
            "name": "copy_35",
            "full_name": "someone/copy_35",
            "clone_url": "x",
            "html_url": "x",
        }
    ]
    assert exact_repository(35, items) is None


def test_text_normalization_preserves_symbols() -> None:
    assert normalize_text("x² + y²\r\nθ".encode()) == "x² + y²\nθ".encode()


def test_canonical_utf8_text_beats_legacy_and_old_editions() -> None:
    paths = [
        Path("old/timem11.txt"),
        Path("35.txt"),
        Path("35-0.txt"),
    ]
    assert canonical_text_path(paths, 35) == Path("35-0.txt")
