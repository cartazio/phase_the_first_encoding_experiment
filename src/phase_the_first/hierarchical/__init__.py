"""Hierarchical phase-token experiment library.

Author: Carter Schonwald
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .suite import CliArgs, main, parse_args, run

__all__ = ("CliArgs", "main", "parse_args", "run")


def __getattr__(name: str) -> object:
    if name == "CliArgs":
        from .suite import CliArgs

        return CliArgs
    if name == "main":
        from .suite import main

        return main
    if name == "parse_args":
        from .suite import parse_args

        return parse_args
    if name == "run":
        from .suite import run

        return run
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted((*globals(), *__all__))
