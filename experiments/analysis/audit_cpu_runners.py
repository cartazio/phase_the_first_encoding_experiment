from __future__ import annotations

import ast
import re
import tomllib
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Final, cast

REPOSITORY_ROOT: Final = Path(__file__).resolve().parents[2]
SOURCE_ROOT: Final = REPOSITORY_ROOT / "src"
IGNORED_PARTS: Final = frozenset({".git", ".venv", "archive", "data", "logs"})
SHELL_SUFFIXES: Final = frozenset({".bat", ".cmd", ".fish", ".ps1", ".sh"})
RUNNER_FILENAMES: Final = frozenset(
    {
        "analyze.py",
        "assemble_training.py",
        "benchmark_real_pipeline.py",
        "build.py",
        "complete.py",
        "prepare.py",
        "replay_sampler_batches.py",
        "run.py",
        "score_checkpoint.py",
        "smoke_character_carrier.py",
        "smoke_prime_blocks.py",
        "smoke_prime_cuda.py",
        "smoke_prime_cuda_optimizer.py",
        "smoke_semantic_index.py",
        "smoke_semantic_structure.py",
        "smoke_sequence_harmonic.py",
        "trace_checkpoint_updates.py",
        "verify.py",
    }
)
CPU_SIGNAL_PATTERN: Final = re.compile(
    r"(?:"
    r"MAX_JOBS|CMAKE_BUILD_PARALLEL_LEVEL|OMP_NUM_THREADS|MKL_NUM_THREADS|"
    r"OPENBLAS_NUM_THREADS|NUMEXPR_NUM_THREADS|RAYON_NUM_THREADS|"
    r"TORCHINDUCTOR_COMPILE_THREADS|cpu_count|multiprocessing|"
    r"ProcessPoolExecutor|ThreadPoolExecutor|set_num_threads|"
    r"set_num_interop_threads|num_workers|max_workers|workers|threads|jobs|"
    r"subprocess|torch\.compile"
    r")"
)


@dataclass(frozen=True)
class Runner:
    path: Path
    origins: tuple[str, ...]
    signals: tuple[str, ...]


def relative(path: Path) -> str:
    return path.relative_to(REPOSITORY_ROOT).as_posix()


def is_ignored(path: Path) -> bool:
    return any(
        part in IGNORED_PARTS for part in path.relative_to(REPOSITORY_ROOT).parts
    )


def has_main_guard(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        test = node.test
        if not isinstance(test, ast.Compare) or len(test.ops) != 1:
            continue
        left = test.left
        comparators = test.comparators
        if (
            isinstance(left, ast.Name)
            and left.id == "__name__"
            and isinstance(test.ops[0], ast.Eq)
            and len(comparators) == 1
            and isinstance(comparators[0], ast.Constant)
            and comparators[0].value == "__main__"
        ):
            return True
    return False


def module_path(module_name: str) -> Path:
    return SOURCE_ROOT.joinpath(*module_name.split(".")).with_suffix(".py")


def configured_entrypoints() -> dict[Path, list[str]]:
    with (REPOSITORY_ROOT / "pyproject.toml").open("rb") as handle:
        document = tomllib.load(handle)
    project = cast(dict[str, object], document.get("project", {}))
    scripts = cast(dict[str, object], project.get("scripts", {}))
    configured: dict[Path, list[str]] = {}
    for command, raw_target in scripts.items():
        target = str(raw_target)
        module_name, separator, function_name = target.partition(":")
        if not separator:
            raise ValueError(f"project script {command!r} lacks a function target")
        configured.setdefault(module_path(module_name), []).append(
            f"project-script:{command}->{function_name}"
        )
    return configured


def source_signals(text: str) -> tuple[str, ...]:
    return tuple(sorted(set(CPU_SIGNAL_PATTERN.findall(text))))


def python_runners(configured: dict[Path, list[str]]) -> Iterable[Runner]:
    paths = set(configured)
    for path in REPOSITORY_ROOT.rglob("*.py"):
        if is_ignored(path):
            continue
        text = path.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=str(path))
        if has_main_guard(tree) or path.name in RUNNER_FILENAMES:
            paths.add(path)
    for path in sorted(paths):
        text = path.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=str(path))
        origins = list(configured.get(path, ()))
        if has_main_guard(tree):
            origins.append("python-main")
        if path.name in RUNNER_FILENAMES:
            origins.append(f"runner-name:{path.name}")
        yield Runner(path, tuple(origins), source_signals(text))


def shell_runners() -> Iterable[Runner]:
    for path in sorted(REPOSITORY_ROOT.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SHELL_SUFFIXES:
            continue
        if is_ignored(path):
            continue
        text = path.read_text(encoding="utf-8")
        yield Runner(path, (f"shell:{path.suffix.lower()}",), source_signals(text))


def main() -> None:
    configured = configured_entrypoints()
    runners = sorted(
        (*python_runners(configured), *shell_runners()),
        key=lambda runner: relative(runner.path),
    )
    print("runner\torigins\tcpu-signals")
    for runner in runners:
        print(
            "\t".join(
                (
                    relative(runner.path),
                    ",".join(runner.origins),
                    ",".join(runner.signals) or "-",
                )
            )
        )
    print(f"runner_count\t{len(runners)}")


if __name__ == "__main__":
    main()
