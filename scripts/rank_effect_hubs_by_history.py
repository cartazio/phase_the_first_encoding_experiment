"""Rank reachable checkpoint/artifact implementation hubs by Git history depth."""

from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import tomllib
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from phase_the_first.code_reachability import (
    AnalysisResult,
    Scope,
    analyze_repository,
    source_roots_that_exist,
)

_BLAME_HEADER = re.compile(r"^([0-9a-f]{40}) [0-9]+ ([0-9]+)(?: [0-9]+)?$")
_UNCOMMITTED = "0" * 40
_PUBLICATION_EFFECTS = frozenset(
    {
        "artifact_publication",
        "checkpoint_or_tensor_write",
        "checkpoint_write",
        "shared_evidence_boundary",
    }
)


@dataclass(frozen=True, slots=True)
class LastTouch:
    commit: str
    authored_at: str
    subject: str
    depth: int


def _git(repo_root: Path, *arguments: str, check: bool = True) -> str:
    completed = subprocess.run(
        ["git", *arguments],
        cwd=repo_root,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="strict",
    )
    if check and completed.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(arguments)} failed ({completed.returncode}): "
            f"{completed.stderr.strip()}"
        )
    return completed.stdout


def _commit_depths(repo_root: Path) -> dict[str, int]:
    parents: dict[str, tuple[str, ...]] = {}
    for line in _git(repo_root, "rev-list", "--parents", "HEAD").splitlines():
        fields = line.split()
        if fields:
            parents[fields[0]] = tuple(fields[1:])
    head = _git(repo_root, "rev-parse", "HEAD").strip()
    depths = {head: 0}
    queue = deque([head])
    while queue:
        commit = queue.popleft()
        next_depth = depths[commit] + 1
        for parent in parents.get(commit, ()):
            old_depth = depths.get(parent)
            if old_depth is not None and old_depth <= next_depth:
                continue
            depths[parent] = next_depth
            queue.append(parent)
    return depths


def _console_scripts(repo_root: Path) -> dict[str, str]:
    with (repo_root / "pyproject.toml").open("rb") as stream:
        document = tomllib.load(stream)
    project = document.get("project")
    if not isinstance(project, dict):
        return {}
    scripts = cast(dict[str, object], project).get("scripts")
    if not isinstance(scripts, dict):
        return {}
    return {
        name: target
        for name, target in cast(dict[object, object], scripts).items()
        if isinstance(name, str) and isinstance(target, str)
    }


def _effect_scopes(result: AnalysisResult) -> dict[Path, set[str]]:
    reachable: set[str] = set()
    for root in result.roots:
        reachable.update(result.reachable(root))
    by_path: dict[Path, set[str]] = defaultdict(set)
    for effect in result.effects:
        if effect.kind not in _PUBLICATION_EFFECTS or effect.source not in reachable:
            continue
        scope = result.scopes.get(effect.source)
        if scope is not None:
            by_path[scope.path].add(scope.name)
    return by_path


def _scope_lines(scope: Scope, line_count: int) -> set[int]:
    start = getattr(scope.node, "lineno", 1)
    end = getattr(scope.node, "end_lineno", start)
    return set(range(max(1, start), min(line_count, end) + 1))


def _blame_by_line(repo_root: Path, relative_path: Path) -> dict[int, str]:
    output = _git(
        repo_root,
        "blame",
        "--line-porcelain",
        "-w",
        "--",
        relative_path.as_posix(),
        check=False,
    )
    blamed: dict[int, str] = {}
    for line in output.splitlines():
        match = _BLAME_HEADER.fullmatch(line)
        if match is not None:
            blamed[int(match.group(2))] = match.group(1)
    return blamed


def _last_touch(
    repo_root: Path, relative_path: Path, depths: dict[str, int]
) -> LastTouch | None:
    record = _git(
        repo_root,
        "log",
        "-1",
        "--format=%H%x00%aI%x00%s",
        "HEAD",
        "--",
        relative_path.as_posix(),
    ).strip()
    if not record:
        return None
    commit, authored_at, subject = record.split("\0", 2)
    depth = depths.get(commit)
    if depth is None:
        raise RuntimeError(f"last-touch commit is not reachable from HEAD: {commit}")
    return LastTouch(commit, authored_at, subject, depth)


def _nearest_rank(values: list[int], numerator: int, denominator: int) -> int:
    ordered = sorted(values)
    index = min(len(ordered) - 1, (len(ordered) * numerator - 1) // denominator)
    return ordered[index]


def rank_effect_hubs(repo_root: Path) -> dict[str, object]:
    result = analyze_repository(
        repo_root,
        source_roots=source_roots_that_exist(
            repo_root, ("src", "experiments", "scripts")
        ),
        console_scripts=_console_scripts(repo_root),
    )
    depths = _commit_depths(repo_root)
    records: list[dict[str, object]] = []
    for relative_path, scope_names in _effect_scopes(result).items():
        path = repo_root / relative_path
        source_lines = path.read_text(encoding="utf-8").splitlines()
        selected_lines: set[int] = set()
        for scope_name in scope_names:
            selected_lines.update(
                _scope_lines(result.scopes[scope_name], len(source_lines))
            )
        selected_lines = {
            line_number
            for line_number in selected_lines
            if source_lines[line_number - 1].strip()
            and not source_lines[line_number - 1].lstrip().startswith("#")
        }
        blamed = _blame_by_line(repo_root, relative_path)
        committed_depths: list[int] = []
        uncommitted_lines = 0
        missing_blame_lines = 0
        blamed_commits: set[str] = set()
        for line_number in selected_lines:
            commit = blamed.get(line_number)
            if commit is None:
                missing_blame_lines += 1
            elif commit == _UNCOMMITTED:
                uncommitted_lines += 1
            else:
                depth = depths.get(commit)
                if depth is None:
                    missing_blame_lines += 1
                else:
                    committed_depths.append(depth)
                    blamed_commits.add(commit)
        last_touch = _last_touch(repo_root, relative_path, depths)
        records.append(
            {
                "path": relative_path.as_posix(),
                "effect_scopes": sorted(scope_names),
                "selected_noncomment_line_count": len(selected_lines),
                "committed_blame_line_count": len(committed_depths),
                "uncommitted_blame_line_count": uncommitted_lines,
                "missing_blame_line_count": missing_blame_lines,
                "distinct_blame_commit_count": len(blamed_commits),
                "blame_depth_min": min(committed_depths) if committed_depths else None,
                "blame_depth_median": (
                    statistics.median(committed_depths) if committed_depths else None
                ),
                "blame_depth_p90": (
                    _nearest_rank(committed_depths, 9, 10) if committed_depths else None
                ),
                "blame_depth_max": max(committed_depths) if committed_depths else None,
                "last_touch": (
                    {
                        "commit": last_touch.commit,
                        "authored_at": last_touch.authored_at,
                        "subject": last_touch.subject,
                        "depth": last_touch.depth,
                    }
                    if last_touch is not None
                    else None
                ),
            }
        )

    def rank_key(record: dict[str, object]) -> tuple[int, float, str]:
        last_touch = record.get("last_touch")
        last_depth = (
            cast(dict[str, object], last_touch).get("depth")
            if isinstance(last_touch, dict)
            else None
        )
        median = record.get("blame_depth_median")
        return (
            int(last_depth) if isinstance(last_depth, int) else -1,
            float(median) if isinstance(median, (int, float)) else -1.0,
            str(record["path"]),
        )

    records.sort(key=rank_key, reverse=True)
    return {
        "schema": "phase-effect-hub-history.v1",
        "head": _git(repo_root, "rev-parse", "HEAD").strip(),
        "depth_definition": "shortest parent-edge distance from HEAD",
        "blame_policy": "working tree, whitespace-insensitive; dirty lines separate",
        "publication_effect_kinds": sorted(_PUBLICATION_EFFECTS),
        "fixed_point_converged": result.fixed_point_converged,
        "hub_count": len(records),
        "hubs": records,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--compact", action="store_true")
    return parser.parse_args()


def main() -> None:
    arguments = parse_args()
    payload = rank_effect_hubs(arguments.repo_root.resolve())
    print(json.dumps(payload, indent=None if arguments.compact else 2, sort_keys=True))


if __name__ == "__main__":
    main()
