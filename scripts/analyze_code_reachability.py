"""Report entrypoint-rooted cross-module references and execution effects."""

from __future__ import annotations

import argparse
import json
import tomllib
from collections import Counter
from pathlib import Path
from typing import cast

from phase_the_first.code_reachability import (
    analyze_repository,
    iter_cross_module_edges,
    source_roots_that_exist,
)


def _console_scripts(repo_root: Path) -> dict[str, str]:
    with (repo_root / "pyproject.toml").open("rb") as stream:
        document = tomllib.load(stream)
    project = document.get("project")
    if not isinstance(project, dict):
        return {}
    typed_project = cast(dict[str, object], project)
    scripts = typed_project.get("scripts")
    if not isinstance(scripts, dict):
        return {}
    typed_scripts = cast(dict[object, object], scripts)
    return {
        str(name): str(target)
        for name, target in typed_scripts.items()
        if isinstance(name, str) and isinstance(target, str)
    }


def _payload(repo_root: Path) -> dict[str, object]:
    result = analyze_repository(
        repo_root,
        source_roots=source_roots_that_exist(
            repo_root, ("src", "experiments", "scripts")
        ),
        console_scripts=_console_scripts(repo_root),
    )
    root_records: list[dict[str, object]] = []
    for root in result.roots:
        reachable = result.reachable(root)
        effects = result.effects_reachable_from(root)
        root_records.append(
            {
                "root": root,
                "reachable_scope_count": len(reachable),
                "effect_kinds": sorted({effect.kind for effect in effects}),
                "effects": [
                    {
                        "kind": effect.kind,
                        "operation": effect.operation,
                        "source": effect.source,
                        "path": effect.path,
                        "line": effect.line,
                    }
                    for effect in effects
                ],
            }
        )
    cross_module = tuple(iter_cross_module_edges(result))
    return {
        "schema": "phase-code-reachability.v1",
        "analysis": "path-insensitive cross-module references and calls",
        "scope_count": len(result.scopes),
        "root_count": len(result.roots),
        "edge_count": len(result.edges),
        "cross_module_edge_count": len(cross_module),
        "effect_count": len(result.effects),
        "opaque_call_count": len(result.opaque_calls),
        "scope_evaluations": result.scope_evaluations,
        "fixed_point_converged": result.fixed_point_converged,
        "roots": root_records,
        "cross_module_edges": [
            {
                "source": edge.source,
                "target": edge.target,
                "kind": edge.kind,
                "path": edge.path,
                "line": edge.line,
            }
            for edge in cross_module
        ],
        "opaque_calls": [
            {
                "source": effect.source,
                "operation": effect.operation,
                "path": effect.path,
                "line": effect.line,
            }
            for effect in result.opaque_calls
        ],
    }


def _summary(payload: dict[str, object]) -> dict[str, object]:
    roots = payload.get("roots")
    root_summaries: list[dict[str, object]] = []
    if isinstance(roots, list):
        for value in cast(list[object], roots):
            if not isinstance(value, dict):
                continue
            record = cast(dict[str, object], value)
            root_summaries.append(
                {
                    "root": record.get("root"),
                    "reachable_scope_count": record.get("reachable_scope_count"),
                    "effect_kinds": record.get("effect_kinds"),
                }
            )
    write_effects = {
        "artifact_publication",
        "checkpoint_or_tensor_write",
        "checkpoint_write",
        "directory_write",
        "file_delete",
        "file_write_or_open",
    }

    def record_effect_kinds(record: dict[str, object]) -> set[str]:
        value = record.get("effect_kinds")
        if not isinstance(value, list):
            return set()
        return {item for item in cast(list[object], value) if isinstance(item, str)}

    roots_without_shared_evidence = sorted(
        str(record["root"])
        for record in root_summaries
        if write_effects.intersection(record_effect_kinds(record))
        and "shared_evidence_boundary" not in record_effect_kinds(record)
    )
    opaque = payload.get("opaque_calls")
    operations: Counter[str] = Counter()
    if isinstance(opaque, list):
        for value in cast(list[object], opaque):
            if not isinstance(value, dict):
                continue
            operation = cast(dict[str, object], value).get("operation")
            if isinstance(operation, str):
                operations[operation] += 1
    return {
        key: value
        for key, value in payload.items()
        if key not in {"roots", "cross_module_edges", "opaque_calls"}
    } | {
        "roots": root_summaries,
        "roots_with_write_effect_without_shared_evidence": roots_without_shared_evidence,
        "top_opaque_operations": operations.most_common(25),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--compact",
        action="store_true",
        help="emit compact JSON instead of indented JSON",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="omit individual edges, effects, and opaque calls",
    )
    return parser.parse_args()


def main() -> None:
    arguments = parse_args()
    payload = _payload(arguments.repo_root.resolve())
    if arguments.summary:
        payload = _summary(payload)
    print(
        json.dumps(
            payload,
            indent=None if arguments.compact else 2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
