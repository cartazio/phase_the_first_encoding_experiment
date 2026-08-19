"""Path-insensitive cross-module reference and effect analysis.

Imports establish name bindings.  They do not, by themselves, make every
definition in an imported module reachable.  This module instead resolves
references from executable roots, propagates callable values through simple
aliases and parameters, and records calls to effect-bearing operations.
"""

from __future__ import annotations

import ast
import builtins
from collections import defaultdict, deque
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

EdgeKind = Literal["call", "module_init", "reference"]
_BUILTIN_NAMES = frozenset(dir(builtins))


@dataclass(frozen=True, order=True, slots=True)
class Edge:
    """One possible reference or invocation from a code scope."""

    source: str
    target: str
    kind: EdgeKind
    path: str
    line: int


@dataclass(frozen=True, order=True, slots=True)
class Effect:
    """One operation relevant to execution and evidence classification."""

    source: str
    kind: str
    operation: str
    path: str
    line: int


@dataclass(frozen=True, slots=True)
class Scope:
    """A module body, main guard, function, or method body."""

    name: str
    module: str
    path: Path
    node: ast.AST
    parameters: tuple[str, ...]
    local_definitions: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class AnalysisResult:
    """Resolved package graph and its declared executable roots."""

    scopes: Mapping[str, Scope]
    roots: tuple[str, ...]
    edges: tuple[Edge, ...]
    effects: tuple[Effect, ...]
    opaque_calls: tuple[Effect, ...]
    scope_evaluations: int
    fixed_point_converged: bool

    def reachable(
        self, root: str, *, include_references: bool = False
    ) -> frozenset[str]:
        """Return the least fixed point reachable from *root*."""
        allowed = {"call", "module_init"}
        if include_references:
            allowed.add("reference")
        outgoing: dict[str, set[str]] = defaultdict(set)
        for edge in self.edges:
            if edge.kind in allowed:
                outgoing[edge.source].add(edge.target)
        seen = {root}
        queue = deque([root])
        while queue:
            source = queue.popleft()
            for target in outgoing[source]:
                if target in seen:
                    continue
                seen.add(target)
                queue.append(target)
        return frozenset(seen)

    def effects_reachable_from(self, root: str) -> tuple[Effect, ...]:
        """Return effects in scopes executable from *root*."""
        reachable = self.reachable(root)
        return tuple(effect for effect in self.effects if effect.source in reachable)


@dataclass(frozen=True, slots=True)
class _Module:
    name: str
    path: Path
    tree: ast.Module
    module_scope: str
    main_scope: str | None


def _module_name(repo_root: Path, path: Path) -> str:
    relative = path.relative_to(repo_root)
    parts = list(relative.with_suffix("").parts)
    if parts[0] == "src":
        parts = parts[1:]
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _is_main_guard(node: ast.If) -> bool:
    test = node.test
    if not isinstance(test, ast.Compare) or len(test.ops) != 1:
        return False
    if not isinstance(test.ops[0], ast.Eq) or len(test.comparators) != 1:
        return False
    left, right = test.left, test.comparators[0]
    pairs = ((left, right), (right, left))
    return any(
        isinstance(name, ast.Name)
        and name.id == "__name__"
        and isinstance(value, ast.Constant)
        and value.value == "__main__"
        for name, value in pairs
    )


def _statements(node: ast.AST) -> Sequence[ast.stmt]:
    if isinstance(node, ast.Module):
        return node.body
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return node.body
    if isinstance(node, ast.If):
        return node.body
    raise TypeError(f"unsupported scope node: {type(node).__name__}")


def _parameters(node: ast.AST) -> tuple[str, ...]:
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return ()
    arguments = node.args
    return tuple(
        argument.arg
        for argument in (
            *arguments.posonlyargs,
            *arguments.args,
            *arguments.kwonlyargs,
        )
    )


def _definition_name(module: str, parents: Sequence[str], name: str) -> str:
    suffix = ".".join((*parents, name))
    return f"{module}.{suffix}" if module else suffix


def _collect_scopes(module: _Module) -> dict[str, Scope]:
    scopes: dict[str, Scope] = {}

    def walk(
        statements: Sequence[ast.stmt], parents: tuple[str, ...]
    ) -> dict[str, str]:
        local: dict[str, str] = {}
        for statement in statements:
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = _definition_name(module.name, parents, statement.name)
                local[statement.name] = name
                child_local = walk(statement.body, (*parents, statement.name))
                scopes[name] = Scope(
                    name=name,
                    module=module.name,
                    path=module.path,
                    node=statement,
                    parameters=_parameters(statement),
                    local_definitions=child_local,
                )
            elif isinstance(statement, ast.ClassDef):
                class_name = _definition_name(module.name, parents, statement.name)
                local[statement.name] = class_name
                walk(statement.body, (*parents, statement.name))
        return local

    top_level = walk(module.tree.body, ())
    scopes[module.module_scope] = Scope(
        name=module.module_scope,
        module=module.name,
        path=module.path,
        node=module.tree,
        parameters=(),
        local_definitions=top_level,
    )
    if module.main_scope is not None:
        main_guard = next(
            statement
            for statement in module.tree.body
            if isinstance(statement, ast.If) and _is_main_guard(statement)
        )
        scopes[module.main_scope] = Scope(
            name=module.main_scope,
            module=module.name,
            path=module.path,
            node=main_guard,
            parameters=(),
            local_definitions={},
        )
    return scopes


def _resolve_import(module: str, imported: str | None, level: int) -> str:
    if level == 0:
        return imported or ""
    package = module.split(".")[:-1]
    keep = len(package) - (level - 1)
    prefix = package[: max(0, keep)]
    if imported:
        prefix.extend(imported.split("."))
    return ".".join(prefix)


def _module_bindings(module: _Module, scope: Scope) -> dict[str, set[str]]:
    bindings: dict[str, set[str]] = {
        local: {qualified} for local, qualified in scope.local_definitions.items()
    }

    def visit(statements: Sequence[ast.stmt]) -> None:
        for statement in statements:
            if isinstance(
                statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ):
                continue
            if isinstance(statement, ast.If) and _is_main_guard(statement):
                continue
            if isinstance(statement, ast.Import):
                for alias in statement.names:
                    local = alias.asname or alias.name.split(".")[0]
                    bindings.setdefault(local, set()).add(alias.name)
            elif isinstance(statement, ast.ImportFrom):
                base = _resolve_import(module.name, statement.module, statement.level)
                for alias in statement.names:
                    if alias.name == "*":
                        continue
                    local = alias.asname or alias.name
                    bindings.setdefault(local, set()).add(f"{base}.{alias.name}")
            elif isinstance(statement, (ast.If, ast.For, ast.While, ast.With, ast.Try)):
                for child in ast.iter_child_nodes(statement):
                    if isinstance(child, ast.stmt):
                        visit((child,))

    visit(_statements(scope.node))

    def static_values(expression: ast.expr) -> set[str]:
        if isinstance(expression, ast.Name):
            return set(bindings.get(expression.id, ()))
        if isinstance(expression, ast.Attribute):
            return {
                f"{base}.{expression.attr}" for base in static_values(expression.value)
            }
        if isinstance(expression, (ast.Tuple, ast.List, ast.Set)):
            values: set[str] = set()
            for item in expression.elts:
                values.update(static_values(item))
            return values
        if isinstance(expression, ast.Dict):
            values = set()
            for value in expression.values:
                values.update(static_values(value))
            return values
        if isinstance(expression, ast.Subscript):
            return static_values(expression.value)
        return set()

    for _iteration in range(len(_statements(scope.node)) + 1):
        changed = False
        for statement in _statements(scope.node):
            if not isinstance(statement, (ast.Assign, ast.AnnAssign)):
                continue
            value = statement.value
            if value is None:
                continue
            values = static_values(value)
            targets = (
                statement.targets
                if isinstance(statement, ast.Assign)
                else (statement.target,)
            )
            for target in targets:
                if not isinstance(target, ast.Name):
                    continue
                old_size = len(bindings.setdefault(target.id, set()))
                bindings[target.id].update(values)
                changed |= len(bindings[target.id]) != old_size
        if not changed:
            break
    return bindings


def _effect_kind(operation: str) -> str | None:
    if operation.startswith("phase_the_first.evidence."):
        return "shared_evidence_boundary"
    if operation in {"subprocess.run", "subprocess.Popen", "subprocess.call"}:
        return "process_spawn"
    if operation in {"torch.save", "torch.serialization.save"}:
        return "checkpoint_or_tensor_write"
    if operation in {"torch.load", "torch.serialization.load"}:
        return "checkpoint_or_tensor_read"
    if operation in {"os.replace", "Path.replace"} or operation.endswith(".replace"):
        return "atomic_replace"
    if operation in {"open", "builtins.open"} or operation.endswith(
        (".open", ".write", ".write_text", ".write_bytes")
    ):
        return "file_write_or_open"
    if operation.endswith(".mkdir"):
        return "directory_write"
    if operation.endswith((".unlink", ".rmdir")):
        return "file_delete"
    lowered = operation.casefold()
    if "checkpoint" in lowered and any(word in lowered for word in ("save", "write")):
        return "checkpoint_write"
    if "checkpoint" in lowered and any(
        word in lowered for word in ("load", "read", "restore")
    ):
        return "checkpoint_read"
    if any(
        word in lowered
        for word in ("write_artifact", "publish_artifact", "write_bundle")
    ):
        return "artifact_publication"
    return None


class _Scanner:
    def __init__(
        self,
        *,
        scope: Scope,
        module: _Module,
        module_bindings: Mapping[str, set[str]],
        scopes: Mapping[str, Scope],
        parameter_values: Mapping[tuple[str, str], set[str]],
        return_values: Mapping[str, set[str]],
    ) -> None:
        self.scope = scope
        self.module = module
        self.scopes = scopes
        self.parameter_values = parameter_values
        self.return_values = return_values
        self.environment = {
            name: set(values) for name, values in module_bindings.items()
        }
        self.environment.update(
            {name: {target} for name, target in scope.local_definitions.items()}
        )
        for parameter in scope.parameters:
            values = set(parameter_values.get((scope.name, parameter), ()))
            if not values and parameter == "self":
                values.add(f"@instance:{scope.name.rsplit('.', 1)[0]}")
            elif not values and parameter == "cls":
                values.add(scope.name.rsplit(".", 1)[0])
            self.environment[parameter] = values
        self.edges: set[Edge] = set()
        self.effects: set[Effect] = set()
        self.opaque_calls: set[Effect] = set()
        self.argument_values: dict[tuple[str, str], set[str]] = defaultdict(set)
        self.returns: set[str] = set()

    def _edge(self, target: str, kind: EdgeKind, node: ast.AST) -> None:
        self.edges.add(
            Edge(
                source=self.scope.name,
                target=target,
                kind=kind,
                path=self.scope.path.as_posix(),
                line=getattr(node, "lineno", 1),
            )
        )

    def _effect(self, kind: str, operation: str, node: ast.AST) -> Effect:
        return Effect(
            source=self.scope.name,
            kind=kind,
            operation=operation,
            path=self.scope.path.as_posix(),
            line=getattr(node, "lineno", 1),
        )

    def _attribute_value(self, base: str, attribute: str) -> str:
        if base.startswith("@opaque-attribute:"):
            return f"@opaque-attribute:{attribute}"
        candidate = f"{base.removeprefix('@instance:')}.{attribute}"
        if candidate in self.scopes or any(
            scope.startswith(f"{candidate}.") for scope in self.scopes
        ):
            return candidate
        if candidate.count(".") <= 6:
            return candidate
        return f"@opaque-attribute:{attribute}"

    def _values(self, expression: ast.expr) -> set[str]:
        if isinstance(expression, ast.Name):
            values = set(self.environment.get(expression.id, ()))
            if not values and expression.id in _BUILTIN_NAMES:
                values.add(f"builtins.{expression.id}")
            for value in values:
                self._edge(value, "reference", expression)
            return values
        if isinstance(expression, ast.Attribute):
            values: set[str] = set()
            for base in self._values(expression.value):
                values.add(self._attribute_value(base, expression.attr))
            for value in values:
                self._edge(value, "reference", expression)
            return values
        if isinstance(expression, (ast.Tuple, ast.List, ast.Set)):
            values: set[str] = set()
            for item in expression.elts:
                values.update(self._values(item))
            return values
        if isinstance(expression, ast.Dict):
            values = set()
            for value in expression.values:
                values.update(self._values(value))
            return values
        if isinstance(expression, ast.Subscript):
            return self._values(expression.value)
        if isinstance(expression, ast.IfExp):
            return self._values(expression.body) | self._values(expression.orelse)
        if isinstance(expression, ast.Call):
            return self._call(expression)
        return set()

    def _call(self, node: ast.Call) -> set[str]:
        targets = self._values(node.func)
        positional = [self._values(argument) for argument in node.args]
        keyword = {
            item.arg: self._values(item.value) for item in node.keywords if item.arg
        }
        if not targets:
            opaque = self._effect("opaque_call", ast.unparse(node.func), node)
            self.opaque_calls.add(opaque)
            return set()
        results: set[str] = set()
        for target in targets:
            self._edge(target, "call", node)
            effect_kind = _effect_kind(target)
            if effect_kind is not None:
                self.effects.add(self._effect(effect_kind, target, node))
            callee = self.scopes.get(target)
            if callee is not None:
                for parameter, values in zip(
                    callee.parameters, positional, strict=False
                ):
                    self.argument_values[(target, parameter)].update(values)
                for parameter, values in keyword.items():
                    if parameter in callee.parameters:
                        self.argument_values[(target, parameter)].update(values)
                results.update(self.return_values.get(target, ()))
            elif any(scope.startswith(f"{target}.") for scope in self.scopes):
                results.add(f"@instance:{target}")
            elif target in {"functools.partial", "partial"} and positional:
                results.update(positional[0])
            else:
                results.add(f"@instance:{target.removeprefix('@instance:')}")
        return results

    def _assign(self, target: ast.expr, values: set[str]) -> None:
        if isinstance(target, ast.Name):
            self.environment.setdefault(target.id, set()).update(values)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for item in target.elts:
                self._assign(item, values)

    def _import(self, statement: ast.Import | ast.ImportFrom) -> None:
        modules: set[str] = set()
        if isinstance(statement, ast.Import):
            modules.update(alias.name for alias in statement.names)
        else:
            modules.add(
                _resolve_import(self.module.name, statement.module, statement.level)
            )
        for imported in modules:
            target = f"{imported}.<module>"
            if target in self.scopes:
                self._edge(target, "module_init", statement)

    def _scan_statements(self, statements: Sequence[ast.stmt]) -> None:
        for statement in statements:
            if isinstance(
                statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ):
                continue
            if isinstance(statement, ast.If) and _is_main_guard(statement):
                continue
            if isinstance(statement, (ast.Import, ast.ImportFrom)):
                self._import(statement)
            elif isinstance(statement, ast.Assign):
                values = self._values(statement.value)
                for target in statement.targets:
                    self._assign(target, values)
            elif isinstance(statement, ast.AnnAssign) and statement.value is not None:
                self._assign(statement.target, self._values(statement.value))
            elif isinstance(statement, (ast.AugAssign, ast.Expr)):
                self._values(statement.value)
            elif isinstance(statement, ast.Return) and statement.value is not None:
                self.returns.update(self._values(statement.value))
            elif isinstance(statement, ast.If):
                self._values(statement.test)
                self._scan_statements(statement.body)
                self._scan_statements(statement.orelse)
            elif isinstance(statement, (ast.For, ast.AsyncFor)):
                self._values(statement.iter)
                self._scan_statements(statement.body)
                self._scan_statements(statement.orelse)
            elif isinstance(statement, ast.While):
                self._values(statement.test)
                self._scan_statements(statement.body)
                self._scan_statements(statement.orelse)
            elif isinstance(statement, (ast.With, ast.AsyncWith)):
                for item in statement.items:
                    values = self._values(item.context_expr)
                    if item.optional_vars is not None:
                        self._assign(item.optional_vars, values)
                self._scan_statements(statement.body)
            elif isinstance(statement, (ast.Try, ast.TryStar)):
                self._scan_statements(statement.body)
                for handler in statement.handlers:
                    self._scan_statements(handler.body)
                self._scan_statements(statement.orelse)
                self._scan_statements(statement.finalbody)
            elif isinstance(statement, ast.Match):
                self._values(statement.subject)
                for case in statement.cases:
                    if case.guard is not None:
                        self._values(case.guard)
                    self._scan_statements(case.body)
            elif isinstance(statement, (ast.Raise, ast.Assert)):
                for child in ast.iter_child_nodes(statement):
                    if isinstance(child, ast.expr):
                        self._values(child)

    def scan(self) -> None:
        self._scan_statements(_statements(self.scope.node))


def analyze_repository(
    repo_root: Path,
    *,
    source_roots: Sequence[Path],
    console_scripts: Mapping[str, str] | None = None,
) -> AnalysisResult:
    """Analyze Python files under *source_roots* without importing them."""
    resolved_root = repo_root.resolve()
    python_paths = sorted(
        {
            path.resolve()
            for source_root in source_roots
            for path in source_root.resolve().rglob("*.py")
            if ".venv" not in path.parts and "__pycache__" not in path.parts
        }
    )
    modules: dict[str, _Module] = {}
    for path in python_paths:
        name = _module_name(resolved_root, path)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        main_scope = (
            f"{name}.<main>"
            if any(
                isinstance(node, ast.If) and _is_main_guard(node) for node in tree.body
            )
            else None
        )
        modules[name] = _Module(
            name=name,
            path=path.relative_to(resolved_root),
            tree=tree,
            module_scope=f"{name}.<module>",
            main_scope=main_scope,
        )

    scopes: dict[str, Scope] = {}
    for module in modules.values():
        scopes.update(_collect_scopes(module))
    bindings = {
        module.name: _module_bindings(module, scopes[module.module_scope])
        for module in modules.values()
    }

    parameter_values: dict[tuple[str, str], set[str]] = defaultdict(set)
    return_values: dict[str, set[str]] = defaultdict(set)
    edges: set[Edge] = set()
    effects: set[Effect] = set()
    opaque_calls: set[Effect] = set()
    callers: dict[str, set[str]] = defaultdict(set)
    queue = deque(scopes)
    queued = set(scopes)
    scope_evaluations = 0
    evaluation_limit = max(1, len(scopes) * 32)

    def enqueue(scope_name: str) -> None:
        if scope_name not in queued:
            queued.add(scope_name)
            queue.append(scope_name)

    while queue and scope_evaluations < evaluation_limit:
        scope_name = queue.popleft()
        queued.remove(scope_name)
        scope = scopes[scope_name]
        scope_evaluations += 1
        scanner = _Scanner(
            scope=scope,
            module=modules[scope.module],
            module_bindings=bindings[scope.module],
            scopes=scopes,
            parameter_values=parameter_values,
            return_values=return_values,
        )
        scanner.scan()
        edges.update(scanner.edges)
        effects.update(scanner.effects)
        opaque_calls.update(scanner.opaque_calls)
        for edge in scanner.edges:
            if edge.kind == "call" and edge.target in scopes:
                callers[edge.target].add(scope_name)
        for key, values in scanner.argument_values.items():
            old_size = len(parameter_values[key])
            parameter_values[key].update(values)
            if len(parameter_values[key]) != old_size:
                enqueue(key[0])
        old_size = len(return_values[scope_name])
        return_values[scope_name].update(scanner.returns)
        if len(return_values[scope_name]) != old_size:
            for caller in callers[scope_name]:
                enqueue(caller)

    roots = {
        module.main_scope
        for module in modules.values()
        if module.main_scope is not None
    }
    for target in (console_scripts or {}).values():
        normalized = target.split(":", 1)
        if len(normalized) == 2:
            roots.add(f"{normalized[0]}.{normalized[1]}")
    return AnalysisResult(
        scopes=scopes,
        roots=tuple(sorted(root for root in roots if root in scopes)),
        edges=tuple(sorted(edges)),
        effects=tuple(sorted(effects)),
        opaque_calls=tuple(sorted(opaque_calls)),
        scope_evaluations=scope_evaluations,
        fixed_point_converged=not queue,
    )


def iter_cross_module_edges(result: AnalysisResult) -> Iterator[Edge]:
    """Yield resolved edges whose source and target modules differ."""
    scope_modules = {name: scope.module for name, scope in result.scopes.items()}
    for edge in result.edges:
        source_module = scope_modules.get(edge.source)
        target_scope = result.scopes.get(edge.target)
        if (
            source_module is not None
            and target_scope is not None
            and source_module != target_scope.module
        ):
            yield edge


def roots_with_effect(result: AnalysisResult, effect_kind: str) -> frozenset[str]:
    """Return roots from which at least one effect of *effect_kind* executes."""
    return frozenset(
        root
        for root in result.roots
        if any(
            effect.kind == effect_kind for effect in result.effects_reachable_from(root)
        )
    )


def source_roots_that_exist(repo_root: Path, names: Iterable[str]) -> tuple[Path, ...]:
    """Resolve declared source-root names and retain existing directories."""
    return tuple(path for name in names if (path := repo_root / name).is_dir())
