"""Plan and execute content-witnessed checkpoint trajectory thinning.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import sys
import tempfile
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import cast
from zoneinfo import ZoneInfo

AUTHOR = "Carter Schonwald"
SCHEMA = "checkpoint-retention-manifest-v1"
RECEIPT_SCHEMA = "checkpoint-retention-receipt-v1"
ROOT_NAMES = ("runs", "logs")
STEP_PATTERN = re.compile(r"^(?:(?P<prefix>.+)\.)?step-(?P<step>[0-9]+)$")
MANIFEST_HASH_PATTERN = re.compile(r"_(?P<digest>[0-9a-f]{12})\.json$")
HASH_CHUNK_BYTES = 8 * 1024 * 1024


@dataclass(frozen=True)
class Checkpoint:
    path: Path
    relative_path: str
    size_bytes: int
    mtime_ns: int
    group: str | None
    step: int | None


@dataclass(frozen=True)
class RetentionPlan:
    repo_root: Path
    checkpoints: tuple[Checkpoint, ...]
    keep_reasons: dict[str, tuple[str, ...]]
    delete_paths: tuple[str, ...]
    trajectories: tuple[dict[str, object], ...]

    @property
    def keep_paths(self) -> tuple[str, ...]:
        return tuple(sorted(self.keep_reasons))


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _resolve_repo_root(raw_root: str | Path) -> Path:
    root = Path(raw_root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"repository root is not a directory: {root}")
    return root


def _checkpoint_roots(repo_root: Path) -> tuple[Path, ...]:
    roots: list[Path] = []
    for name in ROOT_NAMES:
        candidate = (repo_root / name).resolve()
        if candidate.exists():
            if not candidate.is_dir():
                raise ValueError(f"checkpoint root is not a directory: {candidate}")
            roots.append(candidate)
    return tuple(roots)


def _scan_checkpoints(repo_root: Path) -> tuple[Checkpoint, ...]:
    roots = _checkpoint_roots(repo_root)
    checkpoints: list[Checkpoint] = []
    seen: set[str] = set()
    for root in roots:
        for candidate in root.rglob("*.pt"):
            if candidate.is_symlink():
                raise ValueError(f"refusing symbolic-link checkpoint: {candidate}")
            if not candidate.is_file():
                continue
            resolved = candidate.resolve(strict=True)
            if not _is_within(resolved, root):
                raise ValueError(f"checkpoint escaped declared root: {candidate}")
            relative = resolved.relative_to(repo_root).as_posix()
            folded = relative.casefold()
            if folded in seen:
                raise ValueError(f"case-insensitive duplicate checkpoint: {relative}")
            seen.add(folded)
            stat = resolved.stat()
            match = STEP_PATTERN.fullmatch(resolved.stem)
            if match is None:
                group = None
                step = None
            else:
                prefix = match.group("prefix")
                parent = resolved.parent.relative_to(repo_root).as_posix()
                group = f"{parent}/{prefix or '<directory-trajectory>'}"
                step = int(match.group("step"))
            checkpoints.append(
                Checkpoint(
                    path=resolved,
                    relative_path=relative,
                    size_bytes=stat.st_size,
                    mtime_ns=stat.st_mtime_ns,
                    group=group,
                    step=step,
                )
            )
    return tuple(sorted(checkpoints, key=lambda item: item.relative_path.casefold()))


def _powers_of_ten_through(maximum: int) -> tuple[int, ...]:
    milestones: list[int] = []
    value = 1
    while value <= maximum:
        milestones.append(value)
        value *= 10
    return tuple(milestones)


def build_plan(raw_root: str | Path) -> RetentionPlan:
    repo_root = _resolve_repo_root(raw_root)
    checkpoints = _scan_checkpoints(repo_root)
    groups: dict[str, list[Checkpoint]] = defaultdict(list)
    plain: list[Checkpoint] = []
    by_relative = {item.relative_path: item for item in checkpoints}
    for checkpoint in checkpoints:
        if checkpoint.group is None:
            plain.append(checkpoint)
        else:
            groups[checkpoint.group].append(checkpoint)

    terminals: dict[str, Checkpoint] = {}
    standalone: list[Checkpoint] = []
    for checkpoint in plain:
        parent = checkpoint.path.parent.relative_to(repo_root).as_posix()
        possible_group = f"{parent}/{checkpoint.path.stem}"
        if possible_group in groups:
            if possible_group in terminals:
                raise ValueError(f"multiple terminal checkpoints: {possible_group}")
            terminals[possible_group] = checkpoint
        else:
            standalone.append(checkpoint)

    keep: dict[str, set[str]] = defaultdict(set)
    trajectories: list[dict[str, object]] = []
    for checkpoint in standalone:
        keep[checkpoint.relative_path].add("standalone_checkpoint")

    for group, members in sorted(groups.items()):
        ordered = sorted(members, key=lambda item: cast(int, item.step))
        steps = [cast(int, item.step) for item in ordered]
        if len(steps) != len(set(steps)):
            raise ValueError(f"duplicate step within trajectory: {group}")
        milestone_choices: dict[str, int] = {}
        for milestone in _powers_of_ten_through(steps[-1]):
            eligible = [item for item in ordered if cast(int, item.step) <= milestone]
            if not eligible:
                continue
            chosen = eligible[-1]
            keep[chosen.relative_path].add(f"latest_at_or_below_{milestone}")
            milestone_choices[str(milestone)] = cast(int, chosen.step)

        terminal = terminals.get(group)
        if terminal is not None:
            keep[terminal.relative_path].add("terminal_checkpoint")
            final_path = terminal.relative_path
            final_kind = "terminal_checkpoint"
        else:
            final = ordered[-1]
            keep[final.relative_path].add("highest_numbered_final_available")
            final_path = final.relative_path
            final_kind = "highest_numbered_final_available"

        trajectories.append(
            {
                "group": group,
                "numbered_checkpoint_count": len(ordered),
                "minimum_step": steps[0],
                "maximum_step": steps[-1],
                "milestone_choices": milestone_choices,
                "final_kind": final_kind,
                "final_path": final_path,
            }
        )

    keep_paths = set(keep)
    delete_paths = tuple(
        sorted(
            item.relative_path
            for item in checkpoints
            if item.relative_path not in keep_paths
        )
    )
    if keep_paths | set(delete_paths) != set(by_relative):
        raise AssertionError(
            "retention partition does not cover the checkpoint inventory"
        )
    if keep_paths & set(delete_paths):
        raise AssertionError("retention partition overlaps")
    for relative in delete_paths:
        checkpoint = by_relative[relative]
        if checkpoint.step is None or checkpoint.group is None:
            raise AssertionError(
                f"standalone checkpoint selected for deletion: {relative}"
            )

    return RetentionPlan(
        repo_root=repo_root,
        checkpoints=checkpoints,
        keep_reasons={
            relative: tuple(sorted(reasons)) for relative, reasons in keep.items()
        },
        delete_paths=delete_paths,
        trajectories=tuple(trajectories),
    )


def _summary(plan: RetentionPlan) -> dict[str, int]:
    by_relative = {item.relative_path: item for item in plan.checkpoints}
    keep_bytes = sum(by_relative[path].size_bytes for path in plan.keep_paths)
    delete_bytes = sum(by_relative[path].size_bytes for path in plan.delete_paths)
    return {
        "checkpoint_count": len(plan.checkpoints),
        "checkpoint_bytes": keep_bytes + delete_bytes,
        "trajectory_count": len(plan.trajectories),
        "keep_count": len(plan.keep_paths),
        "keep_bytes": keep_bytes,
        "delete_count": len(plan.delete_paths),
        "delete_bytes": delete_bytes,
    }


def _sha3_file(path: Path) -> str:
    digest = hashlib.sha3_256()
    with path.open("rb") as source:
        while chunk := source.read(HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_content_named_json(
    output_dir: Path, description: str, payload: dict[str, object]
) -> tuple[Path, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    serialized = (
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    digest = hashlib.sha3_256(serialized).hexdigest()
    stamp = datetime.now(ZoneInfo("America/New_York")).strftime("%Y%m%dT%H%M%SNYC")
    final = output_dir / f"{description}_v1_{stamp}_{digest[:12]}.json"
    if final.exists():
        raise FileExistsError(f"refusing to replace existing artifact: {final}")
    temporary = output_dir / f".{final.name}.{uuid.uuid4().hex}.partial"
    try:
        with temporary.open("xb") as target:
            target.write(serialized)
            target.flush()
            os.fsync(target.fileno())
        os.rename(temporary, final)
    finally:
        if temporary.exists():
            temporary.unlink()
    return final, digest


def write_manifest(plan: RetentionPlan, output_dir: Path) -> tuple[Path, str]:
    by_relative = {item.relative_path: item for item in plan.checkpoints}
    hashes: dict[str, str] = {}
    total_bytes = sum(item.size_bytes for item in plan.checkpoints)
    hashed_bytes = 0
    last_report = time.monotonic()
    for index, checkpoint in enumerate(plan.checkpoints, start=1):
        digest = _sha3_file(checkpoint.path)
        after = checkpoint.path.stat()
        if (
            after.st_size != checkpoint.size_bytes
            or after.st_mtime_ns != checkpoint.mtime_ns
        ):
            raise RuntimeError(f"checkpoint changed while hashing: {checkpoint.path}")
        hashes[checkpoint.relative_path] = digest
        hashed_bytes += checkpoint.size_bytes
        now = time.monotonic()
        if now - last_report >= 10 or index == len(plan.checkpoints):
            percent = 100.0 if total_bytes == 0 else 100.0 * hashed_bytes / total_bytes
            print(
                f"hashed {index}/{len(plan.checkpoints)} files; "
                f"{hashed_bytes}/{total_bytes} bytes ({percent:.1f}%)",
                flush=True,
            )
            last_report = now

    def record(relative: str, reasons: tuple[str, ...]) -> dict[str, object]:
        checkpoint = by_relative[relative]
        return {
            "relative_path": relative,
            "size_bytes": checkpoint.size_bytes,
            "mtime_ns": checkpoint.mtime_ns,
            "sha3_256": hashes[relative],
            "group": checkpoint.group,
            "step": checkpoint.step,
            "reasons": list(reasons),
        }

    payload: dict[str, object] = {
        "schema": SCHEMA,
        "author": AUTHOR,
        "created_at": datetime.now(ZoneInfo("America/New_York")).isoformat(),
        "repo_root": str(plan.repo_root),
        "roots": list(ROOT_NAMES),
        "policy": {
            "numbered_milestones": (
                "For each logical run, retain the latest checkpoint at or below "
                "every power-of-ten step milestone reached by that run."
            ),
            "final": (
                "Retain the unnumbered terminal checkpoint; when absent, retain "
                "the highest numbered checkpoint as final available state."
            ),
            "standalone": "Retain checkpoints without numbered trajectory siblings.",
        },
        "authorization": (
            "Carter Schonwald explicitly confirmed this retention rule on "
            "2026-08-16 before deletion."
        ),
        "source_tool": {
            "path": str(Path(__file__).resolve()),
            "sha3_256": _sha3_file(Path(__file__).resolve()),
        },
        "runtime": {
            "python": sys.version,
            "platform": platform.platform(),
            "argv": sys.argv,
        },
        "summary": _summary(plan),
        "trajectories": list(plan.trajectories),
        "keep": [record(path, plan.keep_reasons[path]) for path in plan.keep_paths],
        "delete": [record(path, ()) for path in plan.delete_paths],
    }
    return _atomic_content_named_json(
        output_dir.resolve(), "checkpoint_prune_manifest", payload
    )


def _load_manifest(path: Path) -> tuple[dict[str, object], str]:
    raw = path.read_bytes()
    digest = hashlib.sha3_256(raw).hexdigest()
    match = MANIFEST_HASH_PATTERN.search(path.name)
    if match is None or match.group("digest") != digest[:12]:
        raise ValueError(f"manifest filename/content hash mismatch: {path}")
    loaded = json.loads(raw)
    if not isinstance(loaded, dict):
        raise TypeError("manifest root must be an object")
    manifest = cast(dict[str, object], loaded)
    if manifest.get("schema") != SCHEMA:
        raise ValueError(f"unsupported manifest schema: {manifest.get('schema')}")
    return manifest, digest


def _manifest_records(manifest: dict[str, object], key: str) -> list[dict[str, object]]:
    raw_records = manifest.get(key)
    if not isinstance(raw_records, list):
        raise TypeError(f"manifest {key!r} must be a list")
    records: list[dict[str, object]] = []
    for raw_record in cast(list[object], raw_records):
        if not isinstance(raw_record, dict):
            raise TypeError(f"manifest {key!r} contains a non-object")
        records.append(cast(dict[str, object], raw_record))
    return records


def _record_path(record: dict[str, object]) -> str:
    value = record.get("relative_path")
    if not isinstance(value, str):
        raise TypeError("manifest record has no string relative_path")
    return value


def _record_int(record: dict[str, object], key: str) -> int:
    value = record.get(key)
    if not isinstance(value, int):
        raise TypeError(f"manifest record {key!r} is not an integer")
    return value


def _record_digest(record: dict[str, object]) -> str:
    value = record.get("sha3_256")
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise TypeError("manifest record has no valid SHA3-256 digest")
    return value


def _validate_safe_manifest_path(repo_root: Path, relative: str) -> Path:
    relative_path = Path(relative)
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise ValueError(f"unsafe relative checkpoint path: {relative}")
    resolved = (repo_root / relative_path).resolve()
    allowed_roots = _checkpoint_roots(repo_root)
    if not any(_is_within(resolved, root) for root in allowed_roots):
        raise ValueError(f"checkpoint path is outside runs/logs: {relative}")
    if resolved.suffix.casefold() != ".pt":
        raise ValueError(f"checkpoint path is not a .pt file: {relative}")
    return resolved


def execute_manifest(
    raw_root: str | Path,
    manifest_path: Path,
    confirm_count: int,
    confirm_bytes: int,
) -> tuple[Path, str]:
    repo_root = _resolve_repo_root(raw_root)
    manifest_path = manifest_path.resolve(strict=True)
    manifest, manifest_digest = _load_manifest(manifest_path)
    if manifest.get("repo_root") != str(repo_root):
        raise ValueError("manifest repository root does not match execution root")
    source_tool = manifest.get("source_tool")
    if not isinstance(source_tool, dict):
        raise TypeError("manifest source_tool must be an object")
    source_digest = cast(dict[str, object], source_tool).get("sha3_256")
    if source_digest != _sha3_file(Path(__file__).resolve()):
        raise ValueError("executing tool does not match manifest source tool")

    keep_records = _manifest_records(manifest, "keep")
    delete_records = _manifest_records(manifest, "delete")
    delete_bytes = sum(_record_int(record, "size_bytes") for record in delete_records)
    if len(delete_records) != confirm_count or delete_bytes != confirm_bytes:
        raise ValueError(
            "explicit deletion confirmation does not match manifest: "
            f"manifest={len(delete_records)} files/{delete_bytes} bytes, "
            f"confirmation={confirm_count} files/{confirm_bytes} bytes"
        )

    fresh_plan = build_plan(repo_root)
    manifest_keep = {_record_path(record) for record in keep_records}
    manifest_delete = {_record_path(record) for record in delete_records}
    if set(fresh_plan.keep_paths) != manifest_keep:
        raise RuntimeError("current keep classification differs from manifest")
    if set(fresh_plan.delete_paths) != manifest_delete:
        raise RuntimeError("current delete classification differs from manifest")
    if manifest_keep & manifest_delete:
        raise RuntimeError("manifest keep/delete sets overlap")

    all_records = keep_records + delete_records
    for record in all_records:
        relative = _record_path(record)
        path = _validate_safe_manifest_path(repo_root, relative)
        if path.is_symlink() or not path.is_file():
            raise RuntimeError(
                f"checkpoint is missing or not a regular file: {relative}"
            )
        stat = path.stat()
        if stat.st_size != _record_int(record, "size_bytes"):
            raise RuntimeError(f"checkpoint size changed after manifest: {relative}")
        if stat.st_mtime_ns != _record_int(record, "mtime_ns"):
            raise RuntimeError(f"checkpoint mtime changed after manifest: {relative}")

    deleted: list[str] = []
    deleted_bytes = 0
    started = datetime.now(ZoneInfo("America/New_York")).isoformat()
    last_report = time.monotonic()
    failure: str | None = None
    try:
        for index, record in enumerate(delete_records, start=1):
            relative = _record_path(record)
            path = _validate_safe_manifest_path(repo_root, relative)
            actual_digest = _sha3_file(path)
            if actual_digest != _record_digest(record):
                raise RuntimeError(
                    f"checkpoint content changed after manifest: {relative}"
                )
            size = _record_int(record, "size_bytes")
            path.unlink()
            if path.exists():
                raise RuntimeError(f"checkpoint still exists after unlink: {relative}")
            deleted.append(relative)
            deleted_bytes += size
            now = time.monotonic()
            if now - last_report >= 10 or index == len(delete_records):
                print(
                    f"deleted {index}/{len(delete_records)} files; "
                    f"{deleted_bytes}/{delete_bytes} bytes",
                    flush=True,
                )
                last_report = now
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        failure = f"{type(error).__name__}: {error}"

    receipt: dict[str, object] = {
        "schema": RECEIPT_SCHEMA,
        "author": AUTHOR,
        "started_at": started,
        "finished_at": datetime.now(ZoneInfo("America/New_York")).isoformat(),
        "repo_root": str(repo_root),
        "manifest_path": str(manifest_path),
        "manifest_sha3_256": manifest_digest,
        "status": "failed" if failure is not None else "complete",
        "deleted_count": len(deleted),
        "deleted_bytes": deleted_bytes,
        "expected_delete_count": len(delete_records),
        "expected_delete_bytes": delete_bytes,
        "failure": failure,
    }

    if failure is None:
        post = _scan_checkpoints(repo_root)
        post_paths = {item.relative_path for item in post}
        if post_paths != manifest_keep:
            receipt["status"] = "failed"
            receipt["failure"] = (
                "post-delete inventory does not equal manifest keep set"
            )
            failure = cast(str, receipt["failure"])
        else:
            keep_by_path = {_record_path(record): record for record in keep_records}
            for index, checkpoint in enumerate(post, start=1):
                expected = _record_digest(keep_by_path[checkpoint.relative_path])
                if _sha3_file(checkpoint.path) != expected:
                    receipt["status"] = "failed"
                    failure = (
                        f"retained checkpoint hash mismatch: {checkpoint.relative_path}"
                    )
                    receipt["failure"] = failure
                    break
                if index % 20 == 0 or index == len(post):
                    print(
                        f"verified {index}/{len(post)} retained checkpoint hashes",
                        flush=True,
                    )
            receipt["post_checkpoint_count"] = len(post)
            receipt["post_checkpoint_bytes"] = sum(item.size_bytes for item in post)

    receipt_path, receipt_digest = _atomic_content_named_json(
        manifest_path.parent, "checkpoint_prune_receipt", receipt
    )
    if failure is not None:
        raise RuntimeError(
            f"checkpoint deletion failed; receipt={receipt_path}; failure={failure}"
        )
    return receipt_path, receipt_digest


def _write_test_file(path: Path, label: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((label * 17).encode("utf-8"))


def self_test() -> None:
    with tempfile.TemporaryDirectory(prefix="checkpoint-retention-") as temporary:
        repo = Path(temporary) / "repo"
        output = repo / "deliverables"
        for step in (1, 2, 10, 11, 91, 108):
            _write_test_file(repo / "runs" / f"alpha.step-{step:06d}.pt", str(step))
        _write_test_file(repo / "runs" / "alpha.pt", "terminal")
        for step in (1, 8, 11, 91, 108):
            _write_test_file(repo / "runs" / "beta" / f"step-{step:06d}.pt", str(step))
        _write_test_file(repo / "runs" / "standalone.pt", "standalone")
        plan = build_plan(repo)
        expected_keep = {
            "runs/alpha.pt",
            "runs/alpha.step-000001.pt",
            "runs/alpha.step-000010.pt",
            "runs/alpha.step-000091.pt",
            "runs/beta/step-000001.pt",
            "runs/beta/step-000008.pt",
            "runs/beta/step-000091.pt",
            "runs/beta/step-000108.pt",
            "runs/standalone.pt",
        }
        if set(plan.keep_paths) != expected_keep:
            raise AssertionError(
                f"self-test keep mismatch: {set(plan.keep_paths) ^ expected_keep}"
            )
        manifest_path, _ = write_manifest(plan, output)
        summary = _summary(plan)
        execute_manifest(
            repo,
            manifest_path,
            summary["delete_count"],
            summary["delete_bytes"],
        )
        remaining = {item.relative_path for item in _scan_checkpoints(repo)}
        if remaining != expected_keep:
            raise AssertionError("self-test post-delete inventory mismatch")
    print("checkpoint retention self-test passed", flush=True)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser("inspect")
    inspect_parser.add_argument("--repo-root", type=Path, required=True)

    manifest_parser = subparsers.add_parser("manifest")
    manifest_parser.add_argument("--repo-root", type=Path, required=True)
    manifest_parser.add_argument("--output-dir", type=Path, required=True)

    execute_parser = subparsers.add_parser("execute")
    execute_parser.add_argument("--repo-root", type=Path, required=True)
    execute_parser.add_argument("--manifest", type=Path, required=True)
    execute_parser.add_argument("--confirm-count", type=int, required=True)
    execute_parser.add_argument("--confirm-bytes", type=int, required=True)

    subparsers.add_parser("self-test")
    return parser


def main() -> None:
    args = _parser().parse_args()
    command = cast(str, args.command)
    if command == "inspect":
        plan = build_plan(cast(Path, args.repo_root))
        print(json.dumps(_summary(plan), sort_keys=True), flush=True)
        return
    if command == "manifest":
        plan = build_plan(cast(Path, args.repo_root))
        manifest_path, digest = write_manifest(plan, cast(Path, args.output_dir))
        print(
            json.dumps(
                {
                    "manifest": str(manifest_path),
                    "sha3_256": digest,
                    "summary": _summary(plan),
                },
                sort_keys=True,
            ),
            flush=True,
        )
        return
    if command == "execute":
        receipt_path, digest = execute_manifest(
            cast(Path, args.repo_root),
            cast(Path, args.manifest),
            cast(int, args.confirm_count),
            cast(int, args.confirm_bytes),
        )
        print(
            json.dumps(
                {"receipt": str(receipt_path), "sha3_256": digest},
                sort_keys=True,
            ),
            flush=True,
        )
        return
    if command == "self-test":
        self_test()
        return
    raise AssertionError(f"unhandled command: {command}")


if __name__ == "__main__":
    main()
