"""Content-addressed evidence artifacts and deterministic source bundles.

Author: Carter Schonwald
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo
from zoneinfo import ZoneInfo

from .source import SourceClosure

_NYC = ZoneInfo("America/New_York")
_DESCRIPTION = re.compile(r"[a-z0-9][a-z0-9_]*\Z")
_CONTENT_NAME = re.compile(
    r".+_v(?P<version>[1-9][0-9]*)_"
    r"(?P<stamp>[0-9]{8}T[0-9]{6}NYC)_"
    r"(?P<prefix>[0-9a-f]{12})(?P<suffix>\.[A-Za-z0-9._-]+)\Z"
)


def sha3_bytes(payload: bytes) -> str:
    return hashlib.sha3_256(payload).hexdigest()


def sha3_file(path: Path) -> str:
    digest = hashlib.sha3_256()
    with path.open("rb") as stream:
        while block := stream.read(4 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def canonical_json_bytes(value: object) -> bytes:
    return (
        json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")


def timestamp_nyc() -> str:
    return datetime.now(_NYC).strftime("%Y%m%dT%H%M%SNYC")


def content_addressed_path(
    output_root: Path,
    *,
    description: str,
    format_version: int,
    stamp: str,
    payload: bytes,
    suffix: str,
) -> Path:
    if _DESCRIPTION.fullmatch(description) is None:
        raise ValueError("artifact description must use lowercase words/underscores")
    if format_version < 1:
        raise ValueError("artifact format version must be positive")
    if (
        len(stamp) != 18
        or stamp[8] != "T"
        or not stamp.endswith("NYC")
        or not (stamp[:8] + stamp[9:15]).isdigit()
    ):
        raise ValueError("artifact timestamp must be YYYYMMDDTHHMMSSNYC")
    if not suffix.startswith(".") or "/" in suffix or "\\" in suffix:
        raise ValueError("artifact suffix must be a filename extension")
    return output_root / (
        f"{description}_v{format_version}_{stamp}_{sha3_bytes(payload)[:12]}{suffix}"
    )


def require_content_addressed_name(path: Path, payload: bytes) -> None:
    match = _CONTENT_NAME.fullmatch(path.name)
    if match is None:
        raise ValueError(f"artifact filename is not content-addressed: {path.name}")
    if match.group("prefix") != sha3_bytes(payload)[:12]:
        raise ValueError(f"artifact filename digest differs: {path.name}")


def atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".partial",
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


@dataclass(frozen=True, slots=True)
class SourceSnapshot:
    repository_path: str
    artifact_path: Path
    sha3_256: str
    size_bytes: int

    def payload(self) -> dict[str, str | int]:
        return {
            "repository_path": self.repository_path,
            "artifact_filename": self.artifact_path.name,
            "sha3_256": self.sha3_256,
            "size_bytes": self.size_bytes,
        }


def snapshot_source_closure(
    output_root: Path,
    repository_root: Path,
    closure: SourceClosure,
    *,
    description_prefix: str,
    format_version: int,
    stamp: str,
) -> tuple[SourceSnapshot, ...]:
    root = repository_root.resolve(strict=True)
    snapshots: list[SourceSnapshot] = []
    artifact_names: set[str] = set()
    for binding in closure.files:
        source = (root / PurePosixPath(binding.path)).resolve(strict=True)
        if not source.is_relative_to(root) or not source.is_file():
            raise ValueError(
                f"source closure path is not a repository file: {binding.path}"
            )
        payload = source.read_bytes()
        if (
            len(payload) != binding.size_bytes
            or sha3_bytes(payload) != binding.sha3_256
        ):
            raise RuntimeError(f"causal source changed before snapshot: {binding.path}")
        relative = PurePosixPath(binding.path)
        stem = re.sub(
            r"[^a-z0-9]+",
            "_",
            relative.with_suffix("").as_posix().lower(),
        ).strip("_")
        artifact = content_addressed_path(
            output_root,
            description=f"{description_prefix}_{stem}",
            format_version=format_version,
            stamp=stamp,
            payload=payload,
            suffix=relative.suffix or ".source",
        )
        if artifact.name in artifact_names:
            raise ValueError(f"source snapshot filename collision: {artifact.name}")
        artifact_names.add(artifact.name)
        atomic_write(artifact, payload)
        snapshots.append(
            SourceSnapshot(
                repository_path=binding.path,
                artifact_path=artifact,
                sha3_256=binding.sha3_256,
                size_bytes=binding.size_bytes,
            )
        )
    return tuple(snapshots)


@dataclass(frozen=True, slots=True)
class BundleMember:
    archive_path: str
    payload: bytes


def _checked_archive_path(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if (
        not value
        or "\\" in value
        or path.is_absolute()
        or ".." in path.parts
        or any(not part for part in path.parts)
        or path.as_posix() != value
    ):
        raise ValueError(f"unsafe evidence-bundle member path: {value!r}")
    return path


def deterministic_zip_bytes(members: Iterable[BundleMember]) -> bytes:
    by_name: dict[str, bytes] = {}
    for member in members:
        normalized = _checked_archive_path(member.archive_path).as_posix()
        if normalized in by_name:
            raise ValueError(f"duplicate evidence-bundle member: {normalized}")
        by_name[normalized] = member.payload
    if not by_name:
        raise ValueError("evidence bundle must contain at least one member")

    output = io.BytesIO()
    with ZipFile(output, "w", compression=ZIP_DEFLATED, compresslevel=9) as archive:
        for name, payload in sorted(by_name.items()):
            info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, payload, compresslevel=9)
    return output.getvalue()


def write_bundle(
    output_root: Path,
    *,
    description: str,
    format_version: int,
    stamp: str,
    members: Iterable[BundleMember],
) -> Path:
    payload = deterministic_zip_bytes(members)
    target = content_addressed_path(
        output_root,
        description=description,
        format_version=format_version,
        stamp=stamp,
        payload=payload,
        suffix=".zip",
    )
    atomic_write(target, payload)
    return target


def read_bundle(
    path: Path,
    *,
    maximum_members: int,
    maximum_total_uncompressed_bytes: int,
) -> dict[str, bytes]:
    if maximum_members < 1 or maximum_total_uncompressed_bytes < 1:
        raise ValueError("bundle limits must be positive")
    payload = path.read_bytes()
    require_content_addressed_name(path, payload)
    with ZipFile(io.BytesIO(payload)) as archive:
        infos = archive.infolist()
        if not infos or len(infos) > maximum_members:
            raise ValueError("evidence bundle member count exceeds admission limit")
        names: set[str] = set()
        total_size = 0
        for info in infos:
            name = _checked_archive_path(info.filename).as_posix()
            if name in names:
                raise ValueError(f"duplicate evidence-bundle member: {name}")
            names.add(name)
            if info.is_dir():
                raise ValueError(f"evidence bundle contains a directory entry: {name}")
            total_size += info.file_size
            if total_size > maximum_total_uncompressed_bytes:
                raise ValueError("evidence bundle exceeds uncompressed-size limit")
        damaged = archive.testzip()
        if damaged is not None:
            raise ValueError(f"evidence bundle CRC failure: {damaged}")
        return {info.filename: archive.read(info) for info in infos}
