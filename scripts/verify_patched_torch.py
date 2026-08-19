"""Verify Carter's patched Torch wheel or installed runtime fail-closed.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import ast
import base64
import csv
import hashlib
import importlib
import json
import os
import sys
import tomllib
from email.parser import Parser
from importlib.metadata import distribution as package_distribution
from importlib.metadata import version as package_version
from pathlib import Path, PurePosixPath
from typing import Protocol, cast
from urllib.parse import unquote, urlsplit
from zipfile import ZipFile


class _TorchVersion(Protocol):
    git_version: str
    cuda: str


class _TorchCuda(Protocol):
    def is_available(self) -> bool: ...

    def get_device_name(self) -> str: ...


class _TorchModule(Protocol):
    __version__: str
    __file__: str
    version: _TorchVersion
    cuda: _TorchCuda

    def set_num_threads(self, threads: int) -> None: ...

    def get_num_threads(self) -> int: ...


def _required_string(
    record: dict[str, object], key: str, *, context: str = "manifest"
) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value:
        raise TypeError(f"{context} {key} must be a nonempty string")
    return value


def _required_integer(
    record: dict[str, object], key: str, *, context: str = "manifest"
) -> int:
    value = record.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{context} {key} must be an integer")
    return value


def _required_table(
    record: dict[str, object], key: str, *, context: str
) -> dict[str, object]:
    value = record.get(key)
    if not isinstance(value, dict):
        raise TypeError(f"{context} {key} must be a table")
    return cast(dict[str, object], value)


def _load_toml(path: Path) -> dict[str, object]:
    with path.open("rb") as stream:
        return cast(dict[str, object], tomllib.load(stream))


def load_manifest(path: Path) -> dict[str, object]:
    record = _load_toml(path)
    if _required_integer(record, "schema_version") != 1:
        raise ValueError("unsupported patched-Torch manifest schema")
    return record


def verify_project_pins(
    pyproject_path: Path, lock_path: Path, manifest: dict[str, object]
) -> dict[str, object]:
    repository = _required_string(manifest, "source_repository")
    commit = _required_string(manifest, "git_commit")
    expected_version = _required_string(manifest, "torch_version")

    pyproject = _load_toml(pyproject_path)
    tool = _required_table(pyproject, "tool", context="pyproject")
    uv = _required_table(tool, "uv", context="pyproject tool")
    sources = _required_table(uv, "sources", context="pyproject tool.uv")
    torch_source = _required_table(
        sources, "torch", context="pyproject tool.uv.sources"
    )
    if (
        _required_string(torch_source, "git", context="pyproject Torch source")
        != repository
    ):
        raise ValueError("pyproject Torch repository differs from manifest")
    if (
        _required_string(torch_source, "rev", context="pyproject Torch source")
        != commit
    ):
        raise ValueError("pyproject Torch commit differs from manifest")

    lock = _load_toml(lock_path)
    packages = lock.get("package")
    if not isinstance(packages, list):
        raise TypeError("uv.lock package must be an array of tables")
    torch_packages: list[dict[str, object]] = []
    for package_value in cast(list[object], packages):
        if not isinstance(package_value, dict):
            continue
        package = cast(dict[str, object], package_value)
        if package.get("name") == "torch":
            torch_packages.append(package)
    if len(torch_packages) != 1:
        raise ValueError("uv.lock must contain exactly one Torch package")
    torch_package = torch_packages[0]
    if (
        _required_string(torch_package, "version", context="uv.lock Torch package")
        != expected_version
    ):
        raise ValueError("uv.lock Torch version differs from manifest")
    lock_source = _required_table(
        torch_package, "source", context="uv.lock Torch package"
    )
    expected_git_source = f"{repository}?rev={commit}#{commit}"
    if (
        _required_string(lock_source, "git", context="uv.lock Torch source")
        != expected_git_source
    ):
        raise ValueError("uv.lock Torch source differs from manifest")
    return {
        "kind": "patched_torch_project_pins",
        "pyproject": str(pyproject_path.resolve()),
        "lock": str(lock_path.resolve()),
        "source_repository": repository,
        "git_commit": commit,
        "torch_version": expected_version,
    }


def _hashes(path: Path) -> tuple[str, str]:
    sha256 = hashlib.sha256()
    sha3_256 = hashlib.sha3_256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            sha256.update(block)
            sha3_256.update(block)
    return sha256.hexdigest(), sha3_256.hexdigest()


def _literal_assignments(source: str) -> dict[str, object]:
    assignments: dict[str, object] = {}
    for statement in ast.parse(source).body:
        match statement:
            case ast.Assign(targets=[ast.Name(id=name)], value=value):
                assignments[name] = ast.literal_eval(value)
            case ast.AnnAssign(target=ast.Name(id=name), value=value) if (
                value is not None
            ):
                assignments[name] = ast.literal_eval(value)
            case _:
                pass
    return assignments


def _file_url_path(value: str) -> Path:
    parsed = urlsplit(value)
    if parsed.scheme != "file":
        raise ValueError("installed Torch direct URL is not a local file URL")
    if parsed.netloc not in {"", "localhost"}:
        raise ValueError("installed Torch direct URL has a remote authority")
    if parsed.query or parsed.fragment:
        raise ValueError("installed Torch direct URL has query or fragment data")
    path_text = unquote(parsed.path)
    if os.name == "nt":
        if len(path_text) >= 3 and path_text[0] == "/" and path_text[2] == ":":
            path_text = path_text[1:]
        path_text = path_text.replace("/", "\\")
    return Path(path_text).resolve()


def _hash_file(path: Path, algorithm: str) -> bytes:
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.digest()


def verify_installed_record(
    installed_root: Path, wheel_path: Path
) -> dict[str, object]:
    installed_root = installed_root.resolve()
    with ZipFile(wheel_path) as archive:
        record_names = [
            name for name in archive.namelist() if name.endswith(".dist-info/RECORD")
        ]
        if len(record_names) != 1:
            raise ValueError("patched-Torch wheel must contain one RECORD")
        record_name = record_names[0]
        rows = list(csv.reader(archive.read(record_name).decode("utf-8").splitlines()))

    verified_entries = 0
    verified_bytes = 0
    aggregate = hashlib.sha3_256()
    for row in rows:
        if len(row) != 3:
            raise ValueError("patched-Torch wheel RECORD has a malformed row")
        relative_text, encoded_hash, size_text = row
        relative = PurePosixPath(relative_text)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("patched-Torch wheel RECORD has an unsafe path")
        if not encoded_hash:
            if relative_text != record_name or size_text:
                raise ValueError("only the wheel RECORD may omit hash and size")
            continue
        algorithm, separator, expected_digest = encoded_hash.partition("=")
        if separator != "=" or algorithm != "sha256" or not expected_digest:
            raise ValueError("patched-Torch wheel RECORD must use SHA-256")
        try:
            expected_size = int(size_text)
        except ValueError as error:
            raise ValueError(
                "patched-Torch wheel RECORD has an invalid size"
            ) from error
        installed_path = installed_root.joinpath(*relative.parts).resolve()
        if not installed_path.is_relative_to(installed_root):
            raise ValueError("patched-Torch installed path escapes site-packages")
        if not installed_path.is_file():
            raise FileNotFoundError(installed_path)
        actual_size = installed_path.stat().st_size
        if actual_size != expected_size:
            raise ValueError(f"installed Torch file size differs: {relative_text}")
        actual_digest_bytes = _hash_file(installed_path, algorithm)
        actual_digest = (
            base64.urlsafe_b64encode(actual_digest_bytes).decode().rstrip("=")
        )
        if actual_digest != expected_digest:
            raise ValueError(f"installed Torch file hash differs: {relative_text}")
        aggregate.update(relative_text.encode("utf-8"))
        aggregate.update(b"\0")
        aggregate.update(actual_digest_bytes)
        verified_entries += 1
        verified_bytes += actual_size

    if verified_entries == 0:
        raise ValueError("patched-Torch wheel RECORD verified no installed files")
    return {
        "kind": "installed_patched_torch_record",
        "installed_root": str(installed_root),
        "wheel_record": record_name,
        "verified_entries": verified_entries,
        "verified_bytes": verified_bytes,
        "record_content_sha3_256": aggregate.hexdigest(),
    }


def verify_wheel(path: Path, manifest: dict[str, object]) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.name != _required_string(manifest, "wheel_filename"):
        raise ValueError("patched-Torch wheel filename differs from manifest")
    size = path.stat().st_size
    if size != _required_integer(manifest, "wheel_size_bytes"):
        raise ValueError("patched-Torch wheel size differs from manifest")
    sha256, sha3_256 = _hashes(path)
    if sha256 != _required_string(manifest, "wheel_sha256"):
        raise ValueError("patched-Torch wheel SHA-256 differs from manifest")
    if sha3_256 != _required_string(manifest, "wheel_sha3_256"):
        raise ValueError("patched-Torch wheel SHA3-256 differs from manifest")

    with ZipFile(path) as archive:
        damaged_member = archive.testzip()
        if damaged_member is not None:
            raise ValueError(f"patched-Torch wheel has corrupt member {damaged_member}")
        names = archive.namelist()
        metadata_names = [
            name for name in names if name.endswith(".dist-info/METADATA")
        ]
        wheel_names = [name for name in names if name.endswith(".dist-info/WHEEL")]
        if len(metadata_names) != 1 or len(wheel_names) != 1:
            raise ValueError("patched-Torch wheel must contain one metadata directory")
        version_source = archive.read("torch/version.py").decode("utf-8")
        assignments = _literal_assignments(version_source)
        metadata = Parser().parsestr(archive.read(metadata_names[0]).decode("utf-8"))
        wheel_metadata = archive.read(wheel_names[0]).decode("utf-8")

    expected_version = _required_string(manifest, "torch_version")
    expected_commit = _required_string(manifest, "git_commit")
    expected_cuda = _required_string(manifest, "cuda_version")
    if assignments.get("__version__") != expected_version:
        raise ValueError("wheel torch/version.py version differs from manifest")
    if assignments.get("git_version") != expected_commit:
        raise ValueError("wheel torch/version.py Git commit differs from manifest")
    if assignments.get("cuda") != expected_cuda:
        raise ValueError("wheel torch/version.py CUDA version differs from manifest")
    if metadata.get("Version") != expected_version:
        raise ValueError("wheel METADATA version differs from manifest")
    expected_tag = f"Tag: {_required_string(manifest, 'wheel_tag')}"
    if expected_tag not in wheel_metadata.splitlines():
        raise ValueError("wheel ABI/platform tag differs from manifest")
    return {
        "kind": "patched_torch_wheel",
        "path": str(path.resolve()),
        "size_bytes": size,
        "sha256": sha256,
        "sha3_256": sha3_256,
        "torch_version": expected_version,
        "git_commit": expected_commit,
        "cuda_version": expected_cuda,
        "wheel_tag": _required_string(manifest, "wheel_tag"),
        "zip_integrity": "passed",
    }


def verify_installed_from_wheel(
    wheel_path: Path, manifest: dict[str, object]
) -> dict[str, object]:
    distribution = package_distribution("torch")
    expected_version = _required_string(manifest, "torch_version")
    expected_commit = _required_string(manifest, "git_commit")
    expected_cuda = _required_string(manifest, "cuda_version")
    if distribution.version != expected_version:
        raise RuntimeError(
            f"installed Torch version {distribution.version!r} != {expected_version!r}"
        )

    direct_url_text = distribution.read_text("direct_url.json")
    if direct_url_text is None:
        raise RuntimeError("installed Torch has no direct_url.json provenance")
    direct_url_value = json.loads(direct_url_text)
    if not isinstance(direct_url_value, dict):
        raise TypeError("installed Torch direct_url.json must contain an object")
    direct_url = cast(dict[str, object], direct_url_value)
    installed_wheel = _file_url_path(
        _required_string(direct_url, "url", context="installed Torch direct URL")
    )
    if not installed_wheel.is_file():
        raise FileNotFoundError(installed_wheel)
    if not os.path.samefile(installed_wheel, wheel_path.resolve()):
        raise RuntimeError("installed Torch direct URL does not name admitted wheel")

    installed_root = Path(str(distribution.locate_file(""))).resolve()
    version_path = Path(str(distribution.locate_file("torch/version.py"))).resolve()
    if not version_path.is_relative_to(installed_root) or not version_path.is_file():
        raise RuntimeError("installed Torch version.py is outside site-packages")
    assignments = _literal_assignments(version_path.read_text(encoding="utf-8"))
    if assignments.get("__version__") != expected_version:
        raise RuntimeError("installed torch/version.py version differs from manifest")
    if assignments.get("git_version") != expected_commit:
        raise RuntimeError(
            "installed torch/version.py Git commit differs from manifest"
        )
    if assignments.get("cuda") != expected_cuda:
        raise RuntimeError(
            "installed torch/version.py CUDA version differs from manifest"
        )

    triton_windows_version = package_version("triton-windows")
    expected_triton_windows = _required_string(manifest, "triton_windows_version")
    if triton_windows_version != expected_triton_windows:
        raise RuntimeError(
            "installed triton-windows version differs from the patched toolchain"
        )
    installed_record = verify_installed_record(installed_root, wheel_path)
    return {
        "kind": "installed_patched_torch_no_import",
        "torch_version": distribution.version,
        "git_commit": expected_commit,
        "cuda_version": expected_cuda,
        "triton_windows_version": triton_windows_version,
        "direct_url": direct_url_text.strip(),
        "admitted_wheel": str(wheel_path.resolve()),
        "version_path": str(version_path),
        "python_executable": str(Path(sys.executable).resolve()),
        "wheel_record_verification": installed_record,
    }


def admitted_local_identity(
    manifest: dict[str, object],
    wheel: dict[str, object],
    installed: dict[str, object],
) -> tuple[dict[str, object], str]:
    record_value = installed.get("wheel_record_verification")
    if not isinstance(record_value, dict):
        raise TypeError("installed Torch admission lacks wheel RECORD verification")
    record = cast(dict[str, object], record_value)
    identity: dict[str, object] = {
        "schema": "phase_the_first.patched_torch_admission.v1",
        "source_repository": _required_string(manifest, "source_repository"),
        "git_commit": _required_string(manifest, "git_commit"),
        "torch_version": _required_string(manifest, "torch_version"),
        "cuda_version": _required_string(manifest, "cuda_version"),
        "triton_windows_version": _required_string(manifest, "triton_windows_version"),
        "wheel_filename": _required_string(manifest, "wheel_filename"),
        "wheel_tag": _required_string(manifest, "wheel_tag"),
        "wheel_size_bytes": _required_integer(manifest, "wheel_size_bytes"),
        "wheel_sha256": _required_string(wheel, "sha256", context="wheel check"),
        "wheel_sha3_256": _required_string(wheel, "sha3_256", context="wheel check"),
        "installed_record_entries": _required_integer(
            record, "verified_entries", context="installed RECORD check"
        ),
        "installed_record_bytes": _required_integer(
            record, "verified_bytes", context="installed RECORD check"
        ),
        "installed_record_content_sha3_256": _required_string(
            record,
            "record_content_sha3_256",
            context="installed RECORD check",
        ),
    }
    payload = json.dumps(
        identity,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return identity, hashlib.sha3_256(payload).hexdigest()


def verify_installed(manifest: dict[str, object]) -> dict[str, object]:
    cpu_intraop_threads = _required_integer(manifest, "cpu_intraop_threads")
    os.environ["OMP_NUM_THREADS"] = str(cpu_intraop_threads)
    os.environ["MKL_NUM_THREADS"] = str(cpu_intraop_threads)
    torch = cast(_TorchModule, importlib.import_module("torch"))

    expected_version = _required_string(manifest, "torch_version")
    expected_commit = _required_string(manifest, "git_commit")
    expected_cuda = _required_string(manifest, "cuda_version")
    if torch.__version__ != expected_version:
        raise RuntimeError(
            f"installed Torch version {torch.__version__!r} != {expected_version!r}"
        )
    if torch.version.git_version != expected_commit:
        raise RuntimeError(
            "installed Torch Git commit differs from the mandatory patched build"
        )
    if torch.version.cuda != expected_cuda:
        raise RuntimeError("installed Torch CUDA version differs from patched build")
    if not torch.cuda.is_available():
        raise RuntimeError("patched Torch cannot access CUDA")
    torch.set_num_threads(cpu_intraop_threads)
    if torch.get_num_threads() != cpu_intraop_threads:
        raise RuntimeError("Torch failed to enter the required CPU thread mode")
    triton_windows_version = package_version("triton-windows")
    expected_triton_windows = _required_string(manifest, "triton_windows_version")
    if triton_windows_version != expected_triton_windows:
        raise RuntimeError(
            "installed triton-windows version differs from the patched toolchain"
        )
    return {
        "kind": "installed_patched_torch",
        "torch_version": torch.__version__,
        "git_commit": torch.version.git_version,
        "cuda_version": torch.version.cuda,
        "cuda_available": True,
        "device": torch.cuda.get_device_name(),
        "cpu_intraop_threads": torch.get_num_threads(),
        "triton_windows_version": triton_windows_version,
        "torch_path": str(Path(torch.__file__).resolve()),
    }


def arguments() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=root)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=root / "toolchains" / "pytorch" / "patched_torch.toml",
    )
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--installed", action="store_true")
    parser.add_argument(
        "--admitted-local",
        action="store_true",
        help=(
            "verify project/lock pins, local wheel bytes, and installed files "
            "without synchronizing, building, or importing Torch"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = arguments()
    manifest_path = cast(Path, args.manifest)
    project_root = cast(Path, args.project_root).resolve()
    manifest = load_manifest(manifest_path)
    records: list[dict[str, object]] = []
    wheel = cast(Path | None, args.wheel)
    admitted_local = cast(bool, args.admitted_local)
    admission_identity: dict[str, object] | None = None
    admission_identity_digest: str | None = None
    if admitted_local:
        if cast(bool, args.installed):
            raise ValueError("--installed is redundant with --admitted-local")
        admitted_wheel = wheel or (
            project_root
            / ".local-artifacts"
            / "pytorch"
            / _required_string(manifest, "wheel_filename")
        )
        records.append(
            verify_project_pins(
                project_root / "pyproject.toml", project_root / "uv.lock", manifest
            )
        )
        wheel_record = verify_wheel(admitted_wheel, manifest)
        installed_record = verify_installed_from_wheel(admitted_wheel, manifest)
        records.append(wheel_record)
        records.append(installed_record)
        admission_identity, admission_identity_digest = admitted_local_identity(
            manifest,
            wheel_record,
            installed_record,
        )
    else:
        if wheel is not None:
            records.append(verify_wheel(wheel, manifest))
        if cast(bool, args.installed):
            records.append(verify_installed(manifest))
    if not records:
        raise ValueError(
            "request --wheel, --installed, or --admitted-local verification"
        )
    print(
        json.dumps(
            {
                "manifest": str(manifest_path.resolve()),
                "admitted_for_no_sync": admitted_local,
                "admission_identity": admission_identity,
                "admission_identity_sha3_256": admission_identity_digest,
                "checks": records,
            }
        )
    )


if __name__ == "__main__":
    main()
