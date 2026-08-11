"""Verify Carter's patched Torch wheel or installed runtime fail-closed.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import json
import os
import tomllib
from email.parser import Parser
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Protocol, cast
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


def _required_string(record: dict[str, object], key: str) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value:
        raise TypeError(f"manifest {key} must be a nonempty string")
    return value


def _required_integer(record: dict[str, object], key: str) -> int:
    value = record.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"manifest {key} must be an integer")
    return value


def load_manifest(path: Path) -> dict[str, object]:
    with path.open("rb") as stream:
        record = cast(dict[str, object], tomllib.load(stream))
    if _required_integer(record, "schema_version") != 1:
        raise ValueError("unsupported patched-Torch manifest schema")
    return record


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
        metadata_names = [name for name in names if name.endswith(".dist-info/METADATA")]
        wheel_names = [name for name in names if name.endswith(".dist-info/WHEEL")]
        if len(metadata_names) != 1 or len(wheel_names) != 1:
            raise ValueError("patched-Torch wheel must contain one metadata directory")
        version_source = archive.read("torch/version.py").decode("utf-8")
        assignments = _literal_assignments(version_source)
        metadata = Parser().parsestr(
            archive.read(metadata_names[0]).decode("utf-8")
        )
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
    expected_triton_windows = _required_string(
        manifest, "triton_windows_version"
    )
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
    parser.add_argument(
        "--manifest",
        type=Path,
        default=root / "toolchains" / "pytorch" / "patched_torch.toml",
    )
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--installed", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = arguments()
    manifest_path = cast(Path, args.manifest)
    manifest = load_manifest(manifest_path)
    records: list[dict[str, object]] = []
    wheel = cast(Path | None, args.wheel)
    if wheel is not None:
        records.append(verify_wheel(wheel, manifest))
    if cast(bool, args.installed):
        records.append(verify_installed(manifest))
    if not records:
        raise ValueError("request --wheel and/or --installed verification")
    print(json.dumps({"manifest": str(manifest_path.resolve()), "checks": records}))


if __name__ == "__main__":
    main()
