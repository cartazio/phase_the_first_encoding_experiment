"""Regression witnesses for the non-building patched-Torch admission gate.

Author: Carter Schonwald
"""

from __future__ import annotations

import base64
import hashlib
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import pytest

from scripts.verify_patched_torch import (
    admitted_local_identity,
    verify_installed_record,
    verify_project_pins,
)

_REPOSITORY = "ssh://git@github.com/cartazio/pytorch.git"
_COMMIT = "b1b3de07761d51bdaedde6ecb192761e40712cff"
_VERSION = "2.14.0a0+gitb1b3de0"


def _manifest() -> dict[str, object]:
    return {
        "source_repository": _REPOSITORY,
        "git_commit": _COMMIT,
        "torch_version": _VERSION,
        "cuda_version": "13.3",
        "triton_windows_version": "3.7.1.post27",
        "wheel_filename": "torch-test.whl",
        "wheel_tag": "cp312-cp312-win_amd64",
        "wheel_size_bytes": 123,
    }


def _record_hash(contents: bytes) -> str:
    digest = hashlib.sha256(contents).digest()
    encoded = base64.urlsafe_b64encode(digest).decode().rstrip("=")
    return f"sha256={encoded}"


def test_project_and_lock_pins_must_agree_with_manifest(tmp_path: Path) -> None:
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        "\n".join(
            (
                "[tool.uv.sources]",
                f'torch = {{ git = "{_REPOSITORY}", rev = "{_COMMIT}" }}',
                "",
            )
        ),
        encoding="utf-8",
    )
    lock = tmp_path / "uv.lock"
    lock.write_text(
        "\n".join(
            (
                "[[package]]",
                'name = "torch"',
                f'version = "{_VERSION}"',
                (f'source = {{ git = "{_REPOSITORY}?rev={_COMMIT}#{_COMMIT}" }}'),
                "",
            )
        ),
        encoding="utf-8",
    )

    result = verify_project_pins(pyproject, lock, _manifest())
    assert result["git_commit"] == _COMMIT

    lock.write_text(
        lock.read_text(encoding="utf-8").replace(f"#{_COMMIT}", "#" + "0" * 40),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="uv.lock Torch source differs"):
        verify_project_pins(pyproject, lock, _manifest())


def test_installed_files_must_match_independently_admitted_wheel_record(
    tmp_path: Path,
) -> None:
    installed_root = tmp_path / "site-packages"
    installed_source = installed_root / "torch" / "version.py"
    installed_source.parent.mkdir(parents=True)
    contents = b'__version__ = "test"\n'
    installed_source.write_bytes(contents)

    record_name = "torch-test.dist-info/RECORD"
    record = "\n".join(
        (
            f"torch/version.py,{_record_hash(contents)},{len(contents)}",
            f"{record_name},,",
            "",
        )
    )
    wheel = tmp_path / "torch-test.whl"
    with ZipFile(wheel, "w", compression=ZIP_STORED) as archive:
        archive.writestr("torch/version.py", contents)
        archive.writestr(record_name, record)

    result = verify_installed_record(installed_root, wheel)
    assert result["verified_entries"] == 1
    assert result["verified_bytes"] == len(contents)

    installed_source.write_bytes(contents + b"# drift\n")
    with pytest.raises(ValueError, match="installed Torch file size differs"):
        verify_installed_record(installed_root, wheel)


def test_admission_identity_excludes_machine_local_paths() -> None:
    wheel: dict[str, object] = {
        "path": "C:/first/wheel.whl",
        "sha256": "a" * 64,
        "sha3_256": "b" * 64,
    }
    installed: dict[str, object] = {
        "python_executable": "C:/first/python.exe",
        "wheel_record_verification": {
            "installed_root": "C:/first/site-packages",
            "verified_entries": 2,
            "verified_bytes": 100,
            "record_content_sha3_256": "c" * 64,
        },
    }
    identity, digest = admitted_local_identity(_manifest(), wheel, installed)

    wheel["path"] = "D:/second/wheel.whl"
    installed["python_executable"] = "D:/second/python.exe"
    record = installed["wheel_record_verification"]
    assert isinstance(record, dict)
    record["installed_root"] = "D:/second/site-packages"
    replay_identity, replay_digest = admitted_local_identity(
        _manifest(), wheel, installed
    )
    assert replay_identity == identity
    assert replay_digest == digest
