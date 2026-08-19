# pyright: strict

"""Copy immutable experiment artifacts through a verified draft directory.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path
from typing import cast


def _digest(path: Path, algorithm: str) -> str:
    hasher = hashlib.new(algorithm)
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            hasher.update(chunk)
    return hasher.hexdigest()


def _verify_content_address(path: Path) -> None:
    suffix = path.stem.rsplit("_", maxsplit=1)[-1]
    if len(suffix) != 12 or any(
        character not in "0123456789abcdef" for character in suffix
    ):
        raise ValueError(f"{path} lacks a 12-hex content-address suffix")
    actual = _digest(path, "sha3_256")[:12]
    if suffix != actual:
        raise ValueError(f"SHA3 filename mismatch for {path}: {suffix} != {actual}")


def archive(sources: list[Path], out_dir: Path) -> None:
    if not sources:
        raise ValueError("at least one source is required")
    resolved_sources = [source.resolve(strict=True) for source in sources]
    if len({source.name for source in resolved_sources}) != len(resolved_sources):
        raise ValueError("source basenames must be unique")
    if out_dir.exists():
        raise FileExistsError(out_dir)

    draft = out_dir.with_name(f"{out_dir.name}---draft-v1")
    if draft.exists():
        raise FileExistsError(draft)
    draft.mkdir(parents=True)

    try:
        for source in resolved_sources:
            _verify_content_address(source)
            destination = draft / source.name
            shutil.copy2(source, destination)
            if _digest(source, "sha256") != _digest(destination, "sha256"):
                raise OSError(f"copy verification failed for {source}")
        draft.replace(out_dir)
    except BaseException:
        shutil.rmtree(draft, ignore_errors=True)
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    archive(cast(list[Path], args.source), cast(Path, args.out_dir))


if __name__ == "__main__":
    main()
