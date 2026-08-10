"""Print SHA3-256 content hashes for files without loading them whole.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


def sha3_256(path: Path) -> str:
    digest = hashlib.sha3_256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    arguments = parser.parse_args()
    for path in arguments.paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        print(f"{sha3_256(path)}  {path}")


if __name__ == "__main__":
    main()
