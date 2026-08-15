"""Write exhaustive cycle decompositions for active prime coordinate sizes."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import zipfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from phase_the_first.group_permutation_statistics import (
    cycle_summary,
    exponential_permutation,
    primitive_roots,
)
from phase_the_first.randomness import SEED_PROVENANCE, fresh_seed_root_hex

AUTHOR = "Carter Schonwald"
ROOT = Path(__file__).resolve().parents[3]
OUTPUT_ROOT = ROOT / "runs/group_permutation_statistics"
PRIMES = (13, 37, 257, 263, 577)
SOURCE_PATHS = (
    Path(__file__).resolve(),
    ROOT / "src/phase_the_first/group_permutation_statistics.py",
    ROOT / "src/phase_the_first/randomness.py",
    ROOT / "tests/test_group_permutation_statistics.py",
)


def sha3_bytes(payload: bytes) -> str:
    return hashlib.sha3_256(payload).hexdigest()


def sha3_file(path: Path) -> str:
    digest = hashlib.sha3_256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def git_text(*arguments: str) -> str:
    completed = subprocess.run(
        ("git", *arguments), cwd=ROOT, check=True, capture_output=True, text=True
    )
    return completed.stdout.strip()


def require_clean_tracked_worktree() -> str:
    status = git_text("status", "--porcelain=v1", "--untracked-files=no")
    if status:
        raise RuntimeError(f"tracked worktree must be clean before execution:\n{status}")
    return git_text("rev-parse", "HEAD")


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")


def artifact_path(description: str, stamp: str, payload: bytes, suffix: str) -> Path:
    return OUTPUT_ROOT / f"{description}_v1_{stamp}_{sha3_bytes(payload)[:12]}{suffix}"


def atomic_write(path: Path, payload: bytes) -> None:
    temporary = path.with_name(f".{path.name}.partial")
    temporary.write_bytes(payload)
    os.replace(temporary, path)


def prime_results() -> dict[str, object]:
    results: dict[str, object] = {}
    for prime in PRIMES:
        rows = [
            {
                "primitive_root": root,
                **cycle_summary(exponential_permutation(prime, root)),
            }
            for root in primitive_roots(prime)
        ]
        results[str(prime)] = {
            "mapping": "x-1 maps to (g**x mod p)-1 for 1 <= x < p",
            "primitive_root_count": len(rows),
            "rows": rows,
        }
    return results


def main() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    commit = require_clean_tracked_worktree()
    stamp = datetime.now(ZoneInfo("America/New_York")).strftime("%Y%m%dT%H%M%SNYC")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    source_hashes = {
        source.relative_to(ROOT).as_posix(): sha3_file(source)
        for source in SOURCE_PATHS
    }
    result = {
        "format": "group_permutation_cycle_decomposition_result.v1",
        "author": AUTHOR,
        "git_commit": commit,
        "execution_seed_root_hex": fresh_seed_root_hex(),
        "execution_seed_provenance": SEED_PROVENANCE,
        "execution_seed_use": "logged only; exhaustive computation has no random choices",
        "source_hashes": source_hashes,
        "prime_results": prime_results(),
    }
    result_payload = json_bytes(result)
    result_path = artifact_path("group_permutation_cycles_result", stamp, result_payload, ".json")
    atomic_write(result_path, result_payload)
    snapshots: list[Path] = []
    for source in SOURCE_PATHS:
        payload = source.read_bytes()
        label = source.relative_to(ROOT).with_suffix("").as_posix().replace("/", "_")
        target = artifact_path(f"group_permutation_source_{label}", stamp, payload, source.suffix)
        atomic_write(target, payload)
        snapshots.append(target)
    temporary_bundle = OUTPUT_ROOT / ".group_permutation_cycles_bundle.partial"
    with zipfile.ZipFile(temporary_bundle, "w", zipfile.ZIP_DEFLATED) as archive:
        for member in [*snapshots, result_path]:
            archive.write(member, arcname=member.name)
    bundle_payload = temporary_bundle.read_bytes()
    bundle_path = artifact_path("group_permutation_cycles_bundle", stamp, bundle_payload, ".zip")
    os.replace(temporary_bundle, bundle_path)
    print(json.dumps({"bundle": str(bundle_path), "result": str(result_path)}))


if __name__ == "__main__":
    main()
