# pyright: strict

"""Build the self-contained v12 hierarchical-coordinate evidence bundle.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import cast
from zoneinfo import ZoneInfo

AUTHOR = "Carter Schonwald"
BUNDLE_VERSION = 1
ZIP_TIMESTAMP = (2026, 8, 4, 20, 45, 0)


@dataclass(frozen=True, slots=True)
class FileSpec:
    path: str
    archive_name: str
    sha3_256: str


FILES: tuple[FileSpec, ...] = (
    FileSpec(
        "experiments/phase_token_transformer/"
        "contextual_phase_token_layouts---draft-v12.py",
        "sources/contextual_phase_token_layouts_v12_corrected_ccb435f523af.py",
        "ccb435f523afbed6ba53d46f117d1915d94a654c45dc5aa724c6a52ac7d4a827",
    ),
    FileSpec(
        "experiments/phase_token_transformer/"
        "analyze_hierarchical_coordinate_screen_v1_20260804T2037NYC_"
        "663cd0661d55.py",
        "sources/analyze_hierarchical_coordinate_screen_v1_663cd0661d55.py",
        "663cd0661d5547fcb0e5d7f3a1e98c10f7c5c5d845daf28103d2a546d8bf5632",
    ),
    FileSpec(
        "experiments/phase_token_transformer/"
        "capture_v12_verification_v2_20260804T2042NYC_57e95c5a0bb5.py",
        "sources/capture_v12_verification_v2_57e95c5a0bb5.py",
        "57e95c5a0bb5a2bb0c78c11019faaf8120c32394f140d47062ef1ec587383cc8",
    ),
    FileSpec(
        "notes/coordinate_state_contract_v2_20260804T2011NYC_acb7a573dbcc.md",
        "sources/coordinate_state_contract_v2_acb7a573dbcc.md",
        "acb7a573dbcc71956d7eec1b5d4c4c458057ff44588993c95a65254f1ded9107",
    ),
    FileSpec(
        "data/known_packings/"
        "game_of_sloanes_16x256_etf_v1_20260804T155542NYC_b4be358c1036.txt",
        "sources/game_of_sloanes_16x256_etf_v1_b4be358c1036.txt",
        "b4be358c1036215b61023691da4ab5961189b26563493ce95057e6f8bfb11faf",
    ),
    FileSpec(
        "data/phase_prose_corpus_v1_20260804T134524NYC_c0a840af0ebb.txt",
        "sources/phase_prose_corpus_v1_c0a840af0ebb.txt",
        "c0a840af0ebb889b79be01cba8319bedb88318312a0ee248dc4ae4fb5346943e",
    ),
    FileSpec(
        "data/phase_prose_sources_v1_20260804T134524NYC_c0c054c2b001.jsonl",
        "sources/phase_prose_sources_v1_c0c054c2b001.jsonl",
        "c0c054c2b0018aab7ba6090fe8c8d2c4a802b0b2f983fcaabd6aa87c3454ed11",
    ),
    FileSpec(
        "results/phase_token_transformer/"
        "phase_prose_transformer_results_v12_20260804T202139NYC_"
        "773be937656e.json",
        "outputs/superseded_phase_prose_transformer_results_v12_773be937656e.json",
        "773be937656ef34c6743947d6ec64a14e2e3d19d64648584df9c305b9b1ad306",
    ),
    FileSpec(
        "results/phase_token_transformer/"
        "phase_prose_transformer_results_v12_20260804T203046NYC_"
        "0df11540d748.json",
        "outputs/corrected_phase_prose_transformer_results_v12_0df11540d748.json",
        "0df11540d748e9c8aa15e367c858ddcb268e7090a27d644e4ebf2bc90c354832",
    ),
    FileSpec(
        "results/phase_token_transformer/"
        "hierarchical_coordinate_screen_analysis_v1_20260804T204119NYC_"
        "d1337a6fc0ab.json",
        "outputs/hierarchical_coordinate_screen_analysis_v1_d1337a6fc0ab.json",
        "d1337a6fc0ab73563b48601d54f9cedd2bd8d024ff4b9fb954d77acc878063f5",
    ),
    FileSpec(
        "results/phase_token_transformer/"
        "phase_v12_verification_v2_20260804T204342NYC_459b6a8d6c34.json",
        "outputs/phase_v12_verification_v2_459b6a8d6c34.json",
        "459b6a8d6c34d54da47095898b62b4202ea8549990e58d0e43f58dbaee8f9c7d",
    ),
    FileSpec(
        "logs/phase_v12_parent_scoped_forecast_screen_"
        "20260804T201817NYC.status.jsonl",
        "outputs/superseded_run_status_815c8bf9078b.jsonl",
        "815c8bf9078b6ff62de6cf0a6cada8f99e38403ffe97d1219a4157c40925a1b6",
    ),
    FileSpec(
        "logs/phase_v12_hierarchical_forecast_screen_v1_"
        "20260804T2027NYC_d6474a553b9d.jsonl",
        "outputs/corrected_run_status_d6474a553b9d.jsonl",
        "d6474a553b9d9e13edeecc9051d88f6625440ce181b67505442d32d8bcd8700d",
    ),
    FileSpec(
        "notes/hierarchical_coordinate_screen_invalidation_v1_"
        "20260804T2049NYC_7ee7e00022cf.md",
        "evidence/hierarchical_coordinate_screen_invalidation_v1_7ee7e00022cf.md",
        "7ee7e00022cf56a043deacd154aa25230f05903745be58d236ad7ea70b442d06",
    ),
    FileSpec(
        "handoffs/HANDOFF_v4_20260804T2050NYC_346db22b7f7e.md",
        "evidence/HANDOFF_v4_346db22b7f7e.md",
        "346db22b7f7e75effd93371d634a2f11025d161c7d87ca2927bd228c1f3194ee",
    ),
)

OLD_SOURCE_COMMIT = "9138da8"
OLD_SOURCE_PATH = (
    "experiments/phase_token_transformer/"
    "contextual_phase_token_layouts---draft-v12.py"
)
OLD_SOURCE_ARCHIVE_NAME = (
    "sources/contextual_phase_token_layouts_v12_superseded_16bb834b2ce7.py"
)
OLD_SOURCE_SHA3_256 = (
    "16bb834b2ce72b7ed230982f016b6700b7daef4c098891d5735e0c227996e047"
)


def sha3_bytes(data: bytes) -> str:
    return hashlib.sha3_256(data).hexdigest()


def git_text(repo: Path, *arguments: str) -> str:
    completed = subprocess.run(
        ("git", *arguments),
        cwd=repo,
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr)
    return completed.stdout.strip()


def git_bytes(repo: Path, *arguments: str) -> bytes:
    completed = subprocess.run(
        ("git", *arguments),
        cwd=repo,
        check=False,
        capture_output=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.decode("utf-8", errors="replace"))
    return completed.stdout


def zip_info(name: str) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name, date_time=ZIP_TIMESTAMP)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o100644 << 16
    return info


def stamped_zip(
    out_dir: Path,
    stamp: str,
    entries: Mapping[str, bytes],
) -> tuple[Path, str]:
    draft = out_dir / (
        f"phase_v12_hierarchical_coordinate_evidence_bundle---draft-v"
        f"{BUNDLE_VERSION}_{stamp}NYC.zip"
    )
    if draft.exists():
        raise FileExistsError(draft)
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(
        draft,
        "x",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=9,
        allowZip64=True,
    ) as archive:
        for name in sorted(entries):
            archive.writestr(zip_info(name), entries[name])
    with zipfile.ZipFile(draft) as archive:
        bad_crc = archive.testzip()
        names = tuple(sorted(archive.namelist()))
    if bad_crc is not None:
        raise RuntimeError(f"CRC failure in {bad_crc}")
    if names != tuple(sorted(entries)):
        raise RuntimeError("bundle membership mismatch")
    digest = hashlib.sha3_256(draft.read_bytes()).hexdigest()
    final = out_dir / (
        f"phase_v12_hierarchical_coordinate_evidence_bundle_v{BUNDLE_VERSION}_"
        f"{stamp}NYC_{digest[:12]}.zip"
    )
    if final.exists():
        raise FileExistsError(final)
    _ = draft.replace(final)
    return final, digest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--out-dir", type=Path, default=Path("deliverables"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo = cast(Path, args.repo_root).resolve()
    out_dir = cast(Path, args.out_dir).resolve()
    entries: dict[str, bytes] = {}
    manifest_entries: list[dict[str, object]] = []
    for spec in FILES:
        data = (repo / spec.path).read_bytes()
        observed = sha3_bytes(data)
        if observed != spec.sha3_256:
            raise ValueError(f"digest mismatch for {spec.path}")
        if spec.archive_name in entries:
            raise ValueError(f"duplicate archive name {spec.archive_name}")
        entries[spec.archive_name] = data
        manifest_entries.append(
            {
                "archive_name": spec.archive_name,
                "source": spec.path,
                "source_kind": "filesystem",
                "sha3_256": observed,
                "bytes": len(data),
            }
        )
    old_source = git_bytes(
        repo,
        "show",
        f"{OLD_SOURCE_COMMIT}:{OLD_SOURCE_PATH}",
    )
    old_digest = sha3_bytes(old_source)
    if old_digest != OLD_SOURCE_SHA3_256:
        raise ValueError("superseded Git source digest mismatch")
    entries[OLD_SOURCE_ARCHIVE_NAME] = old_source
    manifest_entries.append(
        {
            "archive_name": OLD_SOURCE_ARCHIVE_NAME,
            "source": f"git:{OLD_SOURCE_COMMIT}:{OLD_SOURCE_PATH}",
            "source_kind": "git_blob",
            "sha3_256": old_digest,
            "bytes": len(old_source),
        }
    )
    manifest: dict[str, object] = {
        "author": AUTHOR,
        "bundle_version": BUNDLE_VERSION,
        "git_head": git_text(repo, "rev-parse", "HEAD"),
        "git_branch": git_text(repo, "branch", "--show-current"),
        "entries": tuple(
            sorted(manifest_entries, key=lambda item: str(item["archive_name"]))
        ),
    }
    manifest_data = (
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    entries["MANIFEST.json"] = manifest_data
    stamp = datetime.now(ZoneInfo("America/New_York")).strftime("%Y%m%dT%H%M%S")
    archive_path, archive_digest = stamped_zip(out_dir, stamp, entries)
    print(
        json.dumps(
            {
                "author": AUTHOR,
                "archive": str(archive_path.relative_to(repo)),
                "sha3_256": archive_digest,
                "entries": len(entries),
                "archive_bytes": archive_path.stat().st_size,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
