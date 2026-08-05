"""Structural regression gates for the modular hierarchical experiment.

Author: Carter Schonwald
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from phase_the_first.hierarchical.source_manifest import (
    build_source_closure_manifest,
    hierarchical_source_closure_manifest,
)
from phase_the_first.hierarchical.suite import parse_args


def run_fresh_python(source: str) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    environment.pop("CUBLAS_WORKSPACE_CONFIG", None)
    return subprocess.run(
        (sys.executable, "-c", source),
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )


def test_package_imports_are_lazy_and_runtime_bootstraps_cublas() -> None:
    program = """
import os
import sys
import phase_the_first
assert 'torch' not in sys.modules
import phase_the_first.hierarchical
assert 'torch' not in sys.modules
import phase_the_first.hierarchical.runtime
assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
assert 'torch' in sys.modules
"""
    completed = run_fresh_python(program)
    assert completed.returncode == 0, completed.stderr


def test_suite_import_bootstraps_cublas_before_torch() -> None:
    program = """
import os
import sys
assert 'torch' not in sys.modules
import phase_the_first.hierarchical.suite
assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
assert 'torch' in sys.modules
"""
    completed = run_fresh_python(program)
    assert completed.returncode == 0, completed.stderr


def test_source_manifest_tracks_membership_and_content(tmp_path: Path) -> None:
    first = tmp_path / "first.py"
    first.write_text("VALUE = 1\n", encoding="utf-8")
    initial = build_source_closure_manifest(tmp_path, path_prefix="fixture")
    assert tuple(binding.path for binding in initial.files) == ("fixture/first.py",)

    second = tmp_path / "second.py"
    second.write_text("VALUE = 2\n", encoding="utf-8")
    expanded = build_source_closure_manifest(tmp_path, path_prefix="fixture")
    assert expanded.aggregate_sha3_256 != initial.aggregate_sha3_256
    assert tuple(binding.path for binding in expanded.files) == (
        "fixture/first.py",
        "fixture/second.py",
    )

    first.write_text("VALUE = 3\n", encoding="utf-8")
    changed = build_source_closure_manifest(tmp_path, path_prefix="fixture")
    assert changed.aggregate_sha3_256 != expanded.aggregate_sha3_256


def test_live_source_manifest_covers_every_hierarchical_module() -> None:
    manifest = hierarchical_source_closure_manifest()
    paths = {binding.path for binding in manifest.files}
    assert "phase_the_first/hierarchical/suite.py" in paths
    assert "phase_the_first/hierarchical/runtime.py" in paths
    assert "phase_the_first/hierarchical/source_manifest.py" in paths
    assert "phase_the_first/hierarchical/complex_polar.py" in paths
    assert "phase_the_first/hierarchical/corpus.py" in paths
    assert "phase_the_first/hierarchical/presets.py" in paths


def test_default_prose_bindings_select_the_27_writing_corpus() -> None:
    args = parse_args(())
    assert args.corpus.name == (
        "phase_prose_corpus_v2_20260804T235352NYC_23e139d6c69c.txt"
    )
    assert args.ledger.name == (
        "phase_prose_sources_v2_20260804T235352NYC_dd1d28538533.jsonl"
    )
