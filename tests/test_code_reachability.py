from __future__ import annotations

from pathlib import Path

from phase_the_first.code_reachability import analyze_repository


def _write(path: Path, source: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")


def test_imported_but_unreferenced_function_is_not_executable_reachable(
    tmp_path: Path,
) -> None:
    _write(tmp_path / "src" / "sample" / "__init__.py", "")
    _write(
        tmp_path / "src" / "sample" / "library.py",
        "def unused():\n    open('wrong', 'w')\n",
    )
    _write(
        tmp_path / "src" / "sample" / "runner.py",
        "from sample.library import unused\n"
        "def main():\n    return None\n"
        "if __name__ == '__main__':\n    main()\n",
    )

    result = analyze_repository(tmp_path, source_roots=(tmp_path / "src",))
    root = "sample.runner.<main>"

    assert "sample.runner.main" in result.reachable(root)
    assert "sample.library.unused" not in result.reachable(root)


def test_cross_module_alias_call_propagates_effect(tmp_path: Path) -> None:
    _write(tmp_path / "src" / "sample" / "__init__.py", "")
    _write(
        tmp_path / "src" / "sample" / "library.py",
        "import torch\n"
        "def save_checkpoint(value):\n    torch.save(value, 'checkpoint.pt')\n",
    )
    _write(
        tmp_path / "src" / "sample" / "runner.py",
        "from sample.library import save_checkpoint as publish\n"
        "def main():\n    publish({'step': 1})\n"
        "if __name__ == '__main__':\n    main()\n",
    )

    result = analyze_repository(tmp_path, source_roots=(tmp_path / "src",))
    root = "sample.runner.<main>"

    assert "sample.library.save_checkpoint" in result.reachable(root)
    assert {effect.kind for effect in result.effects_reachable_from(root)} >= {
        "checkpoint_or_tensor_write"
    }


def test_callable_parameter_flow_reaches_cross_module_target(tmp_path: Path) -> None:
    _write(tmp_path / "src" / "sample" / "__init__.py", "")
    _write(
        tmp_path / "src" / "sample" / "library.py",
        "def invoke(callback):\n    callback()\n",
    )
    _write(
        tmp_path / "src" / "sample" / "effect.py",
        "import subprocess\ndef launch():\n    subprocess.run(['worker'])\n",
    )
    _write(
        tmp_path / "src" / "sample" / "runner.py",
        "from sample.effect import launch\n"
        "from sample.library import invoke\n"
        "def main():\n    invoke(launch)\n"
        "if __name__ == '__main__':\n    main()\n",
    )

    result = analyze_repository(tmp_path, source_roots=(tmp_path / "src",))
    root = "sample.runner.<main>"

    assert "sample.effect.launch" in result.reachable(root)
    assert "process_spawn" in {
        effect.kind for effect in result.effects_reachable_from(root)
    }


def test_main_guard_of_imported_module_is_not_reached_by_import(tmp_path: Path) -> None:
    _write(tmp_path / "src" / "sample" / "__init__.py", "")
    _write(
        tmp_path / "src" / "sample" / "imported.py",
        "def main():\n    open('wrong', 'w')\nif __name__ == '__main__':\n    main()\n",
    )
    _write(
        tmp_path / "src" / "sample" / "runner.py",
        "import sample.imported\nif __name__ == '__main__':\n    pass\n",
    )

    result = analyze_repository(tmp_path, source_roots=(tmp_path / "src",))
    reachable = result.reachable("sample.runner.<main>")

    assert "sample.imported.<main>" not in reachable
    assert "sample.imported.main" not in reachable


def test_unresolved_call_is_coverage_gap_not_effect(tmp_path: Path) -> None:
    _write(tmp_path / "src" / "sample" / "__init__.py", "")
    _write(
        tmp_path / "src" / "sample" / "runner.py",
        "def main(callback):\n    callback()\n"
        "if __name__ == '__main__':\n    main(object())\n",
    )

    result = analyze_repository(tmp_path, source_roots=(tmp_path / "src",))

    assert result.opaque_calls
    assert all(effect.kind != "opaque_call" for effect in result.effects)
