from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def aggregate(run_root: Path, filename: str, keys: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    paths = sorted(run_root.glob("run*/" + filename))
    if not paths:
        raise SystemExit(f"no {filename} files below {run_root}")
    frames = []
    for path in paths:
        frame = pd.read_csv(path)
        frame["run"] = int(path.parent.name.removeprefix("run"))
        frames.append(frame)
    raw = pd.concat(frames, ignore_index=True)
    summary = raw.groupby(keys, as_index=False).agg(
        median_us=("median_us", "median"),
        median_ns_per_token=("ns_per_token", "median"),
        min_ns_per_token=("ns_per_token", "min"),
        max_ns_per_token=("ns_per_token", "max"),
        recurrent_scalars=("recurrent_scalars", "first"),
    )
    summary["tokens_per_second"] = 1e9 / summary["median_ns_per_token"]
    return raw, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    raw, summary = aggregate(
        args.runs,
        "phase_memory_timing.csv",
        ["model", "n", "complex_key_width", "value_width", "modes", "local_window"],
    )
    raw.to_csv(args.out / "phase_memory_timing_raw.csv", index=False)
    summary.to_csv(args.out / "phase_memory_timing.csv", index=False)

    raw, summary = aggregate(
        args.runs,
        "phase_memory_local_windows.csv",
        ["model", "n", "complex_key_width", "value_width", "modes", "local_window"],
    )
    raw.to_csv(args.out / "phase_memory_local_windows_raw.csv", index=False)
    summary.to_csv(args.out / "phase_memory_local_windows.csv", index=False)

    raw, summary = aggregate(
        args.runs,
        "phase_memory_widths.csv",
        ["model", "n", "complex_key_width", "value_width", "modes"],
    )
    raw.to_csv(args.out / "phase_memory_widths_raw.csv", index=False)
    summary.to_csv(args.out / "phase_memory_widths.csv", index=False)

    correctness = []
    for path in sorted(args.runs.glob("run*/phase_memory_correctness.csv")):
        frame = pd.read_csv(path)
        frame["run"] = int(path.parent.name.removeprefix("run"))
        correctness.append(frame)
    all_checks = pd.concat(correctness, ignore_index=True)
    rows = []
    for check, group in all_checks.groupby("check"):
        value = group["value"].iloc[0] if "class" in check else group["value"].max()
        rows.append({"check": check, "value": value})
    pd.DataFrame(rows).to_csv(args.out / "phase_memory_correctness.csv", index=False)


if __name__ == "__main__":
    main()
