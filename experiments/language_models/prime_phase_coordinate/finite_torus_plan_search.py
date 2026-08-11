#!/usr/bin/env python3
"""Matched mechanism-grid runner for finite-torus precision plans.

Each JSONL row declares one compact support assignment. All arms reuse the same
model seed, byte batches, evaluation windows, architecture, and training law;
only the roots-of-unity support plan changes. The runner imports the checked
plan compiler and matched Qwen/phase screen rather than copying either model.

Example plan row::

    {"name":"attention10_readout10","default_bits":8,
     "rules":["blocks.*.attention.*=10","readout=10"]}

Author: Carter Schonwald + OpenAI GPT-5.6 Pro research helper
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import cast

import torch

from compact_phase_qwen_screen import (
    ScreenConfig,
    Variant,
    corpus_sha3_12,
    git_commit,
    prepare_data,
    train_variant,
)
from phase_the_first.circle_grid_optimizer import GridOffsetStrategy


@dataclass(frozen=True)
class PlanArm:
    name: str
    default_bits: int | None
    linear_bits: int | None = None
    embedding_bits: int | None = None
    rms_norm_bits: int | None = None
    rules: tuple[str, ...] = ()
    start_step: int = 1
    offset_strategy: GridOffsetStrategy = "zero"

    @classmethod
    def from_record(cls, record: object, *, line_number: int) -> PlanArm:
        if not isinstance(record, dict):
            raise TypeError(f"plan line {line_number} must be a JSON object")
        allowed = {
            "name",
            "default_bits",
            "linear_bits",
            "embedding_bits",
            "rms_norm_bits",
            "rules",
            "start_step",
            "offset_strategy",
        }
        unknown = set(record) - allowed
        if unknown:
            raise ValueError(
                f"plan line {line_number} has unknown keys: {sorted(unknown)}"
            )
        name = record.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError(f"plan line {line_number} needs a nonempty name")
        raw_rules = record.get("rules", [])
        if not isinstance(raw_rules, list) or not all(
            isinstance(rule, str) for rule in raw_rules
        ):
            raise TypeError(f"plan line {line_number} rules must be strings")

        def optional_int(key: str) -> int | None:
            value = record.get(key)
            if value is None:
                return None
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"plan line {line_number} {key} must be an integer")
            return value

        start_step = optional_int("start_step")
        raw_offset_strategy = record.get("offset_strategy", "zero")
        if raw_offset_strategy not in ("zero", "harmonic_mean"):
            raise ValueError(
                f"plan line {line_number} has unknown offset_strategy "
                f"{raw_offset_strategy!r}"
            )
        return cls(
            name=name,
            default_bits=optional_int("default_bits"),
            linear_bits=optional_int("linear_bits"),
            embedding_bits=optional_int("embedding_bits"),
            rms_norm_bits=optional_int("rms_norm_bits"),
            rules=tuple(cast(list[str], raw_rules)),
            start_step=1 if start_step is None else start_step,
            offset_strategy=cast(GridOffsetStrategy, raw_offset_strategy),
        )


def load_plan(path: Path) -> tuple[PlanArm, ...]:
    arms: list[PlanArm] = []
    names: set[str] = set()
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        arm = PlanArm.from_record(json.loads(line), line_number=line_number)
        if arm.name in names:
            raise ValueError(f"duplicate plan name {arm.name!r}")
        names.add(arm.name)
        arms.append(arm)
    if not arms:
        raise ValueError("finite-torus plan file contains no arms")
    return tuple(arms)


def file_sha3_12(path: Path) -> str:
    return hashlib.sha3_256(path.read_bytes()).hexdigest()[:12]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--plan-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--variant",
        choices=("qwen_micro_compact", "phase_realqk_compact"),
        required=True,
    )
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--length", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20260810)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--evaluation-batches", type=int, default=8)
    arguments = parser.parse_args()

    torch.set_num_threads(max(1, arguments.threads))
    arms = load_plan(arguments.plan_file)
    base = ScreenConfig(
        corpus=str(arguments.corpus),
        steps=arguments.steps,
        batch=arguments.batch,
        length=arguments.length,
        seed=arguments.seed,
        threads=arguments.threads,
        evaluation_batches=arguments.evaluation_batches,
        phase_grid_bits=(),
    )
    data = prepare_data(base)
    header = {
        "kind": "header",
        "base_config": asdict(base),
        "variant": arguments.variant,
        "corpus_sha3_12": corpus_sha3_12(arguments.corpus),
        "plan_file": str(arguments.plan_file),
        "plan_sha3_12": file_sha3_12(arguments.plan_file),
        "plan_arms": [asdict(arm) for arm in arms],
        "git_commit": git_commit(),
        "torch_version": torch.__version__,
        "torch_threads": torch.get_num_threads(),
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    with arguments.output.open("w", encoding="utf-8") as sink:
        sink.write(json.dumps(header, sort_keys=True) + "\n")
        print(json.dumps(header, sort_keys=True), flush=True)
        for arm in arms:
            config = replace(
                base,
                training_grid_bits=arm.default_bits,
                training_grid_linear_bits=arm.linear_bits,
                training_grid_embedding_bits=arm.embedding_bits,
                training_grid_rms_norm_bits=arm.rms_norm_bits,
                training_grid_rules=arm.rules,
                training_grid_start_step=arm.start_step,
                training_grid_offset_strategy=arm.offset_strategy,
            )
            result = train_variant(cast(Variant, arguments.variant), config, data)
            record = {
                "kind": "result",
                "plan_name": arm.name,
                "plan_request": asdict(arm),
                **result,
            }
            sink.write(json.dumps(record, sort_keys=True) + "\n")
            sink.flush()
            print(json.dumps(record, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
