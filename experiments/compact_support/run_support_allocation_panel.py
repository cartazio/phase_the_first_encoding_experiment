"""Run the equal-volume support-allocation panel.

The source treatment is the archived radius-three fan-in law.  Its product-box
volume is measured after normalizing every coefficient by the initialization
target standard deviation.  The comparison treatment gives every coefficient
the same number of target standard deviations while preserving that normalized
product volume exactly.

Each storage arm has a native-real control with the exact same materialized
initial operator.  All arms share named training and validation streams.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import torch
from compact_support_linear import CompactBoxEmbedding, CompactBoxLinear
from observed_compact_harness import (
    FAN_IN_RADIUS_SUPPORT,
    XAVIER_SIGMA_SUPPORT,
    ByteLanguageModel,
    Config,
    initialize_named_effective_operators_,
    run,
    support_budget_summary,
    volume_matched_xavier_sigma_scale,
)
from torch import Tensor, nn


def _effective_operators(model: nn.Module) -> dict[str, Tensor]:
    result: dict[str, Tensor] = {}
    for name, module in model.named_modules():
        if isinstance(module, (nn.Linear, nn.Embedding)):
            result[name] = module.weight.detach()
        elif isinstance(module, CompactBoxLinear):
            result[name] = module.effective_weight.detach()
        elif isinstance(module, CompactBoxEmbedding):
            result[name] = (
                module.coefficient_bound * torch.sin(module.theta)
            ).detach()
    return result


def _initialized_model(config: Config) -> tuple[ByteLanguageModel, dict[str, object]]:
    torch.manual_seed(config.seed)
    model = ByteLanguageModel(config)
    record = initialize_named_effective_operators_(model, config)
    return model, record


def _pair_audit(vanilla: Config, compact: Config) -> dict[str, object]:
    vanilla_model, vanilla_record = _initialized_model(vanilla)
    compact_model, compact_record = _initialized_model(compact)
    left = _effective_operators(vanilla_model)
    right = _effective_operators(compact_model)
    if left.keys() != right.keys():
        raise RuntimeError("paired models do not expose the same named operators")
    maximum = max(float((left[name] - right[name]).abs().max()) for name in left)
    equal = sum(torch.equal(left[name], right[name]) for name in left)
    tokens = torch.arange(vanilla.context, dtype=torch.int64)[None, :].repeat(2, 1)
    with torch.no_grad():
        vanilla_logits = vanilla_model(tokens)
        compact_logits = compact_model(tokens)
    logit_difference = vanilla_logits - compact_logits
    audit = {
        "operator_count": len(left),
        "bitwise_equal_operator_count": equal,
        "maximum_effective_operator_abs_difference": maximum,
        "initial_logits_bitwise_equal": torch.equal(vanilla_logits, compact_logits),
        "initial_logits_maximum_abs_difference": float(logit_difference.abs().max()),
        "initial_logits_rms_difference": float(
            torch.sqrt(logit_difference.double().square().mean())
        ),
        "canonical_operator_sha3_256": vanilla_record[
            "canonical_operator_sha3_256"
        ],
        "vanilla_effective_operator_sha3_256": vanilla_record[
            "effective_operator_sha3_256"
        ],
        "compact_effective_operator_sha3_256": compact_record[
            "effective_operator_sha3_256"
        ],
    }
    if equal != len(left) or maximum != 0.0 or not audit["initial_logits_bitwise_equal"]:
        raise RuntimeError(f"storage pair is not exact at initialization: {audit}")
    return audit


def _cross_law_audit(fan: Config, sigma: Config) -> dict[str, object]:
    fan_model, fan_record = _initialized_model(fan)
    sigma_model, sigma_record = _initialized_model(sigma)
    left = _effective_operators(fan_model)
    right = _effective_operators(sigma_model)
    if left.keys() != right.keys():
        raise RuntimeError("support laws do not expose the same named operators")
    differences = [left[name] - right[name] for name in left]
    maximum = max(float(item.abs().max()) for item in differences)
    squared = sum(item.double().square().sum() for item in differences)
    scalars = sum(item.numel() for item in differences)
    tokens = torch.arange(fan.context, dtype=torch.int64)[None, :].repeat(2, 1)
    with torch.no_grad():
        fan_logits = fan_model(tokens)
        sigma_logits = sigma_model(tokens)
    logit_difference = fan_logits - sigma_logits
    return {
        "canonical_operator_sha3_256_equal": (
            fan_record["canonical_operator_sha3_256"]
            == sigma_record["canonical_operator_sha3_256"]
        ),
        "effective_operator_sha3_256_equal": (
            fan_record["effective_operator_sha3_256"]
            == sigma_record["effective_operator_sha3_256"]
        ),
        "maximum_effective_operator_abs_difference": maximum,
        "effective_operator_rms_difference": float(torch.sqrt(squared / scalars)),
        "initial_logits_maximum_abs_difference": float(
            logit_difference.abs().max()
        ),
        "initial_logits_rms_difference": float(
            torch.sqrt(logit_difference.double().square().mean())
        ),
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def _role(name: str) -> str:
    return re.sub(r"^blocks\.\d+\.", "blocks.*.", name)


def _summarize_arm(path: Path, expected_steps: int) -> dict[str, object]:
    records = _read_jsonl(path)
    headers = [record for record in records if record["kind"] == "header"]
    heartbeats = [record for record in records if record["kind"] == "heartbeat"]
    if len(headers) != 1 or not heartbeats or heartbeats[-1]["step"] != expected_steps:
        raise RuntimeError(f"incomplete arm journal {path}")
    by_parameter: dict[str, dict[str, int]] = {}
    for heartbeat in heartbeats:
        optimizer = heartbeat.get("observed_optimizer")
        if optimizer is None:
            continue
        for name, local in optimizer["by_parameter"].items():
            target = by_parameter.setdefault(name, {"hits": 0, "proposals": 0})
            target["hits"] += int(local["hard_stop_hits"])
            target["proposals"] += int(local["proposal_scalars"])
    by_role: dict[str, dict[str, int]] = {}
    for name, local in by_parameter.items():
        target = by_role.setdefault(_role(name), {"hits": 0, "proposals": 0})
        target["hits"] += local["hits"]
        target["proposals"] += local["proposals"]

    def rows(source: dict[str, dict[str, int]]) -> list[dict[str, object]]:
        return sorted(
            (
                {
                    "name": name,
                    "hard_stop_hits": local["hits"],
                    "proposal_scalars": local["proposals"],
                    "hard_stop_fraction": local["hits"] / local["proposals"],
                }
                for name, local in source.items()
            ),
            key=lambda row: float(row["hard_stop_fraction"]),
            reverse=True,
        )

    total_hits = sum(local["hits"] for local in by_parameter.values())
    total_proposals = sum(local["proposals"] for local in by_parameter.values())
    return {
        "path": str(path),
        "header": headers[0],
        "best_validation_bpb": min(float(item["validation_bpb"]) for item in heartbeats),
        "final_validation_bpb": float(heartbeats[-1]["validation_bpb"]),
        "final_train_bpb": float(heartbeats[-1]["train_bpb"]),
        "heartbeats": len(heartbeats),
        "cumulative_hard_stop_hits": total_hits,
        "cumulative_proposal_scalars": total_proposals,
        "cumulative_hard_stop_fraction": (
            total_hits / total_proposals if total_proposals else 0.0
        ),
        "by_parameter": rows(by_parameter),
        "by_role": rows(by_role),
    }


def _write_summary(
    output_dir: Path,
    arms: dict[str, tuple[Config, Path]],
    audits: dict[str, object],
) -> dict[str, object]:
    summaries = {
        name: _summarize_arm(path, config.steps)
        for name, (config, path) in arms.items()
    }
    fan_tax = (
        float(summaries["compact_fan_in"]["final_validation_bpb"])
        - float(summaries["vanilla_fan_in"]["final_validation_bpb"])
    )
    sigma_tax = (
        float(summaries["compact_xavier_sigma"]["final_validation_bpb"])
        - float(summaries["vanilla_xavier_sigma"]["final_validation_bpb"])
    )
    result = {
        "law": "equal_standardized_product_box_volume",
        "audits": audits,
        "arms": summaries,
        "comparisons": {
            "fan_in_storage_tax_final_bpb": fan_tax,
            "xavier_sigma_storage_tax_final_bpb": sigma_tax,
            "compact_sigma_minus_compact_fan_final_bpb": (
                float(summaries["compact_xavier_sigma"]["final_validation_bpb"])
                - float(summaries["compact_fan_in"]["final_validation_bpb"])
            ),
            "vanilla_sigma_minus_vanilla_fan_final_bpb": (
                float(summaries["vanilla_xavier_sigma"]["final_validation_bpb"])
                - float(summaries["vanilla_fan_in"]["final_validation_bpb"])
            ),
        },
    }
    target = output_dir / "summary.json"
    target.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--fan-in-radius", type=float, default=3.0)
    parser.add_argument("--initial-sigma-limit", type=float, default=1.5)
    arguments = parser.parse_args()

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    output_dir = Path(arguments.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    base = Config(
        variant="compact",
        corpus=arguments.corpus,
        support_law=FAN_IN_RADIUS_SUPPORT,
        support_scale=arguments.fan_in_radius,
        initial_sigma_limit=arguments.initial_sigma_limit,
        steps=arguments.steps,
    )
    matched_sigma = volume_matched_xavier_sigma_scale(base)
    sigma_base = replace(
        base,
        support_law=XAVIER_SIGMA_SUPPORT,
        support_scale=matched_sigma,
    )
    arms = {
        "vanilla_fan_in": (
            replace(base, variant="vanilla"),
            output_dir / "vanilla_fan_in.jsonl",
        ),
        "compact_fan_in": (base, output_dir / "compact_fan_in.jsonl"),
        "vanilla_xavier_sigma": (
            replace(sigma_base, variant="vanilla"),
            output_dir / "vanilla_xavier_sigma.jsonl",
        ),
        "compact_xavier_sigma": (
            sigma_base,
            output_dir / "compact_xavier_sigma.jsonl",
        ),
    }
    audits: dict[str, object] = {
        "fan_in_pair": _pair_audit(
            arms["vanilla_fan_in"][0], arms["compact_fan_in"][0]
        ),
        "xavier_sigma_pair": _pair_audit(
            *[arms[name][0] for name in ("vanilla_xavier_sigma", "compact_xavier_sigma")]
        ),
        "compact_cross_law": _cross_law_audit(base, sigma_base),
        "fan_in_support_budget": support_budget_summary(base),
        "xavier_sigma_support_budget": support_budget_summary(sigma_base),
        "volume_matched_sigma_scale": matched_sigma,
    }
    (output_dir / "panel_config.json").write_text(
        json.dumps(
            {
                "arms": {name: asdict(config) for name, (config, _path) in arms.items()},
                "audits": audits,
            },
            indent=2,
        )
        + "\n"
    )

    for name, (config, path) in arms.items():
        print(json.dumps({"kind": "arm_start", "name": name, "path": str(path)}))
        run(config, path)
        summary = _write_summary(output_dir, arms, audits) if all(
            arm_path.exists() for _arm_config, arm_path in arms.values()
        ) else None
        print(
            json.dumps(
                {
                    "kind": "arm_complete",
                    "name": name,
                    "summary_available": summary is not None,
                }
            ),
            flush=True,
        )
    summary = _write_summary(output_dir, arms, audits)
    print(json.dumps({"kind": "panel_complete", "summary": summary["comparisons"]}))


if __name__ == "__main__":
    main()
