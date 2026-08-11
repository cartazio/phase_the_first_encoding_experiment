#!/usr/bin/env python3
"""Water-fill per-family support amplitudes from measured demand and sensitivity.

Inputs are the geometry census (realized coefficient reach per family) and the
sensitivity probe (resolution damage per unit relative error). The damage
model: snapping a family to a finite phase grid injects coefficient error
with RMS proportional to its amplitude ``A_i``, and the probe says one unit of
error relative to the family's realized std costs ``s_i`` BPB. Total expected
snap damage is therefore ``sum_i (s_i / std_i) A_i`` up to a common constant.

Minimizing that under the fixed standardized log-volume budget
``sum_i n_i ln A_i = sum_i n_i ln A_i^base`` gives the water-filling solution

    A_i = clip(lambda n_i std_i / s_i, floor_i, cap_i)

with ``lambda`` solved by bisection on the budget. Floors keep every family's
support strictly containing its realized coefficient reach (so the lift and
the trained point remain representable); caps stop near-insensitive families
from absorbing absurd amplitude.

The output plan maps angle-parameter names to bounds and records the budget
audit. Support is reallocated, never grown: the standardized log-volume of
the plan equals the baseline's to numerical tolerance.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


BASE_BOUNDS = {
    "rms_norm_weight": 2.0,
}
DEFAULT_BASE_BOUND = 1.0


def role_of(family: str) -> str:
    if family.endswith("bias_angles"):
        return "linear_bias"
    if "norm" in family.lower():
        return "rms_norm_weight"
    if family.startswith("embedding") or family == "codebook":
        return "embedding_weight"
    return "linear_weight"


def base_bound(family: str) -> float:
    return BASE_BOUNDS.get(role_of(family), DEFAULT_BASE_BOUND)


def build_plan(
    census_rows: list[dict],
    sensitivity: dict[tuple[str, str], dict],
    variant: str,
    *,
    floor_margin: float,
    cap_multiplier: float,
    minimum_sensitivity: float,
) -> dict[str, object]:
    reach: dict[str, dict[str, float]] = {}
    for row in census_rows:
        if row.get("variant") != variant:
            continue
        for family in row["families"]:
            name = family["family"]
            entry = reach.setdefault(
                name,
                {
                    "scalars": family["scalars"],
                    "amplitude": family["amplitude"],
                    "max_utilization": 0.0,
                },
            )
            entry["max_utilization"] = max(
                entry["max_utilization"], family["support_utilization"]["max"]
            )

    families = []
    for name, entry in sorted(reach.items()):
        probe = sensitivity.get((variant, name))
        if probe is None:
            raise KeyError(f"no sensitivity record for {variant}:{name}")
        amplitude = entry["amplitude"]
        floor = min(
            amplitude * cap_multiplier,
            max(1.0e-3, entry["max_utilization"] * amplitude * floor_margin),
        )
        families.append(
            {
                "family": name,
                "scalars": int(entry["scalars"]),
                "base_bound": amplitude,
                "floor": floor,
                "cap": amplitude * cap_multiplier,
                "weight": max(probe["resolution_sensitivity_mean"], minimum_sensitivity)
                / max(probe["emitted_std_mean"], 1.0e-9),
            }
        )

    budget = sum(item["scalars"] * math.log(item["base_bound"]) for item in families)

    def allocated(lam: float) -> list[float]:
        # Interior stationarity of sum_i W_i A_i - lam sum_i n_i ln A_i is
        # A_i = lam n_i / W_i, then clipped to [floor, cap].
        return [
            min(
                item["cap"],
                max(item["floor"], lam * item["scalars"] / item["weight"]),
            )
            for item in families
        ]

    def volume(lam: float) -> float:
        return sum(
            item["scalars"] * math.log(bound)
            for item, bound in zip(families, allocated(lam), strict=True)
        )

    low, high = 1.0e-9, 1.0e9
    if volume(low) > budget:
        raise ValueError("floors alone exceed the log-volume budget")
    for _ in range(200):
        middle = math.sqrt(low * high)
        if volume(middle) < budget:
            low = middle
        else:
            high = middle
    lam = math.sqrt(low * high)
    bounds = allocated(lam)

    plan_families = {}
    for item, bound in zip(families, bounds, strict=True):
        plan_families[item["family"]] = {
            "bound": bound,
            "base_bound": item["base_bound"],
            "floor": item["floor"],
            "cap": item["cap"],
            "scalars": item["scalars"],
            "damage_weight": item["weight"],
            "at_floor": bound <= item["floor"] * (1.0 + 1.0e-9),
            "at_cap": bound >= item["cap"] * (1.0 - 1.0e-9),
        }
    achieved = sum(
        item["scalars"] * math.log(bound)
        for item, bound in zip(families, bounds, strict=True)
    )
    return {
        "kind": "support_plan",
        "variant": variant,
        "law": "water_filled_resolution_damage_under_fixed_log_volume",
        "lambda": lam,
        "log_volume_budget": budget,
        "log_volume_achieved": achieved,
        "log_volume_error": achieved - budget,
        "floor_margin": floor_margin,
        "cap_multiplier": cap_multiplier,
        "families": plan_families,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--census", type=Path, required=True)
    parser.add_argument("--sensitivity-rollup", type=Path, required=True)
    parser.add_argument("--variant", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--floor-margin", type=float, default=1.25)
    parser.add_argument("--cap-multiplier", type=float, default=4.0)
    parser.add_argument("--minimum-sensitivity", type=float, default=1.0e-5)
    arguments = parser.parse_args()

    census_rows = [
        json.loads(line)
        for line in arguments.census.open(encoding="utf-8")
        if '"geometry_census"' in line
    ]
    rollup = json.loads(arguments.sensitivity_rollup.read_text(encoding="utf-8"))
    sensitivity = {
        (row["variant"], row["family"]): row for row in rollup["families"]
    }

    plans = {
        variant: build_plan(
            census_rows,
            sensitivity,
            variant,
            floor_margin=arguments.floor_margin,
            cap_multiplier=arguments.cap_multiplier,
            minimum_sensitivity=arguments.minimum_sensitivity,
        )
        for variant in arguments.variant
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(
            {
                "kind": "support_plan_set",
                "census": str(arguments.census),
                "sensitivity_rollup": str(arguments.sensitivity_rollup),
                "plans": plans,
            },
            indent=1,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    for variant, plan in plans.items():
        spread = [item["bound"] for item in plan["families"].values()]
        print(
            json.dumps(
                {
                    "variant": variant,
                    "bound_min": min(spread),
                    "bound_max": max(spread),
                    "log_volume_error": plan["log_volume_error"],
                    "at_floor": sum(
                        1 for item in plan["families"].values() if item["at_floor"]
                    ),
                    "at_cap": sum(
                        1 for item in plan["families"].values() if item["at_cap"]
                    ),
                }
            )
        )


if __name__ == "__main__":
    main()
