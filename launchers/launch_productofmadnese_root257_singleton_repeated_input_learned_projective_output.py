"""Launch repeated root-257 input with the learned projective byte output.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import cast

import launch_productofmadnese_root257_singleton_summed_circular_logits as base

base.TREATMENT_ID = "root257-singleton-repeated-input-learned-projective-output"
base.EXPECTED_BRANCH = (
    "carter/wip/productofmadnese/"
    "root257-singleton-repeated-input-learned-projective-output"
)
base.PHYSICAL_CAP = 18
base.BYTE_OUTPUT = "projective_bits"
# The training schema retains this argument for all heads. The projective head
# does not consume it; the board names that non-application explicitly.
base.SCALE_LAW = "learned_raw_inverse_residual"
base.PROJECTIVE_READOUT_INITIALIZATION = "historical_xavier_normal_sqrt2"
base.PREFLIGHT_EXPECTED_SCALE = 0.0


def new_row(branch: str, commit: str, run_name: str) -> dict[str, object]:
    """Specialize the shared durable row to the input-isolation control."""
    row = base.new_row(branch, commit, run_name)
    row["axes"] = {
        "source_unit": "singleton_byte",
        "input_encoding": "fixed_uniform_root257_roots_1_through_256",
        "input_residual_use": "260_repeated_byte_phases_plus_3_semantic_facts",
        "output_encoding": "fixed_centered_orthogonal_8_bit_arrangements",
        "output_observation": (
            "learned_526_to_8_phase_projection_from_all_263_residuals"
        ),
        "output_kernel": "joint_norm_of_8_projective_ray_distances",
        "aggregation": "negative_4x_joint_distance_then_256_way_softmax",
        "scale_law": "fixed_4_logits_per_radian_projective_distance",
        "root257_scale_law_argument": base.SCALE_LAW,
        "root257_scale_law_applies": False,
        "projective_readout_initialization": (base.PROJECTIVE_READOUT_INITIALIZATION),
        "projective_readout_initialization_applies": True,
        "matrix_parameterization": base.MATRIX_PARAMETERIZATION,
        "phase_dtype": base.PHASE_DTYPE,
        "compilation": "torch_compile_fullgraph_dynamic_false_mode_default",
    }
    source = cast(dict[str, object], row["source"])
    launcher = Path(__file__).resolve()
    source["launcher"] = str(launcher)
    source["launcher_sha3_256"] = base.file_sha3_256(launcher)
    return row


def launch() -> None:
    """Create the board row, then detach the shared preflight/full worker."""
    base.launch_treatment(
        run_name_prefix=(
            "primephase_root257_singleton_repeated_input_"
            "historical_xavier_learned_projective_bit_output_"
            "float32_compiled_10k_"
        ),
        row_builder=new_row,
        launcher_path=Path(__file__).resolve(),
    )


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--board-key")
    return parser.parse_args()


def main() -> None:
    parsed = arguments()
    if parsed.worker:
        if not isinstance(parsed.board_key, str):
            raise ValueError("worker requires --board-key")
        base.worker(parsed.board_key)
    else:
        if parsed.board_key is not None:
            raise ValueError("--board-key is worker-only")
        launch()


if __name__ == "__main__":
    main()
