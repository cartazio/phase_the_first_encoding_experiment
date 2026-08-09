"""Launch the admitted singleton root-257 positive-mass vote treatment.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import cast

import launch_productofmadnese_root257_singleton_summed_circular_logits as base

base.TREATMENT_ID = "root257-singleton-positive-circular-votes"
base.EXPECTED_BRANCH = (
    "carter/wip/productofmadnese/root257-singleton-positive-circular-votes"
)
base.PHYSICAL_CAP = 10
base.BYTE_OUTPUT = "accumulated_positive_root257_circular_votes"
base.SCALE_LAW = "learned_unit_concentration"
base.PREFLIGHT_EXPECTED_SCALE = 1.0


def new_row(branch: str, commit: str, run_name: str) -> dict[str, object]:
    """Specialize the shared durable launcher record to positive voter mass."""
    row = base.new_row(branch, commit, run_name)
    row["axes"] = {
        "source_unit": "singleton_byte",
        "input_encoding": "fixed_uniform_root257_roots_1_through_256",
        "input_residual_use": "260_repeated_byte_phases_plus_3_semantic_facts",
        "output_encoding": "fixed_uniform_root257_roots_1_through_256",
        "output_voters": "all_263_final_residual_phases_direct",
        "output_kernel": "full_support_exponential_oriented_cosine_bump",
        "aggregation": "sum_positive_candidate_mass_then_global_normalization",
        "scale_law": base.SCALE_LAW,
        "initial_particle_concentration": base.PREFLIGHT_EXPECTED_SCALE,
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
    """Create the board row, then detach the preflight/full worker."""
    base.launch_treatment(
        run_name_prefix=(
            "primephase_root257_singleton_repeated_input_positive_mass_votes_"
            "unit_concentration_float32_compiled_10k_"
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
