"""Fail closed unless the installed official Torch passes the required gate.

Author: Carter Schonwald
"""

from __future__ import annotations

import json

from phase_the_first.toolchains.official_torch import (
    configure_official_torch_runtime,
    verify_inductor_noncontiguous_reshape,
)


def main() -> None:
    print(
        json.dumps(
            {
                "runtime": configure_official_torch_runtime(),
                "semantic_regression": verify_inductor_noncontiguous_reshape(),
            },
            allow_nan=False,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
