# Phase byte carrier experiment

The selected experiment is under:

- `experiments/phase_byte/`
- `results/phase_byte_final/RESULTS.md`

The byte carrier uses characters of `Z/256Z`. Componentwise phase multiplication
implements modular addition, conjugate multiplication implements subtraction,
and radius is independent emphasis. A CRT variant implements bounded ordinary
integer sums and signed differences. Trained controls distinguish the carrier
from the product law, random phase codes, and learned embeddings.

Run `experiments/phase_byte/run.sh` to reproduce the three-seed evidence and C++
long-horizon benchmark.
