# Live Experiments

Author: Carter Schonwald

Run Python only through the root `uv` project. From the repository root:

```bash
uv run python experiments/language_models/hierarchical_phase_token/run.py --help
uv run python experiments/language_models/polar_cone_and_angle/run.py --help
uv run python experiments/packing/polar_surface_byte_codebook/run.py --help
uv run python experiments/provenance/hierarchical_residual_forecaster/run.py --help
uv run python experiments/provenance/transition_oracle/run.py --help
```

## Mechanism map

| Path | Experimental question |
| --- | --- |
| `language_models/phase_scalar_hybrid/` | Can an amplitude-free phase stream plus a smaller scalar stream form a useful language model? |
| `language_models/polar_cone_and_angle/` | How do paired-real controls, an apex-safe polar cone, and literal scalar angles compare at matched language-model scale? |
| `language_models/hierarchical_phase_token/` | Do typed token, sequence-arrival, and nested source-provenance phase coordinates help under a deterministic score-once protocol? |
| `packing/polar_surface_byte_codebook/` | How far apart can 256 byte codes be packed when surface and phase-equivalence metric are independent choices? |
| `provenance/hierarchical_residual_forecaster/` | Can an explicit bounded path mixture predict multi-step nested provenance transitions coherently? |
| `provenance/transition_oracle/` | Does an independent byte parser agree with the model's hierarchical provenance transition support? |
| `corpora/phase_prose/` | How is the 27-writing provenance-bound corpus built and content-verified? |

Each directory names one live mechanism or support boundary. Revisions use Git;
generated data and result captures may remain content-addressed artifacts. See
[`HISTORY.md`](HISTORY.md) for exact historical source recovery and the reason
each retired checkpoint differs.

`language_models/hierarchical_phase_token/run.py` is still the cumulative
comparison suite: it carries retrieval and prose tasks plus historical control
arms so old evidence remains comparable. The next library pass should extract
its typed codecs, relations, corpus protocol, and transports before adding thin
mechanism-specific runners. Splitting entry points first would only clone about
8,600 lines.
