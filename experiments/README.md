# Live Experiments

Author: Carter Schonwald

Run Python only through the root `uv` project. From the repository root:

```bash
uv run python experiments/retrieval/synthetic_coordinate/run.py --help
uv run python experiments/language_models/context_phase_factors/run.py --help
uv run python experiments/language_models/nested_provenance_phase_forecast/run.py --help
uv run python experiments/language_models/projective_phase_readout/run.py --help
uv run python experiments/language_models/complex_polar_transport/run.py --help
uv run python experiments/language_models/hierarchical_phase_token/run.py --help
uv run python experiments/language_models/polar_cone_and_angle/run.py --help
fish experiments/language_models/pure_phase_coupled/run_sequence_harmonic.fish 10000
fish experiments/language_models/pure_phase_coupled/run_sequence_harmonic.fish \
  --dataset full_gitenberg_snapshot_v1 \
  --corpus data/gitenberg_full/gitenberg_english_snapshot_v1.bin \
  --spans data/gitenberg_full/gitenberg_english_snapshot_v1_spans.tsv \
  200000
uv run python experiments/packing/search_additive_mode_bases.py
uv run python \
  experiments/language_models/pure_phase_coupled/replay_sampler_batches.py \
  --help
uv run python \
  experiments/language_models/pure_phase_coupled/trace_checkpoint_updates.py \
  --help
uv run python experiments/packing/polar_surface_byte_codebook/run.py --help
uv run python experiments/provenance/hierarchical_residual_forecaster/run.py --help
uv run python experiments/provenance/transition_oracle/run.py --help
uv run python experiments/performance/complex_cartesian_representation/run.py --help
```

## Mechanism map

| Path | Experimental question |
| --- | --- |
| `language_models/phase_scalar_hybrid/` | Can an amplitude-free phase stream plus a smaller scalar stream form a useful language model? |
| `language_models/pure_phase_coupled/` | Can a pure-phase residual use immutable per-layer sequence characters and compact/circular harmonic score atoms? |
| `language_models/polar_cone_and_angle/` | How do paired-real controls, an apex-safe polar cone, and literal scalar angles compare at matched language-model scale? |
| `language_models/hierarchical_phase_token/` | Do typed token, sequence-arrival, and nested source-provenance phase coordinates help under a deterministic score-once protocol? |
| `retrieval/synthetic_coordinate/` | Which relation computation generalizes over held-out synthetic coordinate offsets? |
| `language_models/context_phase_factors/` | Which of the 16 token/sequence/hierarchy/flag phase-factor arms contributes under a fixed prose protocol? |
| `language_models/nested_provenance_phase_forecast/` | Is nested provenance merely decodable, or does its auxiliary objective shape the byte model? |
| `language_models/projective_phase_readout/` | Does gauge-invariant Fubini--Study token readout improve over the ordinary readout path? |
| `language_models/complex_polar_transport/` | How do radius-carrying native complex-polar blocks and globally normalized unit-complex blocks compare with the tensor and parameter-budget controls? |
| `packing/polar_surface_byte_codebook/` | How far apart can 256 byte codes be packed when surface and phase-equivalence metric are independent choices? |
| `packing/search_additive_mode_bases.py` | Which pairwise-coprime primitive modes maximize finite signed-sum coverage at a fixed circuit depth? |
| `phase_circuits/gradient_calculator/` | Can gradient descent recover an inspectable phase-character full adder that composes beyond its training width? |
| `provenance/hierarchical_residual_forecaster/` | Can an explicit bounded path mixture predict multi-step nested provenance transitions coherently? |
| `provenance/transition_oracle/` | Does an independent byte parser agree with the model's hierarchical provenance transition support? |
| `performance/complex_cartesian_representation/` | What is the eager and compiled training-update cost of the same three-layer phase-coupled block when only its 18 complex-linear projections use native-complex versus paired-real execution? |
| `corpora/phase_prose/` | How is the 27-writing provenance-bound corpus built and content-verified? |

Each directory names one live mechanism or support boundary. Revisions use Git;
generated data and result captures may remain content-addressed artifacts. See
[`HISTORY.md`](HISTORY.md) for exact historical source recovery and the reason
each retired checkpoint differs.

Pure-phase coupled runs checkpoint at powers of two plus three geometrically
spaced interior points per doubling, and always at the terminal update. The
sequence-harmonic launcher also records a `.checkpoint-request` path beside the
run journal. Creating that file requests an additional checkpoint at the next
training heartbeat; the trainer removes it only after the checkpoint succeeds.
`replay_sampler_batches.py` reconstructs exact post-checkpoint input batches and
can prove alignment against a later checkpoint's complete sampler state.
`trace_checkpoint_updates.py` performs a diagnostic eager CPU optimizer replay.
It defaults to float32 with explicit CPU thread counts, binds each trace to its
corpus manifest and spans digest, surfaces worst-loss document excerpts, scores
orthogonal-ray epsilon counterfactuals, and can retain resumable intermediate
states. Selected updates may additionally be captured as portable TorchLens
forward/backward bundles. CPU replay follows the exact sampler sequence but is
not numerically identical to compiled BF16 CUDA with fused AdamW.

`language_models/hierarchical_phase_token/run.py` remains the compatibility
entrypoint for the cumulative comparison suite. Its implementation lives in
`src/phase_the_first/hierarchical/`; the five semantic runners above select
typed, ordered comparison presets without copying training or evaluation code.

## Known factoring seams

These are observed recurrences, not requests for a generic framework:

- The cumulative suite still contains about 2,700 lines of three concrete
  self-test harnesses. Extract those tests next; do not invent a generic property framework.
- `CausalByteTransformer` still stores tensor, native-polar, and magnitude-trace
  backbones together and narrows them repeatedly. A small backbone protocol is
  justified when that area is next changed.
- `ModelKind` repeatedly decodes relation computation, value rotation, and nonlinear
  phase coupling from strings. A frozen architecture-arm record is the next
  honest type boundary.
- `coords` in the corpus path means a legacy four-column tensor, not the typed
  sequence/provenance product. Rename or newtype it before extending coordinate
  science.
- Projective and polar rays are unit away from the apex and use the zero section
  at the apex; their documentation should say that explicitly.

The current `phase_scalar_hybrid.v0` intentionally keeps four experiment axes
fixed: a frozen gauge-hemisphere token codebook, the nearest head-compatible
2:1 phase/scalar split (168/88 at width 256), separate phase and scalar
attention graphs, and signed target-relative coherence. Trainable first-quadrant
codes, an exact global 2:1 split, fused phase/scalar attention scores, and pure
resultant-magnitude coherence are distinct future arms, not silent refactors.
