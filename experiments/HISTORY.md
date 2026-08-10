# Experiment History Recovery Index

Author: Carter Schonwald

## Status and provenance

This is an operational recovery index, not a claim that filenames, commit
messages, or earlier notes are canonical scientific truth. It was reconstructed
from the Git ancestry of the `experiment/phase-scalar-hybrid` branch through
`88ac60874e4e6e5d0738c3081eda96c35e07600c`, then checked against source deltas
and the named Git objects. The source code and recorded experiment artifacts at
each coordinate remain the evidence.

Every command below prints the exact historical file to standard output. Add an
explicit destination redirection only when a working copy is actually needed.

## Reachability (updated 2026-08-10)

The objects these commands name live on the pre-squash lineage branches
(`experiment/phase-scalar-hybrid`, `experiment/polar-native`,
`experiment/paired-real-compile`, `docs/architecture-variant-ledger`), NOT in
`main`'s squashed ancestry. A clone that fetches only `main` cannot resolve
them and every command below fails with "bad object" — this happened in
practice. As of the 2026-08-10 cleanup, each of those branch tips is preserved
by an annotated `archive/<branch-name>` tag, so a full fetch of tags
(`git fetch origin --tags`) is sufficient to make every command work even
after the branches themselves are deleted. All 44 commands in this index were
re-verified working against the archive tags on 2026-08-10.

## Files retired from `experiments/phase_token_transformer`

These files are immutable experiment checkpoints, evidence notes, or analyzers
bound to superseded schemas. Git is their archive; retiring them from the active
tree does not erase them.

### Cumulative typed phase-token runner

#### Coordinate-character attention, v1

- `phase_coordinate_transformer_v1_20260804T135508NYC_46d2df16e37b.py`

  ```sh
  git show 1ca364cc84b8fd1609c72851ff71bcfd56134382:experiments/phase_token_transformer/phase_coordinate_transformer_v1_20260804T135508NYC_46d2df16e37b.py
  ```

  Initial coordinate-character attention and value-rotation experiment. Token
  content was not yet phase-native; later checkpoints retain the coordinate
  controls while changing the token representation.

- `phase_coordinate_transformer_plan_and_results_v1_20260804T135633NYC_fda88e463c26.md`

  ```sh
  git show 1ca364cc84b8fd1609c72851ff71bcfd56134382:experiments/phase_token_transformer/phase_coordinate_transformer_plan_and_results_v1_20260804T135633NYC_fda88e463c26.md
  ```

  Evidence and next-step note for the v1 coordinate-character checkpoint.

#### Sparse phase-moment token codec, v2

- `phase_moment_token_transformer_v2_20260804T144528NYC_8485fb541e4e.py`

  ```sh
  git show 50373cbbb25058207bc3634951ee59a6da2bd426:experiments/phase_token_transformer/phase_moment_token_transformer_v2_20260804T144528NYC_8485fb541e4e.py
  ```

  Adds the sparse phase-moment token codec and a conditioned normalized-correlation
  decoder. It is superseded by the explicit projective ray plus magnitude state.

- `phase_moment_token_transformer_results_v2_20260804T144701NYC_6ea90a316787.md`

  ```sh
  git show 50373cbbb25058207bc3634951ee59a6da2bd426:experiments/phase_token_transformer/phase_moment_token_transformer_results_v2_20260804T144701NYC_6ea90a316787.md
  ```

  Records the v2 codec experiment and decoder-temperature conditioning evidence.

#### Projective token readout, v3

- `phase_projective_token_transformer_v3_20260804T145817NYC_ddf550f920ec.py`

  ```sh
  git show 09531c78aaaa60da455f76d21371cb9aedc2acbc:experiments/phase_token_transformer/phase_projective_token_transformer_v3_20260804T145817NYC_ddf550f920ec.py
  ```

  Adds a unit complex ray, attached log magnitude, and Fubini--Study readout.
  Magnitude still acts only at the output in this checkpoint.

- `phase_projective_token_transformer_results_v3_20260804T145924NYC_eddbecccd289.md`

  ```sh
  git show 09531c78aaaa60da455f76d21371cb9aedc2acbc:experiments/phase_token_transformer/phase_projective_token_transformer_results_v3_20260804T145924NYC_eddbecccd289.md
  ```

  Evidence note for projective readout and its optimization behavior.

#### Block-level magnitude transport, v4

- `phase_projective_magnitude_transport_v4_20260804T150804NYC_afca058c9a5b.py`

  ```sh
  git show 1408ed83b8a93167e2a55c5e5f02cea443daec19:experiments/phase_token_transformer/phase_projective_magnitude_transport_v4_20260804T150804NYC_afca058c9a5b.py
  ```

  Introduces parameter-matched observed-magnitude versus zero-signal residual
  transport inside each block.

- `phase_projective_magnitude_transport_results_v4_20260804T150901NYC_d32e06194c58.md`

  ```sh
  git show 1408ed83b8a93167e2a55c5e5f02cea443daec19:experiments/phase_token_transformer/phase_projective_magnitude_transport_results_v4_20260804T150901NYC_d32e06194c58.md
  ```

  Single-root evidence note; explicitly insufficient as a stable quality ranking.

#### Paired-root magnitude replication, v5

- `phase_projective_magnitude_replication_v5_20260804T151850NYC_05642edef255.py`

  ```sh
  git show 0683aab706ffd78de9520241b9e9f5c22efa7722:experiments/phase_token_transformer/phase_projective_magnitude_replication_v5_20260804T151850NYC_05642edef255.py
  ```

  Leaves the v4 model unchanged while adding paired multi-root execution and
  preservation of individual evaluation-batch losses.

- `phase_projective_magnitude_replication_results_v5_20260804T151935NYC_9bed1cebefbb.md`

  ```sh
  git show 0683aab706ffd78de9520241b9e9f5c22efa7722:experiments/phase_token_transformer/phase_projective_magnitude_replication_results_v5_20260804T151935NYC_9bed1cebefbb.md
  ```

  Replication note rejecting the absolute-magnitude residual operator as a
  quality candidate while retaining it as a negative control.

- `analyze_magnitude_transport_replications_v1_20260804T151850NYC_0b397c80d16c.py`

  ```sh
  git show 0683aab706ffd78de9520241b9e9f5c22efa7722:experiments/phase_token_transformer/analyze_magnitude_transport_replications_v1_20260804T151850NYC_0b397c80d16c.py
  ```

  Strict analyzer bound to the retired v5 paired-root result schema.

#### Observational magnitude diagnostics, v6

- `phase_projective_magnitude_diagnostics_v6_20260804T152819NYC_8a22baf809dc.py`

  ```sh
  git show 039e6451b1425bc534308581165f9c0290c28b80:experiments/phase_token_transformer/phase_projective_magnitude_diagnostics_v6_20260804T152819NYC_8a22baf809dc.py
  ```

  Leaves the v5 computation unchanged while tracing per-layer norms and realized
  residual scales on training batches.

- `phase_projective_magnitude_diagnostics_results_v6_20260804T152859NYC_1db07065cf1e.md`

  ```sh
  git show 039e6451b1425bc534308581165f9c0290c28b80:experiments/phase_token_transformer/phase_projective_magnitude_diagnostics_results_v6_20260804T152859NYC_1db07065cf1e.md
  ```

  Stable-versus-failed-root diagnostic note; it supports dynamical sensitivity
  but does not establish a narrower causal direction.

- `analyze_magnitude_transport_diagnostics_v1_20260804T152819NYC_527ad82150df.py`

  ```sh
  git show 039e6451b1425bc534308581165f9c0290c28b80:experiments/phase_token_transformer/analyze_magnitude_transport_diagnostics_v1_20260804T152819NYC_527ad82150df.py
  ```

  Analyzer bound to the v6 stable/failed replay trace schema.

#### Deterministic runtime boundary, v7

- `phase_projective_deterministic_runtime_v7_20260804T153551NYC_023540df735c.py`

  ```sh
  git show 0af542c670676ca7dbd71d3e0e1a28ba63092ac3:experiments/phase_token_transformer/phase_projective_deterministic_runtime_v7_20260804T153551NYC_023540df735c.py
  ```

  Leaves the v6 model unchanged while enforcing deterministic CUDA policy and
  recording all derived seed domains and effective runtime settings.

- `phase_projective_deterministic_runtime_results_v7_20260804T153616NYC_1110b5928911.md`

  ```sh
  git show 0af542c670676ca7dbd71d3e0e1a28ba63092ac3:experiments/phase_token_transformer/phase_projective_deterministic_runtime_results_v7_20260804T153616NYC_1110b5928911.md
  ```

  Two-process deterministic-replay evidence for the exercised local stack.

### Contextual and hierarchical checkpoints

- `contextual_phase_token_layouts_v8_20260804T162439NYC_abac63f9abb2.py`

  ```sh
  git show 82a43b78f295ee457666528b3261dadc2cb2febe:experiments/phase_token_transformer/contextual_phase_token_layouts_v8_20260804T162439NYC_abac63f9abb2.py
  ```

  Adds the exact ETF byte code, typed context lanes, and native-polar block. The
  later contextual runner retains these controls and extends the protocol.

- `analyze_paired_prose_results_v1_20260804T162439NYC_b119992b95eb.py`

  ```sh
  git show 82a43b78f295ee457666528b3261dadc2cb2febe:experiments/phase_token_transformer/analyze_paired_prose_results_v1_20260804T162439NYC_b119992b95eb.py
  ```

  Paired analyzer frozen to the v8-era prose result schema.

- `analyze_context_factor_screen---draft-v2.py`

  ```sh
  git show d12eb814bcad6982435cdfd5fac4b1e1dda64c0c:experiments/phase_token_transformer/analyze_context_factor_screen---draft-v2.py
  ```

  Strict Walsh analyzer for the retired v10 2^4 context-factor screen.

- `analyze_context_gain_l2_screen---draft-v1.py`

  ```sh
  git show 74f452b8750211a3aa1442155a1b04fec01fcba8:experiments/phase_token_transformer/analyze_context_gain_l2_screen---draft-v1.py
  ```

  Analyzer for the retired v11 learned context-radial-gain L2 screen.

- `contextual_phase_token_layouts---draft-v12.py`

  ```sh
  git show 7e9a687612231a70dcbc1b8e878384ba1749df59:experiments/phase_token_transformer/contextual_phase_token_layouts---draft-v12.py
  ```

  Corrected hierarchical-forecast checkpoint. V13 retains the representation
  while adding the score-once corpus protocol and explicit sampler state.

- `analyze_hierarchical_coordinate_screen_v1_20260804T2037NYC_663cd0661d55.py`

  ```sh
  git show 3b6002810ec092d88b96a20c0d8da4ebccb2039b:experiments/phase_token_transformer/analyze_hierarchical_coordinate_screen_v1_20260804T2037NYC_663cd0661d55.py
  ```

  Historical analyzer comparing corrected v12 metrics with the superseded
  child-local-metric replay.

- `capture_v12_verification_v2_20260804T2042NYC_57e95c5a0bb5.py`

  ```sh
  git show 3b6002810ec092d88b96a20c0d8da4ebccb2039b:experiments/phase_token_transformer/capture_v12_verification_v2_20260804T2042NYC_57e95c5a0bb5.py
  ```

  Verification-capture utility content-bound to one v12 source.

- `build_v12_hierarchical_evidence_bundle_v1_20260804T2050NYC_c75ca6d8e3d9.py`

  ```sh
  git show 3b6002810ec092d88b96a20c0d8da4ebccb2039b:experiments/phase_token_transformer/build_v12_hierarchical_evidence_bundle_v1_20260804T2050NYC_c75ca6d8e3d9.py
  ```

  Content-bound bundle builder for the archived v12 evidence set.

### Standalone runner ancestor and packing specialization

- `evil_paired_phase_lm---draft-v1.py`

  ```sh
  git show 1d6cb1cf079d34fcbff077b65280c78b0040b4e3:experiments/phase_token_transformer/evil_paired_phase_lm---draft-v1.py
  ```

  Final four-arm paired-real checkpoint. The polar-native runner preserves its
  `real`, `phase`, `coord_real`, and `plain_real` controls and adds the distinct
  `polar_native` and `polar_angle` mechanisms.

- `generate_phase_torus_byte_packing_v1_20260804T155050NYC_5bd30249c7e7.py`

  ```sh
  git show 8191af6da60a44bc3ac57207158e5b2e87c4e92e:experiments/phase_token_transformer/generate_phase_torus_byte_packing_v1_20260804T155050NYC_5bd30249c7e7.py
  ```

  Optimizes only the fixed phase-torus surface. The later polar-surface optimizer
  makes surface choice independent of sphere-versus-projective metric choice.

## Important same-path checkpoints

The following files changed semantics without changing paths. These coordinates
name the distinct snapshots directly.

### Paired-real language-model runner

1. Initial compiled real-versus-phase LM:

   ```sh
   git show 3f9332068cd3e761ceffa4bf177119453534aef5:experiments/phase_token_transformer/evil_paired_phase_lm---draft-v1.py
   ```

2. Numbered checkpoints preserved:

   ```sh
   git show 9790108df820ab5edf551d4679290480753633b7:experiments/phase_token_transformer/evil_paired_phase_lm---draft-v1.py
   ```

3. Guarded within-writing validation segments:

   ```sh
   git show 894fb7539779eeadd9c7a33d47ed8b967cdae4d7:experiments/phase_token_transformer/evil_paired_phase_lm---draft-v1.py
   ```

4. Continuous checkpoint training extensions and resume support:

   ```sh
   git show 0192e07dcbac3cd08dca9650734d49a43f71d594:experiments/phase_token_transformer/evil_paired_phase_lm---draft-v1.py
   ```

5. Pre-update checkpoint evaluation:

   ```sh
   git show 9adc903746df6941dd8d379a5b791a2b591b41b9:experiments/phase_token_transformer/evil_paired_phase_lm---draft-v1.py
   ```

6. Parameter-matched coordinate-real control arm:

   ```sh
   git show a9981391e36d67594095d804c2b97801c4f3692f:experiments/phase_token_transformer/evil_paired_phase_lm---draft-v1.py
   ```

7. Shared initialization matched across phase controls:

   ```sh
   git show 0e74344697b47483b45cfee8bbc4cbf4cb252099:experiments/phase_token_transformer/evil_paired_phase_lm---draft-v1.py
   ```

8. Fully plain matched byte-transformer arm added; final paired-only state:

   ```sh
   git show 1d6cb1cf079d34fcbff077b65280c78b0040b4e3:experiments/phase_token_transformer/evil_paired_phase_lm---draft-v1.py
   ```

### Polar-native language-model runner

1. Persistent polar-cone state plus preserved paired-real controls:

   ```sh
   git show 79cf168d48007dc14b440784bb5043752c56789d:experiments/phase_token_transformer/evil_polar_native_lm---draft-v1.py
   ```

2. Literal scalar-angle transformer arm added; current polar-runner state:

   ```sh
   git show 7e18a78f24ddf578b926a542d7431e01ab8474c6:experiments/phase_token_transformer/evil_polar_native_lm---draft-v1.py
   ```

### Contextual phase-token runner

1. V10 makes Cartesian complex values authoritative near the cone apex and
   supplies the quotient-safe context-factor screen:

   ```sh
   git show d12eb814bcad6982435cdfd5fac4b1e1dda64c0c:experiments/phase_token_transformer/contextual_phase_token_layouts---draft-v10.py
   ```

2. V11 adds learned per-factor radial gains and selective L2 regularization:

   ```sh
   git show 74f452b8750211a3aa1442155a1b04fec01fcba8:experiments/phase_token_transformer/contextual_phase_token_layouts---draft-v11.py
   ```

3. Initial v12 separates window-local sequence arrival from nested source
   provenance:

   ```sh
   git show e99fc559f226dcc2693edc24f2dd5ca640a73e24:experiments/phase_token_transformer/contextual_phase_token_layouts---draft-v12.py
   ```

4. Parent-scoped forecast screen added, before the metric identity correction:

   ```sh
   git show 28f1ec7c43e09e5355d704960e560a7b04663fd6:experiments/phase_token_transformer/contextual_phase_token_layouts---draft-v12.py
   ```

5. Forecast metrics corrected to respect parent identity:

   ```sh
   git show 7e9a687612231a70dcbc1b8e878384ba1749df59:experiments/phase_token_transformer/contextual_phase_token_layouts---draft-v12.py
   ```

6. V13 adds deterministic score-once corpus epochs, exhaustive evaluation,
   masked causal-context tails, explicit sampler cursors, and candidate-inert
   schedule/transformer seeds:

   ```sh
   git show d262e56cc11c27d026ab212cede834b10e097c8c:experiments/phase_token_transformer/contextual_phase_token_layouts---draft-v13.py
   ```

No reachable Git object under `experiments/phase_token_transformer` contains a
v9 source path. V10's source comments describe an intermediate v9 mechanism,
but Git does not supply a recovery coordinate, so this index does not invent
one.

### Phase-scalar hybrid migration

1. Original standalone amplitude-free `S1 + scalar` architecture:

   ```sh
   git show 5d82be74458cc7901482ec6715eef3e4645477f8:experiments/phase_token_transformer/evil_phase_scalar_hybrid_lm---draft-v1.py
   ```

2. Packaged source after the 98% Git rename:

   ```sh
   git show 88ac60874e4e6e5d0738c3081eda96c35e07600c:src/phase_the_first/phase_scalar_hybrid.py
   ```

The packaged path is the active source; the former `evil_*` path is a recovery
coordinate, not a second live experiment.
