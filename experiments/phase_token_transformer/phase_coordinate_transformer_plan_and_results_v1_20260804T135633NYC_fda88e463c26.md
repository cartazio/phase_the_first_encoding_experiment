# Coordinate-modulated phase transformer — plan and first evidence

Author: Carter Schonwald

## Scope

This is a fresh PyTorch research implementation. The supplied trainer and
semantic-cell code are evidence and comparison material, not an architectural
template. Nothing in this experiment subclasses or imports the existing model.

The end state is a trainable transformer in which token state can carry several
typed phase-valued facts or hypotheses, and in which every layer can use those
phases compositionally. The current checkpoint establishes coordinate-aware
attention and nonlinear phase dynamics. It does **not** yet make the token
content embedding itself a sparse phase-moment measure.

## Current mechanism

Each token has an ordinary learned content state `x` and typed coordinates

```text
source/document, paragraph/group, line/span, within-stream position
```

represented by characters of a product of cyclic groups. For coordinate tuple
`g_i`, factor `f`, and harmonic `k`, the fixed character is

```text
chi[f,k](g_i) = exp(2 pi i k g_i[f] / modulus[f]).
```

The exact relative character used by attention is

```text
chi(g_j - g_i) = chi(g_j) conjugate(chi(g_i)).
```

At every layer and head, query content selects a learned combination of these
relative characters and adds it to the ordinary `Q K^T` compatibility. The
value-rotation arms also turn a learned complex mixture of the same relative
characters into a unit rotation and apply it to complex-paired value channels
before aggregation.

### Nonlinear phase operation

The coupled arms add a phase-only nonlinear update before attention. For
complex-paired latent coordinate `z_a`, unit direction `u_a`, and a learned
bias-free complex-linear field `h = W u`:

```text
torque[a] = Im(conjugate(u[a]) h[a])
delta[a]  = pi tanh(max_turn[a]) sigmoid(strength[a]) tanh(torque[a])
z'[a]     = z[a] exp(i delta[a]).
```

This operation is nonlinear in relative phase, globally phase-equivariant, and
preserves every input radius. The CUDA self-test measured:

| invariant | maximum error |
|---|---:|
| global phase equivariance | 2.38e-7 |
| per-coordinate radius preservation | 2.38e-7 |

The mean state change was about `0.06`, so the tested operator was not an
accidental identity.

## Synthetic multiscale relation experiment

The model receives shuffled records with four cyclic coordinates. A query gives
an anchor plus a tuple of relative offsets and asks for the value at the composed
coordinate. Training and evaluation use disjoint *combinations* of offsets;
every individual factor value occurs on both sides.

All arms are three-layer learned transformers. The main 300-step held-out
results were:

| coordinate mechanism | parameters | held-out accuracy | held-out loss |
|---|---:|---:|---:|
| no coordinates | 484,908 | 7.19% | 3.3402 |
| unrelated fixed phase codes + rotation | 491,832 | 65.39% | 1.5112 |
| learned exact relative tables | 485,268 | 99.57% | 0.02190 |
| true group characters, score modulation | 484,908 | 99.80% | 0.00949 |
| true group characters, score + value rotation | 491,832 | 99.77% | 0.01834 |

On a separate paired run, nonlinear phase coupling matched the saturated
score-only arm at 99.80%; coupling plus value rotation reached 99.77%. Thus:

- the multilayer phase mechanism is decisively better than the no-coordinate
  and random-code controls on held-out coordinate compositions;
- value rotation has not earned its extra cost on this task;
- the retrieval task saturates before nonlinear phase dynamics can show value.

## Real-prose byte experiment

The first prose corpus contains seven GITenberg revisions from the declared
`corpora/scisci_gutenberg.toml` manifest. Payload hashes and byte spans were
independently checked after materialization. Document-separated sizes are:

| split | documents | body bytes |
|---|---:|---:|
| train | 5 | 1,687,929 |
| validation | 1 | 935,241 |
| test | 1 | 372,793 |

The model is a three-layer causal byte transformer at sequence length 64. Its
four coordinate factors are document, paragraph, line, and stream position.
At 200 steps on one fresh 256-bit experiment root, validation results were:

| coordinate mechanism | parameters | validation bits/byte | test bits/byte |
|---|---:|---:|---:|
| no coordinate operators | 497,292 | 3.6260 | 3.7031 |
| unrelated fixed phase codes + rotation | 504,216 | 3.5937 | 3.6773 |
| learned exact relative tables | 500,640 | **3.2616** | **3.3687** |
| true group characters, score modulation | 497,292 | 3.3536 | 3.4664 |
| true characters + nonlinear phase coupling | 511,404 | 3.3162 | 3.4325 |

The current evidence says:

- typed phase coordinates improve this short prose smoke over no coordinates
  and unrelated random phase codes;
- nonlinear phase coupling improves over character scoring alone by about
  `0.0374` validation bits/byte on this root;
- learned exact relative tables are better by about `0.0546` validation
  bits/byte than nonlinear phase coupling;
- one root, one corpus split, and 200 updates are trainability evidence, not a
  stable quality ranking.

## Next falsifiable steps

1. **Replicate before believing the prose ranking.** Run at least three fresh
   system-entropy roots with paired batches and report median plus dispersion.
2. **Test the claimed phase advantage.** Train on bounded coordinate distances
   and hierarchy depths, then evaluate on unseen distances, longer contexts,
   and new hierarchy compositions. A learned relative table is allowed to win
   in-range; phase must earn itself through compression or extrapolation.
3. **Make token content phase-native.** Replace the ordinary byte embedding with
   a learned sparse measure of `S` atoms observed through `K` consecutive
   complex moments. Keep amplitude/value payloads separate from group address.
   Compare against a parameter-matched unconstrained complex embedding and real
   embedding.
4. **Represent uncertainty as mixtures.** Spelling-error hypotheses, ambiguous
   grouping, tone, and prosody should be separate typed factors or sparse atoms
   with concentration/radius as confidence. Observed hierarchy and arrival time
   must remain distinct from inferred hypotheses.
5. **Broaden nonlinear phase ablations.** Compare the current coupled torque
   against harmonic products (`z^2`, `z^3`), phase-polynomial mixing, and a
   paired-real implementation. Preserve gauge/equivariance and radius tests for
   every candidate.
6. **Use better prose mixtures.** The seven-book corpus is a smoke substrate,
   not a target training distribution. Add more author/domain diversity and
   structured conversational prose while retaining document/thread split
   boundaries and source provenance.
7. **Integrate only after mechanism evidence.** Do not wire this into the large
   existing Rust trainer until the architecture, VJP needs, checkpoint identity,
   and matched controls are stable enough to justify that coupling.

## Reproduction

From the recovered repository root, using the project-local WSL environment:

```sh
../.venv/bin/python \
  experiments/phase_token_transformer/phase_coordinate_transformer_v1_20260804T135508NYC_46d2df16e37b.py \
  --self-test --device cuda

../.venv/bin/python \
  experiments/phase_token_transformer/phase_coordinate_transformer_v1_20260804T135508NYC_46d2df16e37b.py \
  --task retrieval --steps 300 --batch-size 128 --device cuda

../.venv/bin/python \
  experiments/phase_token_transformer/phase_coordinate_transformer_v1_20260804T135508NYC_46d2df16e37b.py \
  --task prose --steps 200 --batch-size 24 --seq-len 64 --device cuda
```

Omitting `--root` draws a fresh 256-bit root from the system CSPRNG. A recorded
root should be reused only for deliberate replay or paired-arm comparison.
