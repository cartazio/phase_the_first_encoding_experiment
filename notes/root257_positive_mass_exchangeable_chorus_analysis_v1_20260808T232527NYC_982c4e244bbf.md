# Exchangeable Positive Circular Voters Collapse Back to One Harmonic

Author: Carter Schonwald

Created: 2026-08-08 23:25:27 America/New_York

Status: accepted mathematical limit and live equal-step observation. The
positive-mass 10K run remains active; this is not a terminal treatment result.

## Entities kept separate

This analysis compares three output laws, not three names for one model:

1. learned binary-input/eight-axis-projective-output control;
2. repeated-root-257-input/direct-summed-cosine output;
3. repeated-root-257-input/direct-positive-category-mass output.

Treatments 2 and 3 share the repeated root-257 input and all 263 direct final
residual voters. Treatment 1 has the same seed, corpus, FP32 compilation, and
approximately equal backbone size, but uses binary input and a learned
`526 -> 8` output projection. Therefore comparison 2 versus 3 isolates the
direct output aggregation change much more narrowly than comparison with 1.

## Exact aligned-voter limit

The positive-mass decoder computes, before candidate-wise centering,

```text
L(x) = log((1/J) * sum_j exp(kappa*cos(phi_j-theta_x))),  J=263.
```

If all residual voters align at one phase `phi`, then every summand is equal and

```text
L(x) = kappa*cos(phi-theta_x).
```

Candidate-wise centering subtracts only an `x`-independent scalar and therefore
does not change the categorical distribution. In this limit the positive-mass
decoder is exactly a single oriented first-harmonic circular logit decoder.

The retired summed-cosine head computes

```text
S(x) = s * (sum_j cos(phi_j-theta_x)).
```

Under the same aligned state,

```text
S(x) = (s*J)*cos(phi-theta_x).
```

Thus the two heads become the same categorical family, with effective
concentrations `kappa` and `s*J`. Positive mass adds representational capacity
only while the voters retain distinct modes. It does not guarantee that
training will preserve those modes.

## Why the aligned state is easy

The live positive-mass baseline gives every direct voter the same candidate
roots, unit trust, shared concentration, and target-category objective. The
backbone parameters and emitted phases are not identically initialized, but
the output law is permutation-symmetric across voters. At an aligned state the
readout gradient law is the same for every voter, so a coherent chorus is a
stable, easy solution.

This is not destructive cancellation. It is loss of intended mixture capacity
through mode collapse. A multimodal positive mixture remains mathematically
available but is not used by the observed optimization trajectory.

## Equal-step evidence

All numbers below are validation records from their primary append-only run
journals. `Positive IID - summed IID` is small and changes sign; both direct
circular treatments remain far worse than the learned projective control.

| Step | Binary/projective IID | Summed-cosine IID | Positive-mass IID | Positive - summed |
| ---: | ---: | ---: | ---: | ---: |
| 25 | 5.948059 | 7.259075 | 7.282620 | +0.023545 |
| 50 | 5.529170 | 7.224130 | 7.229511 | +0.005381 |
| 75 | 5.239740 | 7.190089 | 7.195448 | +0.005359 |
| 100 | 5.089064 | 7.175074 | 7.176743 | +0.001669 |
| 125 | 4.978004 | 7.161698 | 7.158499 | -0.003199 |
| 150 | 4.871057 | 7.145092 | 7.148704 | +0.003612 |
| 175 | 4.766269 | 7.137389 | 7.153105 | +0.015716 |
| 200 | 4.695417 | 7.122659 | 7.128041 | +0.005382 |
| 225 | 4.603826 | 7.109384 | 7.117709 | +0.008325 |
| 250 | 4.537560 | 7.107399 | 7.099508 | -0.007891 |
| 275 | 4.484750 | 7.092974 | 7.087288 | -0.005686 |

Positive-mass readout telemetry:

| Step | Shared concentration | Voter coherence | Category entropy (nats) | Logit RMS |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1.000000 | 0.463256 | 5.500958 | 0.308463 |
| 25 | 1.007270 | 0.927770 | 5.362550 | 0.658390 |
| 100 | 1.030850 | 0.980750 | 5.333110 | 0.714250 |
| 175 | 1.054530 | 0.983370 | 5.323620 | 0.732980 |
| 250 | 1.078550 | 0.986590 | 5.313740 | 0.752070 |
| 275 | 1.086730 | 0.987820 | 5.310220 | 0.758850 |

The main early change is voter alignment, not kernel sharpening. By step 100
the voters are already approximately a single chorus, and the two direct
circular decoders consequently follow nearly the same BPB trajectory.

## Primary evidence

```text
binary/projective comparator:
logs/phase_prime_fp16/primephase_euclidean_float32_compiled_every_step_logs_val25_1k_seed1847293651__2026-08-08_16-17-25_NYC.ndjson

summed-cosine treatment:
logs/productofmadnese/primephase_root257_singleton_fixed_repeated_input_direct_summed_circular_logits_learned_raw_inverse_residual_scale_float32_compiled_10k_seed1847293651__2026-08-08_21-56-37_NYC__admitted_10k.ndjson

positive-mass treatment:
logs/productofmadnese/primephase_root257_singleton_repeated_input_positive_mass_votes_unit_concentration_float32_compiled_10k_seed1847293651__2026-08-08_23-13-06_NYC__admitted_10k.ndjson

positive-mass source commit:
4fb55a005f08758db6f931915073ad3e7ae2ada1
```

The dashboard at `http://127.0.0.1:6015/` indexed the live positive-mass
journal with zero parse errors at the observation cutoff.

## Consequences for later cells

- Do not interpret positive mass alone as independent categorical channels.
- Per-lane `alpha_j` trust and `beta_j` precision are useful axes only if their
  parameterization and initialization actually break exchangeability.
- Normalize each lane kernel before weighting if `beta_j` is intended to mean
  precision independently of total trust.
- Seeded nonidentical initialization is a causal axis, not an implementation
  detail.
- Learned projected voter banks or structurally assigned lane groups can create
  distinct observations; merely copying the same voter more times cannot.
- Do not add a generic disagreement penalty that rewards confidently wrong
  votes. Specialization should be expressed through observation, precision,
  trust, or abstention.

The running baseline should continue unless Carter explicitly terminates it.
Its later trajectory remains useful evidence about whether a nearly collapsed
positive mixture eventually escapes or stays in the one-harmonic regime.
