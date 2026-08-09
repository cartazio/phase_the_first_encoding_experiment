# Root-257 Repeated Input with Historical Phase Projective Decoder — Terminal Result

Author: Carter Schonwald

Timestamp: 2026-08-09 06:08:26 NYC

## Identity

This is the completed treatment with bytes at roots 1 through 256 of the
order-257 input circle, the byte phase repeated through 260 mutable residual
lanes plus three semantic facts, and the historical Phase joint categorical
decoder: a learned `526 -> 8` all-residual phase observer, fixed centered
orthogonal projective byte codebook, joint eight-ray distance, and logits
`-4 * distance`. The observer used historical Xavier-normal initialization
with gain `sqrt(2)`. Matrices and phases were Euclidean float32; the model ran
under full-graph Inductor compilation.

Board key:
`primephase_root257_singleton_repeated_input_historical_xavier_learned_projective_bit_output_float32_compiled_10k_seed1847293651__2026-08-09_00-58-18_NYC`.
The immutable loaded source commit was
`621091b9cc1f09628ec317f054c9139dc770eb0a` and the matched seed was
`1847293651`.

## Integrity and completion

The board state is `complete`, the full process returned zero, worker stderr is
empty, and the journal contains 10,000 unique measurements, 401 validations,
10,053 total records, and zero parse errors. Validation occurred at step one,
every 25 updates, and step 10,000. The complete record follows the terminal
measurement and checkpoint without a gap.

The full journal SHA3-256 is
`87b8e82d58ea9aa296d320bc5f9973cc254340774bfacc34f16c8334b08b344c`.
The terminal checkpoint restricted-loaded successfully at step 10,000 and has
SHA3-256
`80872d6fe22e6409400c1eb179fe09dc3939459184c69d496ddb032c3d9f78f3`.
The run consumed 105,370,000 target bytes, or 1.235308 effective passes and
4.525263 target bytes per parameter. Total experiment time was 8,467.34
seconds; recorded training time was 6,494.06 seconds. Peak reserved GPU memory
was 7.9883 GiB.

## Trajectory

| Step | Train BPB | IID BPB | OOD BPB | Gradient norm | Steady targets/s |
|---:|---:|---:|---:|---:|---:|
| 1 | 10.31522 | 10.33444 | 10.39059 | 157.08026 | compile step |
| 25 | 10.03948 | 9.99446 | 10.05532 | 56.44060 | 15,660 |
| 100 | 9.60872 | 9.40573 | 9.45671 | 34.96227 | 15,612 |
| 250 | 8.11176 | 7.89331 | 7.86338 | 18.75182 | 15,814 |
| 500 | 7.04820 | 6.95053 | 6.94922 | 15.73253 | 16,044 |
| 750 | 6.97410 | 7.01531 | 6.85915 | 18.26310 | 16,122 |
| 1,000 | 6.35410 | 6.27334 | 6.22913 | 13.84510 | 16,158 |
| 2,000 | 4.98727 | 5.06944 | 4.99840 | 5.49099 | 16,205 |
| 5,000 | 3.20726 | 3.69968 | 3.54618 | 10.68980 | 16,235 |
| 7,500 | 3.26486 | 3.32249 | 3.19546 | 4.63253 | 16,241 |
| 10,000 | 2.72808 | 3.15136 | 3.01290 | 3.04985 | 16,243 |

All recorded gradient norms were finite; the optimizer clipped the pre-step
norm to the configured maximum of one. Terminal categorical entropy was
2.318881 nats and terminal logit RMS was 11.260204.

## Interpretation boundary

The circle-input model ultimately learned a coherent language model, but it
was dramatically less update-efficient than the matched binary-input control
using the same historical projective decoder. At step 750, circle input
reported train/IID/OOD BPB `6.97410 / 7.01531 / 6.85915`, while the matched
Euclidean float32 binary-input/projective-output run reported
`3.68359 / 3.80589 / 3.71117`. Thus the output decoder is not the cause of the
previous direct-circular readout failures, but replacing the binary input
codebook with one repeated circular scalar still imposes a large learning
penalty at equal updates.

The 10K terminal IID result `3.15136` is not an equal-compute win over the
1K binary treatment; it uses ten times as many optimizer updates and about ten
times as many target bytes. The experiment supports keeping the historical
joint categorical decoder as a strong readout control while treating repeated
root-257 input as a distinct, substantially slower encoding. It does not test
the future direct-last-eight decoder, learned circular input embeddings,
group-routing highways, class-run packing, or double-nested amplification.
