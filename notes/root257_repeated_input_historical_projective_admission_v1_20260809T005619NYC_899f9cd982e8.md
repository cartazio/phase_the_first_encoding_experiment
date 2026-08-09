# Root-257 Repeated Input with Historical Phase Projective Decoder — Admission

Author: Carter Schonwald

Timestamp: 2026-08-09 00:56:19 NYC

## Treatment identity

This cell maps byte `b` to root `b + 1` of the order-257 circle, so the 256
bytes occupy 256 ordered circular points and root zero remains unused. The
same byte phase initializes 260 mutable residual lanes; three additional lanes
hold the existing semantic input facts.

The output is the historical basic Phase joint categorical decoder, not a
direct-last-eight head and not a circular-vote decoder. It observes sine and
cosine of all 263 final residual phases, applies a learned `526 -> 8` linear
map, retracts those eight observations to phases, measures their projective-ray
distances to the fixed centered orthogonal eight-bit codebook, takes the joint
eight-coordinate vector norm for each of 256 bytes, and trains the logits
`-4 * distance` with one 256-way categorical cross-entropy. The observer weight
uses the historical Xavier-normal initialization with gain `sqrt(2)` and its
bias is zero.

The admitted execution law is Euclidean matrices, float32 phases, full-graph
Inductor compilation with static shapes, 10,000 updates, logical batch 41 by
sequence 257, physical cap 18, every-step measurements, validation every 25
updates, independent logarithmic checkpoints, and the existing Math+SciFi
corpus/split manifest. The dedicated launcher is
`launchers/launch_productofmadnese_root257_singleton_repeated_input_learned_projective_output.py`.

## Source and static gates

The implementation is commit `c3b246d` on branch
`carter/wip/productofmadnese/root257-singleton-repeated-input-learned-projective-output`.
The worktree had no tracked modifications before the CUDA gates; the three
known untracked data/oracle directories were preserved. Ruff checking, Ruff
format checking, strict Pyright, eight focused unit tests, all launcher help
paths, the six-cell root-257 numerical smoke, and the exact non-launching board
row/argument probe passed before this admission.

## CUDA eager/compiled parity

Both comparisons used the pinned UV environment, CUDA, float32, matmul
precision `high`, all five physical chunks of the logical batch, seed
`0xC0FFEE`, repeated root-257 input, projective output, and historical Xavier
observer initialization. CPU OpenMP and MKL thread counts were pinned to one
because the local custom Torch CPU build has a separately diagnosed
multithreaded reduction defect; the compared model path is CUDA.

With zero transformer blocks, eager and compiled weighted losses were
`6.895964401524241` and `6.895964285222496`. The maximum per-chunk loss
difference was `9.5367431640625e-7`. Gradient cosine was exactly `1.0`,
gradient relative L2 was `2.9455756944685163e-8`, maximum absolute gradient
difference was `1.4901161193847656e-8`, and post-step parameter relative L2
was `3.4529067105548705e-11`.

With all 11 transformer blocks, eager and compiled weighted losses were
`7.044468367972025` and `7.044468751767786`, a weighted difference of
`3.837957607055519e-7`; the maximum per-chunk loss difference was
`0.00013971328735351562`. Gradient cosine was `0.999949038028717`, gradient
relative L2 was `0.010111588053405285`, and maximum absolute gradient
difference was `0.004073129966855049`. After the matched optimizer step,
parameter cosine was `0.9999997615814209`, relative L2 was
`0.0007373205735348165`, and maximum absolute difference was
`0.0005998928099870682`.

The full model is not bitwise eager/compiled equivalent and its accumulated
gradient discrepancy is materially larger than the decoder-only discrepancy.
It is nevertheless finite, loss-close, directionally aligned, and uses the
same compiled numerical regime as the established Phase runs. This treatment
is admitted to the launcher's independent compiled one-step preflight; that
preflight must still pass finite metrics, exact treatment metadata, and
restricted checkpoint loading before the 10K worker may start.

## Admission boundary

This document admits only the named input/output cell and only the above
runtime law. It does not admit the future direct-last-eight decoder,
positive-mass circular votes, summed-cosine votes, double-nested amplification,
group routing, or any learned circular decoder. A launcher-created board row,
preflight journal, full journal, checkpoint hashes, and immutable run commit
remain separate runtime evidence.
