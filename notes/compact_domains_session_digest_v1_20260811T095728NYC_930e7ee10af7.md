# Compact Domains: A Reading — Weights Settled, Rules Cleaned, Calculators Induced

Author: Carter Schonwald
Scope: the 2026-08-11 session on `cartersotherintern/wip/compact-geometry-units`,
building on the recovered capsule at `carter_intern/wip/unexaminedlarp`.
Every number below has a committed raw journal; the experiment journal entry
for each unit names its files.

## 1. The weight question is closed

Storing every learned coefficient on a circle (`w = A sin θ`) costs nothing —
provided the optimizer lives in the right coordinates. With AdamW moments,
clipping, and decay applied to the *emitted coefficient* and proposals lifted
back to the nearest sine sheet, the circle tax at 200 steps is **−0.00005 BPB
(Qwen-law arm) and +0.000001 BPB (phase-state arm)** against bitwise-paired
real controls, three seeds, zero support-boundary collisions. The earlier
"nearly neutral" hedge is gone: it is parity at seed noise, in both a real-state
and a phase-state architecture. Post-training snapping to 10–12 bit phase
grids stays near-lossless.

What the trained compact space actually looks like (census, 59 operator
families × 3 seeds): angles never leave the principal sine branch (zero sheet
migration anywhere), circular concentration R₁ ≈ 0.98–1.00, support used at
5–65% of its bound depending on operator, per-operator angle entropy 2.8–7.0
bits. Read: **the circle's topology is currently dormant capacity** — training
uses it as a bounded box — and support is a misallocated resource.

On that misallocation: damage sensitivity is concentrated (readout and
first-layer payload maps) and *anti-correlated* with support utilization, so
neither uniform nor utilization-driven bounds are right. Water-filling
amplitudes by measured demand × sensitivity under a fixed log-volume budget is
free at training time and **halves 8-bit snap damage on both arms**; it makes
4–6-bit snapping worse because its damage model is linear and coarse grids
leave the linear regime — the fix is joint amplitude+bits allocation using the
census entropies (queued, not done).

## 2. The architecture gap is encoding conventions, so far all the way down

The phase-state arm's deficit vs the matched Qwen arm was 0.176 BPB after the
optimizer fix. Five never-ablated rules, each varied alone, all help:
round-robin carrier dealing (−0.036), chord observation with and without RMS
(−0.030/−0.033), position-free receiver frames (−0.020), first-layer carrier
fanout (−0.014). The three-rule combination improves every seed (mean −0.048)
and closes **27% of the gap at zero parameter cost**; fanout is provably inert
under round-robin, which recomputes the carrier buckets after it.

The pattern to notice: every localized phase deficit to date — the historic
1.7 BPB head tax (fixed by learned codebooks), these three — has been a
bookkeeping convention masquerading as signal (basepoint choice, input-lane
placement vs head wiring, positional frames leaking into value semantics).
The compact geometry itself keeps being exonerated. Remaining gap: 0.128 BPB.

## 3. Inducing a calculator: the grokking recipe is Euclidean, the cure is spectral

Task: mod-p addition, full table, 50% split — the classic grokking cell. Arms
parameter-matched at ~62.7k (real 62,700 vs phase 62,702 at p=97).

- **Round 1 (wd 0.1, 4k steps):** both arms memorize; validation at chance;
  the phase embedding is a lookup table (harmonic purity 0.04).
- **Round 2 (wd 1.0, 30k):** the *real* arm groks at step 4,600 and its
  embedding census shows the textbook circuit — half the Fourier power in
  four frequencies. The real network invented phases. The phase-native arm
  can no longer even memorize: **weight decay on angle coordinates is
  basepoint attraction, not a simplicity prior** — the canonical grokking
  recipe is Euclidean-specific.
- **Round 3 (decay split: 1.0 Euclidean, 0.0 angles):** memorization returns,
  harmonic purity drifts 0.02→0.135, no generalization. Absence of the wrong
  prior is not presence of the right one.
- **Round 4 (character-concentration prior):** since unit modulus fixes total
  spectral power (Parseval), the only prior expressible on an angle embedding
  is *allocation among characters of ℤ/p*. Penalizing per-lane entropy over
  nontrivial characters (λ=0.1) — irreducibility pressure, trivial character
  excluded as the collapse mode — the phase arm **solves at steps
  3,000/3,200/3,600 across three seeds, beating the real arm's 4,600, with no
  grokking delay at all**: validation rises with train from step ~600.
  Mechanism surprise: no pure character lanes form (best purity ≈0.20); the
  solution is a distributed character mixture that generalizes anyway.

Composite modulus 105 = 3·5·7 flips the ranking: the real arm speeds up
(3,000 — CRT subgroup shortcuts suit unconstrained features) while the primed
phase arm slows (6,800) though with stronger per-lane structure (purity 0.35,
order-5 and order-35 characters appearing). Prime moduli reward
irreducibility pressure; cheap factors reward decomposition. In flight:
139-prime vs 143 = 11·13 (magnitude-matched, medium factors), the λ
dose-response (0.03/0.3/1.0), and the prior-vs-spread-init decomposition.

Constructively settled on the side: the architecture *already contains* an
exact finite-precision mod-p adder (carrier convolutions are integer angle
arithmetic mod τ; coherent value transport composes rotors exactly; the
linear readout is a harmonic scorer). Expressibility was never the question;
the training path was — and one term of representation theory in the loss
answers it at prime modulus.

## 4. What this buys, and the open forks

The session's one-sentence claim: **compact parameter and state domains are
not a tax — they are an interface, and every cost so far has been a wrong
convention (coordinates for the optimizer, basepoints for observation, priors
for the regularizer) rather than a property of the geometry.** The calculator
result sharpens it: with the geometry-correct prior, phase-native models
learn group arithmetic *faster and without the grokking pathology* that real
models need to escape.

Open, in rough order of leverage: factor-aware character priors for composite
moduli; joint amplitude+bits support allocation; the planted-basin ladder
(distance between "can express" and "will find"); the polar amplitude channel
with the phase-dominance guard; scaling any of this past toy width.
