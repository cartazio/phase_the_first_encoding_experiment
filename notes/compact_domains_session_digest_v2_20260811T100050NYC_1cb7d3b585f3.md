# Compact Domains: A Self-Contained Reading

Author: Carter Schonwald
Date: 2026-08-11. Branch: `cartersotherintern/wip/compact-geometry-units`
(building on the recovered-capsule import at `carter_intern/wip/unexaminedlarp`).
Every number cites a committed raw journal; `EXPERIMENT_JOURNAL.md` maps each
claim to its files.

## 0. Definitions and shared setup

**Compact weights.** Instead of storing a learned coefficient as an
unbounded real number, store an angle θ on a circle and *observe* it as
`w = A·sin(θ)`. `A` is the **support amplitude** (or bound): the half-width
of the interval `[-A, A]` that `w` can reach. The parameter space is then a
product of circles — bounded, periodic, discretizable to "roots of unity"
grids (`2^b` evenly spaced angles = a `b`-bit grid). "Snapping" means
rounding every trained angle to the nearest grid point after training and
measuring how much the model degrades.

**Phase state.** Separately from how *weights* are stored, a model's hidden
*activations* can be angles: each residual coordinate is a point on a circle
(`z = e^{iφ}`), updated additively and wrapped (mod 2π). The two choices are
independent axes: a model can have real state with circle weights, phase
state with real weights, etc.

**The screen.** The workhorse benchmark (`compact_phase_qwen_screen.py`) is
a byte-level language model microbench: 3-layer models, ~97k trainable
scalars, trained 200 steps (batch 16 × length 64) on a fixed prose corpus,
scored in **BPB** — bits per byte of validation cross-entropy; lower is
better, and differences of ~0.001 BPB are around seed noise at this scale.
Four arms: a small Qwen-law transformer (real state), the same with all
weights on circles, a phase-state transformer with real query/key routing +
RoPE, and that phase model with circle weights. Arms are *bitwise paired*:
the circle lift preserves each initial weight matrix exactly, so a compact
arm and its real control start as the same function.

**The calculator lab.** A second benchmark (`phase_calculator_lab.py`):
learn `c = (a + b) mod p` from the full p² example table, half held out.
This is the classic **grokking** task: networks typically memorize the
training half quickly (validation stuck at chance = 1/p), then only much
later — with weight decay pressure — snap to the generalizing algorithm.
Two parameter-matched arms (~62.7k params at p=97): a generic phase-state
transformer whose token embedding is a learned vector of angles, and a real
Qwen-law transformer.

**Characters.** For the group of integers mod p, a **character** is a map
`χ_k(a) = e^{2πika/p}` — "wind a times around the circle at rate k." These
are the irreducible representations of ℤ/p, and they are the Fourier basis
for functions on it. An angle-embedding lane that equals a character is
literally a one-lane adder: `χ_k(a)·χ_k(b) = χ_k(a+b)`. The **harmonic
purity** of a lane is its circular correlation with the best-matching
character (1.0 = the lane *is* that character; ~0 = no harmonic structure).

## 1. Circle-stored weights cost nothing — once the optimizer stops looking at angles

The subtlety: gradients arrive with respect to θ, but θ-space and w-space
differ by the Jacobian `A·cos(θ)`, which varies per scalar. Running Adam
naively on angles means equal angular steps are unequal coefficient steps —
a coordinate artifact, not a property of circles. The fix (**observed-
coordinate AdamW**): keep Adam's moments, gradient clipping, and weight
decay all in `w`-space; propose a bounded `w`-step; lift the result back to
the nearest angle preimage ("nearest sine sheet" — sin has two preimages per
value; pick the closer).

Result (3 seeds, 200 steps, both architectures): circle-weight cost is
**−0.00005 BPB** (Qwen arm) and **+0.000001 BPB** (phase arm) versus the
paired real controls — parity at seed noise, with zero proposals hitting
the support boundary. The prior treatment (angle-space Adam with a mean-cos
learning-rate correction) cost +0.0006 to +0.0011. Snapping trained circle
weights to 10- or 12-bit grids changes BPB by under 0.003.

**What's inside the trained circles** (census over all 59 weight families):
no scalar ever crosses to the second sine sheet; angle distributions are
tightly bunched (circular concentration 0.98–1.00); operators use 5–65% of
their allowed support; per-family angle entropy runs 2.8–7.0 bits. In
words: training currently treats the circle as a bounded interval — the
wrap-around topology is unused headroom — and the support bounds are far
from where the coefficients actually live.

**Reallocating support.** Two measurements per weight family: *demand* (how
far coefficients actually moved / how much of `[-A,A]` they occupy) and
*sensitivity* (perturb that family's coefficients slightly post-training,
re-measure BPB). Sensitivity is concentrated — the output head and
first-layer attention payload dominate — and is *anti-correlated* with
occupancy. Water-filling the bounds (shrink `A` where sensitivity is high,
grow it where it's low, holding the total log-volume `Σ nᵢ·ln Aᵢ` fixed)
is free at training time (±0.0001 BPB) and **halves 8-bit snap damage** on
both architectures. At 4–6 bits it backfires: the sensitivity measurement
is local/linear, and coarse grids inject errors far outside that regime
into families that were only *locally* insensitive. Fix queued: allocate
bits and amplitude jointly, using the measured per-family angle entropies.

## 2. The phase-state gap keeps dissolving into conventions

After the optimizer fix, the phase-state arm still trails the matched Qwen
arm by 0.176 BPB. Prior audits had already fixed routing (real Q/K + RoPE)
and the output head (learned codebooks). Five remaining design choices,
never ablated, each turn out to help when flipped (3 seeds, means):

| rule change | what it is | ΔBPB |
|---|---|---|
| carrier round-robin | deal residual lanes to attention heads one-by-one instead of contiguous blocks (byte input lives in 8 specific lanes; blocks starve most heads of it) | −0.036 |
| chord-RMS observation | read state as `(sin θ, cos θ − 1)`, i.e. relative to the "empty" point, RMS-normalized — so an untouched lane reads as 0 instead of emitting a constant 1 | −0.033 |
| chord observation | same, without the normalization | −0.030 |
| position-free receiver | keep absolute position out of the frame used to receive transported values (position still steers *routing*) | −0.020 |
| first-layer carrier fanout | spread the 8 input lanes across heads at layer 0 | −0.014 |

The best three compose to **−0.048 on every seed** — 27% of the gap closed
with zero parameter change. (Fanout is provably a no-op under round-robin,
which rebuilds the same wiring after it.) Running theme: every localized
phase deficit so far — head, routing, these five — has been a *bookkeeping
convention* (basepoint, lane placement, frames) masquerading as a cost of
the geometry. Remaining gap: 0.128 BPB.

## 3. Inducing a calculator

Modular addition is the circle's own group law, so a phase-native model
"should" learn it easily. What actually happened, round by round (p=97,
half the table held out, chance = 1%):

1. **Weight decay 0.1, 4k steps:** both arms memorize (train ≈100%),
   validation at chance, phase embedding shows zero harmonic structure. A
   lookup table.
2. **Weight decay 1.0, 30k steps:** the *real* arm groks at step 4,600 —
   validation jumps to 99.9%, and its embedding concentrates half its
   Fourier power into four frequencies. It invented characters, confirming
   the textbook account (decay pressure selects the low-weight-norm
   generalizing circuit). The *phase* arm gets worse: it can no longer even
   memorize. Diagnosis: weight decay on an angle is attraction toward θ=0 —
   on a circle, "small parameter" is not "simple function," so the standard
   grokking recipe is Euclidean-specific and actively harmful here.
3. **Split decay (1.0 on real-valued maps, 0 on angles):** memorization
   returns; still no generalization in 30k steps. Removing the wrong prior
   supplies no right one.
4. **Character-concentration prior:** for unit-modulus lanes, total
   spectral power over the characters of ℤ/p is *fixed* (Parseval), so the
   only thing a regularizer can do is move power between characters. Add
   λ·(entropy of each lane's power over nontrivial characters) to the loss
   — pressure toward "each lane transforms as one irreducible
   representation," excluding the constant (k=0) character, which is the
   collapse mode. With λ=0.1: **solved at steps 3,000 / 3,200 / 3,600
   across three seeds — earlier than the real arm's 4,600 — and with no
   grokking delay at all** (validation rises together with train from step
   ~600). Control: large-spread initialization *without* the prior
   memorizes by step 1,000 and never generalizes, so the prior is the
   causal ingredient.

Surprise in the mechanism: the winning phase solution is *not* one pure
character per lane (best purity ≈0.20). Power concentrates enough to
generalize while staying a distributed mixture — the prior selects the
irreducible *subspace* without forcing one irrep per lane.

**Composite modulus** 105 = 3·5·7 flips the ranking: the real arm speeds up
(solves at 3,000 — factoring into cheap sub-problems suits unconstrained
features) while the primed phase arm slows to 6,800, though with stronger
per-lane structure, including characters of order 5 and 35 — partial
Chinese-remainder factor discovery. In flight: a magnitude-matched pair
(prime 139 vs 143 = 11·13, where the factors are no longer cheap), a λ
dose-response, and the prior×init interaction cell.

**Expressibility was never the issue** — worked out constructively, the
architecture already contains an exact finite-precision mod-p adder in
fixed wiring: the carrier's convolution taps compute integer combinations
of angles mod 2π; coherent value transport multiplies rotors, which *is*
angle addition; the linear readout on (sin, cos) is exactly a
character-matching scorer. The open problem was always whether gradient
training *finds* it, and one representation-theoretic loss term answers
that at prime modulus.

## 4. The claim, and the forks

**Claim:** compact parameter/state domains are not a tax; every measured
cost so far has been a wrong convention — the optimizer's coordinates, the
observation's basepoint, the regularizer's notion of simplicity — rather
than a property of the geometry. When the convention is fixed at the same
mathematical level as the geometry (emitted coordinates, chord basepoints,
character-space priors), the compact model matches real-weight training
exactly and *beats* real models at learning group arithmetic, skipping the
grokking pathology entirely.

Context for why the calculator result matters: interpretability work shows
ordinary LLMs *emulate* phase arithmetic — Fourier-feature "clock" circuits
in grokked toy models, helix representations for addition in production
models — expensively and approximately, which is why deployments bolt on
calculator tools. Here the substrate is native and the induction is
steerable.

**Forks, by leverage:** factor-aware character priors (entropy per CRT
factor block) for composite moduli; joint bits+amplitude support
allocation; the planted-adder ladder (measure the distance between "can
express" and "will find"); a bounded amplitude channel `a·e^{iφ}` with an
explicit phase-dominance guard (ablate amplitudes vs phases separately —
if amplitude ablation hurts more, reasoning has leaked to the scalars);
scale past toy width.
