# Compact Domains: A Self-Contained Reading (v3)

Author: Carter Schonwald
Date: 2026-08-11. Branch: `cartersotherintern/wip/compact-geometry-units`,
building on the recovered-capsule import at `carter_intern/wip/unexaminedlarp`.
Every number cites a committed raw journal; `EXPERIMENT_JOURNAL.md` maps each
claim to its files. v3 adds the prior-strength law, the fragility result, the
thermal-jitter cross-check, and the discretization rescue.

## 0. Definitions and shared setup

**Compact weights.** Instead of storing a learned coefficient as an unbounded
real number, store an angle θ on a circle and *observe* it as `w = A·sin(θ)`.
`A` is the **support amplitude**: the half-width of the interval `[-A, A]`
that `w` can reach. The parameter space becomes a product of circles —
bounded, periodic, discretizable to **root-of-unity grids** (`2^b` evenly
spaced angles = a `b`-bit grid). **Snapping** means rounding trained angles to
the nearest grid point and measuring the damage.

**Phase state.** Independently of weight storage, a model's *activations* can
be angles: each residual coordinate a point on a circle (`z = e^{iφ}`), updated
additively and wrapped mod 2π. Weight domain and state domain are separate
axes.

**The screen.** The language-model microbench (`compact_phase_qwen_screen.py`):
byte-level models, ~97k trainable scalars, 200 training steps (batch 16 ×
length 64) on a fixed prose corpus, scored in **BPB** (bits per byte of
validation cross-entropy; lower better; ~0.001 BPB is seed noise here). Four
arms: a small Qwen-law transformer (real state), the same with circle weights,
a phase-state transformer with real query/key routing plus RoPE, and that with
circle weights. Arms are **bitwise paired** — the circle lift reproduces each
initial weight matrix exactly, so compact and real controls start as the same
function.

**The calculator lab.** `phase_calculator_lab.py`: learn `c = (a+b) mod p`
from the full p² table with half held out. This is the **grokking** setup —
networks memorize the training half fast (validation stuck at chance = 1/p),
then, under weight-decay pressure, sometimes snap much later to a generalizing
algorithm. Two parameter-matched arms (~62.7k at p=97): a generic phase-state
transformer whose token embedding is a learned vector of angles, and a real
Qwen-law transformer.

**Characters.** For integers mod p, a **character** is `χ_k(a) = e^{2πika/p}`
— "wind a times around at rate k." These are the irreducible representations
of ℤ/p and the Fourier basis on it. An embedding lane equal to a character is
a one-lane adder, since `χ_k(a)·χ_k(b) = χ_k(a+b)`. A lane's **harmonic
purity** is its circular correlation with the best-matching character (1.0 =
it *is* that character; ~0 = no harmonic structure).

## 1. Circle-stored weights cost nothing — once the optimizer stops looking at angles

Gradients arrive with respect to θ, but θ-space and w-space differ by the
Jacobian `A·cos(θ)`, which varies per scalar: naive Adam on angles makes equal
angular steps into unequal coefficient steps. The fix (**observed-coordinate
AdamW**): keep moments, clipping, and decay in `w`-space; propose a bounded
`w`-step; lift back to the nearest angle preimage.

Result (3 seeds, 200 steps, both architectures): circle-weight cost is
**−0.00005 BPB** (Qwen arm) and **+0.000001 BPB** (phase arm) versus paired
real controls — parity at seed noise, zero boundary collisions. The prior
angle-space treatment cost +0.0006 to +0.0011. Snapping to 10–12-bit grids
costs under 0.003 BPB.

**Inside the trained circles** (census, 59 weight families): no scalar ever
crosses to the second sine sheet; circular concentration 0.98–1.00; operators
use 5–65% of their support; per-family angle entropy 2.8–7.0 bits. Training
currently treats the circle as a bounded interval — the wrap-around topology
is unused headroom.

**Reallocating support.** Measure *demand* (occupancy, movement) and
*sensitivity* (perturb a family post-training, re-measure BPB) per family.
Sensitivity is concentrated (output head, first-layer payload) and
*anti-correlated* with occupancy. Water-filling the bounds under fixed total
log-volume is free at training time (±0.0001 BPB) and **halves 8-bit snap
damage**. At 4–6 bits it backfires — the sensitivity measurement is local and
coarse grids leave that regime. Fix queued: joint bits-and-amplitude
allocation using the measured entropies.

## 2. The phase-state gap keeps dissolving into conventions

After the optimizer fix the phase arm trailed the Qwen arm by 0.176 BPB. Five
never-ablated design choices each help when flipped (3 seeds, means):

| rule change | what it is | ΔBPB |
|---|---|---|
| carrier round-robin | deal residual lanes to heads one-by-one instead of contiguous blocks (byte input occupies 8 specific lanes; blocks starve most heads) | −0.036 |
| chord-RMS observation | read state as `(sin θ, cos θ − 1)` — relative to the "empty" point — RMS-normalized, so an untouched lane reads 0 instead of emitting a constant 1 | −0.033 |
| chord observation | same, unnormalized | −0.030 |
| position-free receiver | keep absolute position out of the frame that receives transported values (position still steers routing) | −0.020 |
| first-layer carrier fanout | spread the 8 input lanes across heads at layer 0 | −0.014 |

The best three compose to **−0.048 on every seed** — 27% of the gap closed at
zero parameter cost. (Fanout is inert under round-robin, which rebuilds the
same wiring after it.) Every localized phase deficit measured to date — the
historical head tax, routing, these five — has been a *bookkeeping convention*
masquerading as a cost of the geometry. Remaining gap: 0.128 BPB.

## 3. Inducing a calculator, and the four things that had to be true

Rounds at p=97, half the table held out, chance = 1%:

1. **Weight decay 0.1, 4k steps:** both arms memorize; validation at chance;
   phase embedding harmonic purity 0.04. A lookup table.
2. **Weight decay 1.0, 30k steps:** the *real* arm groks at step 4,600, its
   embedding concentrating half its Fourier power into four frequencies — it
   invented characters. The *phase* arm gets worse and cannot even memorize:
   **weight decay on an angle is attraction toward θ=0**, and on a circle
   "small parameter" is not "simple function." The canonical grokking recipe
   is Euclidean-specific.
3. **Split decay (1.0 on real maps, 0 on angles):** memorization returns, no
   generalization in 30k steps. Removing the wrong prior supplies no right one.
4. **Character-concentration prior:** unit modulus fixes total spectral power
   (Parseval), so the only thing a regularizer can express is *allocation among
   characters*. Penalize each lane's entropy over nontrivial characters —
   irreducibility pressure, excluding the constant character as the collapse
   mode. At λ=0.1 the phase arm **solves at steps 3,000 / 3,200 / 3,600 across
   three seeds, ahead of the real arm's 4,600, with no grokking delay**:
   validation rises with train from step ~600.

**Four conditions, each isolated by a control:**

- *Prior present.* Without it: memorization forever (rounds 1–3).
- *Prior in the right window.* λ=0.03 fails; 0.1 solves; 0.3 plateaus at
  0.9949; 1.0 solves slowly at p=97 and fails at p=139. Too much pressure
  over-collapses the spectrum.
- *Prior strength does not scale with the group.* Pre-registered laws — λ* ∝
  (p−1)/lanes and λ* ∝ 1/ln(p−1) — are **both falsified**: λ*≈0.1 is fastest
  at p=97, 139, and 199 alike. Solve steps grow as ≈p^2.8 (3,000 / 8,200 /
  22,000), i.e. table size times a sublinear factor (327 / 435 / 569 epochs).
  p=59 failing at every λ was **data starvation** — 1,740 examples, below the
  known grokking threshold; at an 80% split it generalizes (0.9986) with the
  highest character purity measured anywhere (0.651).
- *It must win a race.* Induction happens only from small initialization. A
  2×2 factorial (prior × init spread) has exactly one generalizing cell:
  spread init fits by step 600 and the prior can then only creep purity
  0.27→0.33 on a frozen function, while small init fits slowly (53% at step
  600) and leaves the spectral gradient time to organize lanes first.

The winning solution is a **distributed character mixture** (best lane purity
≈0.20), not one irrep per lane: the prior selects the irreducible subspace
without forcing a single character per coordinate.

**Expressibility was never the question.** Constructively, the architecture
already contains an exact finite-precision mod-p adder: carrier convolution
taps compute integer combinations of angles mod 2π; coherent value transport
multiplies rotors, which *is* angle addition; the linear readout on (sin, cos)
is exactly a character-matching scorer. The open problem was whether gradient
descent *finds* it, and one representation-theoretic loss term answers that.

## 4. Noise: compactness alone is fragile; discretized compactness is robust

Testing "compact domains handle noise" on the induced calculators, with jitter
measured as a fraction of each representation's own scale:

| perturbation | continuous phase | real arm | 6-bit grid phase | 5-bit grid phase |
|---|---|---|---|---|
| 1% jitter | 0.399 | 0.9995 | 0.941 | **0.993** |
| 2% jitter | 0.107 | 0.999 | 0.571 | 0.841 |
| 5% jitter | 0.018 | 0.973 | 0.060 | 0.162 |
| 3-bit embedding quantization | 0.013 | 0.990 | — | — |
| 8-bit embedding quantization | 0.999 | 1.000 | — | — |

The continuous-angle calculator is **far more fragile** than the real one: at
unit modulus there is no amplitude slack, so every radian is load-bearing,
while the real embedding's redundant dimensions and normalization act as an
accidental error-correcting margin.

Two independent experiments then agreed on the number. Annealed **thermal
jitter during training** (0.05 rad = 0.8% of a turn), tried as relaxation
against the memorization freeze, failed in all three configurations —
including *destroying* the working recipe (step-3,000 solve → chance). That is
precisely the amplitude at which the fragility probe measured collapse:
training temperature and inference noise draw on one budget, and at unit
modulus that budget is zero.

**Discretization supplies the missing margin.** Training with the message
pinned to `2^b` roots of unity (sigma-delta error feedback so drift survives
quantization) still induces the algorithm — 6-bit solves at 3,600, 5-bit at
8,800 — with *higher* character purity (0.32, 0.49 vs 0.20): quantization
pressure and irreducibility pressure cooperate. And robustness jumps: **0.993
at 1% jitter for 5-bit versus 0.399 continuous**, increasing monotonically
with cell width.

The mechanism is not the obvious one. **Snap-decoding after noise does not
help** — a wash or slightly worse, since it recovers sub-half-cell errors
exactly but promotes tail errors to a full cell. The robustness comes from
having *trained* on the grid: the solution sits in a basin flat at grid scale.
Compactness does not confer noise tolerance; discretized compactness does, and
the discretization has to be present during learning, not applied afterward.

## 5. The claim, and the forks

**Claim:** compact parameter and state domains are not a tax — they are an
interface, and every measured cost has come from applying a convention at the
wrong mathematical level: the optimizer's coordinates, the observation's
basepoint, the regularizer's notion of simplicity, the noise model's scale.
Fix each *at the same level as the geometry* — emitted coordinates, chord
basepoints, character-space priors, finite grids during training — and the
compact model matches real-weight training exactly, closes a quarter of the
architecture gap for free, learns group arithmetic faster than a real
transformer without the grokking pathology, and becomes noise-robust.

Context for why this matters: interpretability work shows ordinary LLMs
*emulate* phase arithmetic — Fourier-feature "clock" circuits in grokked toy
models, helix representations for addition at production scale — expensively
and approximately, which is why deployments bolt on calculator tools. Here the
substrate is native, the induction is steerable by one loss term, and the
finite-precision version is the robust one.

**Forks, by leverage:** a bounded amplitude channel `a·e^{iφ}` with a
phase-dominance guard (the other form of noise margin — and the ablation that
would show whether reasoning leaks to the scalars); RLWE-style discrete
Gaussian noise on the grid, where training noise and quantization error become
the same distribution; factor-aware character priors for composite moduli
(105 = 3·5·7 flips the arm ranking, and partial CRT factor structure already
appears); joint bits-and-amplitude support allocation; the planted-adder
ladder measuring the distance between "can express" and "will find"; and
scaling any of it past toy width.
