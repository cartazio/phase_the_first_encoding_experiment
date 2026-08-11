# Compact Domains Research Capsule: Extended Clarifications and Ruling Ledger

Prepared: 2026-08-11 07:15 America/Halifax

This document separates four things that are easy to conflate:

1. the byte and grapheme packet representation;
2. circle-backed learned coefficients;
3. phase-valued hidden states, routing, and readout;
4. finite discretizations and optimizer or sampler dynamics on those domains.

It also separates evidence by durability. A result is not promoted merely because it appeared in an earlier trajectory report.

## Evidence tiers

- **Tier A, replayable git evidence:** source, configuration, raw journals, summary, and tests are in a git bundle in the capsule.
- **Tier B, surviving standalone evidence:** source or summary survived, but the complete original git history or raw source journals did not.
- **Tier C, inherited repository evidence:** the supplied repository already contained a journal, result, or replication record.
- **Tier D, trajectory-only report:** a number was reported during the earlier work session, but its raw journal did not survive the container reboot. It remains a lead, not durable experimental evidence.
- **Tier H, hypothesis:** mechanistically motivated but not yet tested.

## 1. Multi-segment byte-encoded grapheme runs plus a trailer

### What is implemented

The surviving implementation is an exact byte-preserving representation:

```text
arbitrary bytes
  -> UTF-8 decode with surrogateescape for boundary analysis only
  -> Unicode extended grapheme clusters
  -> deterministic lexical class per grapheme
  -> maximal same-class grapheme runs
  -> bounded packets containing one or more adjacent run segments
  -> raw byte payload plus a typed segment directory
```

The byte alphabet remains total. Unicode is not converted into a closed character vocabulary. The decoder reconstructs the original byte stream by concatenating packet payloads.

The lexical classes are:

```text
letter, number, whitespace, newline, punctuation, symbol,
control, mark, invalid_utf8, other
```

A normal packet does not split an extended grapheme cluster. Unicode permits an arbitrarily long grapheme, for example one base followed by an unbounded combining sequence, so no finite packet capacity can make that guarantee universally. Oversized clusters therefore use explicitly typed overflow fragments. The fragments carry whether they begin or end on a grapheme boundary and whether they begin or end their lexical run.

The implementation has eight focused tests covering:

- ASCII fast-path parity with the full `regex` `\X` engine;
- mixed Unicode and combining marks;
- CRLF handling;
- emoji ZWJ and regional-indicator boundary cases;
- malformed UTF-8 round trip through `surrogateescape`;
- ordinary no-cut behavior;
- typed overflow fragments for unbounded clusters;
- several adjacent lexical runs in one packet;
- exact byte reconstruction.

This is **Tier B** evidence. The code and tests survived and are now committed by this capsule, but they were not in the first recovered git bundle.

### Does “plus trailer” work?

At the semantic representation level, yes. The current `ProductPacket.segments` tuple is the trailer in structured form. It records, per segment:

```text
lexical class
payload extent, currently represented by the payload object itself
begins lexical run
ends lexical run
starts on grapheme boundary
ends on grapheme boundary
```

A literal compact bit serializer is not yet implemented. For a 16-byte payload and at most eight segments, a simple fixed trailer fits comfortably in 64 bits:

```text
5 bits   payload byte length, 0 through 16
15 bits  cut mask between payload bytes
32 bits  up to eight 4-bit lexical class codes
2 bits   first and last lexical-run continuation
2 bits   first and last grapheme continuation
--------
56 bits  before versioning or checksum fields
```

This is not claimed to be optimal. It is only a constructive upper bound showing that the typed directory is small enough to serialize plainly.

### What is not finished

The unresolved issue is not round trip. It is the causal probability law.

Offline segmentation can inspect the next grapheme to know whether the final segment continues. A causal language model must charge every predicted event without letting future bytes condition the current probability. Several valid designs remain open:

1. **Delayed packet commitment:** do not finalize a packet until the next grapheme establishes the boundary. This keeps segmentation deterministic but introduces one-grapheme latency in state updates.
2. **Predicted stop or continuation event:** make run and packet termination explicit random variables and charge their probability.
3. **Header-first codec:** predict a bounded structural header, then emit the declared byte payload.
4. **Trailer-after-payload codec:** emit bytes autoregressively, then emit structure that can condition only later state, not the bytes already emitted.
5. **Administrative packets over a continuous byte model:** packet boundaries determine when a larger state update occurs, while a byte-level microdecoder remains the actual generative factorization.

The present code chooses none of these silently. Therefore:

- exact representation and decoding are supported;
- a literal trailer serializer is open;
- the causal ownership of boundary events is open;
- parameter-matched or compute-matched LM advantage is open.

### Why multi-run packets are the next useful step

The inherited class-run corpus census gives the key economic fact. On 12,459,411 bytes, maximal same-class runs average 2.59 bytes. Raising a same-class packet capacity from 8 to 16 changes mean bytes per packet only from 2.506 to 2.590 and reduces continuation fraction from 3.34 percent to 0.01 percent. Wider same-class packets therefore saturate quickly.

To get a materially larger byte field per transformer state, the representation must combine adjacent runs. A product packet can carry:

```text
letters | whitespace | numbers | punctuation | whitespace | letters
```

inside one bounded byte payload while retaining each segment’s type and boundary flags. This is a structural reason for multi-segment packets, not merely an aesthetic preference.

The inherited packet LM result is only an existence proof. Its packet arm used approximately four times the trainable parameters, 2.15 times the compute per byte target, and a larger receptive field than the byte control. It did not establish efficiency parity.

## 2. Are the experiments about phase states, phase weights, or both?

Both are in the research program. The strongest evidence must remain factored by axis.

### Axis A: phase or circle-backed weights

A learned real coefficient is represented by an angle:

\[
w = A\sin\theta, \qquad \theta \in S^1.
\]

The layer still emits an ordinary real coefficient. Hidden activations may remain real. This changes parameter topology and support, not the forward algebra of the transformer.

The corrected 400-step control is about this axis alone. It has real hidden states and ordinary real attention, residual, and softmax operations. Every embedding and linear coefficient is stored on a circle, and AdamW state is accumulated in the emitted coefficient rather than in the arbitrary angular representative.

Result:

| support law | real validation BPB | circle validation BPB | tax | global support collisions |
|---|---:|---:|---:|---:|
| `3/sqrt(fan_in)` | 3.3088 | 3.3106 | +0.0018 | 0.16498% |
| equal standardized volume | 3.3088 | 3.3103 | +0.0015 | 0.03761% |

At this scale and horizon, circle-backed weight storage is nearly neutral when the optimizer acts in the emitted coordinate.

### Axis B: phase-valued hidden state

A phase-state model carries residual coordinates such as:

\[
z_j = e^{i\phi_j}
\]

or an equivalent angle representation. The state has fixed unit modulus unless a separate amplitude channel is added. Attention values, residual writes, normalization, and nonlinear mixing must respect this state law.

The standalone matched screen crossed state domain and parameter domain:

| arm | hidden state | learned coefficients |
|---|---|---|
| `qwen_micro_matched` | real | Euclidean |
| `qwen_micro_compact` | real | circles |
| `phase_realqk_euclidean` | toroidal phase state | Euclidean |
| `phase_realqk_compact` | toroidal phase state | circles |

Three seeds, 200 updates, approximately 97,000 scalars:

| arm | mean validation BPB |
|---|---:|
| Qwen-ish real weights | 3.220038 |
| Qwen-ish circle weights | 3.220359 |
| phase state, real weights | 3.382216 |
| phase state, circle weights | 3.383085 |

Within each architecture, circle-weight tax was tiny:

```text
Qwen-ish:   +0.000321 BPB mean
phase state:+0.000869 BPB mean
```

The architecture-level phase-state gap was approximately 0.162 BPB, about 5 percent relative to the matched Qwen-ish BPB. This is **Tier B** because the screen code and aggregate summary survived, but the three raw JSONL panel files named in that summary did not.

### Axis C: phase identity, value transport, routing, and readout

A model can use circles in several other places independently:

- fixed or learned byte constellations;
- phase-valued attention values;
- circular query-key scores or real query-key routing with RoPE;
- projective-ray output heads;
- learned toroidal prototypes;
- harmonic feature banks;
- wrapped positional clocks.

The inherited repository evidence indicates that fixed centered-orthogonal byte arrangements were a major head bottleneck. Learning the byte constellation recovered much more than learning only a scalar logit scale. That result concerns phase readout, not circle weight storage.

Likewise, the matched routing audit favored real Q/K plus RoPE over direct root-circle routing at this stage. That does not refute phase values or phase residuals. It localizes a routing-law deficit.

### What “phase all the way” should mean precisely

A fully phase-native model could choose all of the following:

```text
learned parameters: product of circles or finite cyclic sets
hidden state: product of unit circles
attention values: coherent phase transport
routing: circular or hybrid real-QK law
nonlinearity: phase-native mixing plus optional compact amplitude gates
readout: learned toroidal codebook or harmonic likelihood
optimizer: intrinsic, emitted-coordinate, or finite-grid dynamics
sampler: wrapped proposals on the same compact product space
```

These are parallel design axes. Evidence for one should not be used as evidence for all.

## 3. How radii enter

The word “radius” has been used for at least three different quantities. They must be separated.

### 3.1 Weight observation amplitude

For circle-backed weights:

\[
w=A\sin\theta.
\]

`A` is the half-width of the observable coefficient interval:

\[
w\in[-A,A].
\]

Topologically, the learned domain is still a circle. `A` does not change the circle’s intrinsic radius. It changes the observation map. `support_amplitude` or `coefficient_bound` is a clearer name than `radius`.

Changing `A` changes four things together:

1. maximum coefficient magnitude;
2. how often an optimizer proposal collides with the support boundary;
3. the local Jacobian `A cos(theta)`;
4. coefficient resolution at a fixed number of phase roots.

For `K` equally spaced phase roots:

\[
\Delta w \approx A\cos\theta\frac{2\pi}{K}.
\]

Larger `A` offers more range but coarser absolute coefficient resolution for the same phase bit width. This is a genuine compact-domain allocation problem.

### 3.2 Why the old global fan-in radius was imbalanced

The old support law was:

\[
A_i=\frac{3}{\sqrt{d_{\text{in}}}}.
\]

Relative to the target Xavier standard deviation, the support size is:

\[
\frac{A_i}{\sigma_{\text{target}}}
=
\frac{r}{2}
\sqrt{1+\frac{d_{\text{out}}}{d_{\text{in}}}}.
\]

Thus one global `r` gives different operator shapes different numbers of standard deviations. In the 400-step panel, the minimum was 1.732 standard deviations and the maximum was 3.969.

This created a large hotspot in MLP contraction maps:

| role | fan-in collision fraction | equal-sigma collision fraction |
|---|---:|---:|
| MLP contraction | 0.77907% | 0.00385% |
| vocabulary head | 0.02760% | 0.21327% |
| MLP expansion | 0.00040% | 0.04612% |

Equalizing every coefficient to 2.7776 target standard deviations preserved total standardized log-volume and reduced total collisions 4.39 times. Final BPB improved by only 0.0003. This rules out raw collision count as a sufficient support objective.

The next allocator should use both:

- coefficient demand, estimated from a dense pilot or unconstrained proposal distribution;
- marginal functional sensitivity, estimated by operator-specific support perturbations or loss curvature proxies.

A natural formalization is water filling under a fixed log-volume or bit budget.

### 3.3 Hidden-state radius

For a pure phase coordinate:

\[
z=e^{i\phi},
\]

state modulus is fixed at one. It is not a learned support amplitude.

If the architecture needs confidence, energy, or gate magnitude, that should be an explicit second channel, for example:

\[
z = a e^{i\phi}, \qquad a\in[0,A]
\]

with `a` placed on its own compact interval or simplex. Allowing unconstrained amplitude on every residual coordinate silently turns the design back into an ordinary polar real vector space.

### 3.4 Prototype concentration and logit scale

Readout codebooks can have a separate concentration or inverse-temperature parameter. This is neither the weight support amplitude nor the state radius. It controls likelihood sharpness around a phase prototype.

The inherited head experiments show that a learned scalar scale helps a little, while a learned byte constellation helps much more. That suggests geometry, not merely temperature, was the main fixed-head defect.

## 4. Are the remaining bottlenecks at sub-0.1-percent scale?

For corrected circle-backed weights in the tiny real-state control: yes, approximately.

Relative BPB taxes were:

```text
+0.0018 / 3.3088 = 0.054 percent
+0.0015 / 3.3088 = 0.045 percent
```

The global proposal collision rates were 0.165 percent and 0.0376 percent. One is below 0.1 percent and one is slightly above it. Individual operators still reached 0.779 percent or 0.213 percent.

These are different denominators:

- collision rate is a fraction of scalar proposals;
- BPB tax is a loss difference;
- relative BPB tax divides that loss difference by baseline BPB;
- the phase-state architecture gap is a separate model comparison.

The phase-state gap is not sub-0.1 percent. In the matched screen it was about 0.162 BPB, roughly 5 percent relative. The packet efficiency question is also not resolved at sub-0.1 percent because the current packet comparison was not parameter or compute matched.

## Ruling ledger

### Ruled out as dominant explanations, within tested scope

#### Circle storage itself is the main weight-domain bottleneck

**Status:** ruled out for the tested width-64, 3-layer, 400-step real-state model under observed-coordinate AdamW.

The corrected circle arm differs by only 0.0015 to 0.0018 BPB from a bitwise-paired real arm. This does not prove scale independence.

#### The BF16 compact collapse was caused by compact capacity

**Status:** ruled out in the inherited 1,000-step PrimePhase panel.

BF16 retraction performed `remainder(theta + pi, tau) - pi` in BF16 and injected mean movement about 0.0039 against a 0.0003 Adam step. FP32 retraction rescued the sine-centered model to within 0.00564 IID BPB of Euclidean. Wrapped-linear remained about 1.04 BPB worse.

#### Ordinary AdamW in raw angle representatives is a fair test of circle-backed coefficients

**Status:** ruled out as a clean storage control.

The observation Jacobian makes equal angular steps unequal in emitted coefficient space. The corrected optimizer stores moments and applies clipping and decay to emitted coefficients, then lifts the bounded proposal to the nearest sine sheet.

This does not rule out intrinsic manifold optimizers. It only says raw representative-space AdamW confounds storage with coordinate choice.

#### Symmetric initialization is a sufficient repair

**Status:** reported ruled out as sufficient by Carter’s live experiments; not newly isolated in a complete raw panel by this capsule.

The inherited repository additionally shows that learned codebooks, not merely initialization symmetry or a learned scalar scale, recover most of the fixed projective-head penalty. Treat the exact “symmetric initialization” claim as user-supplied context unless a dedicated journal is located later.

#### A single global support radius allocates comparable capacity across operator shapes

**Status:** ruled out mathematically and empirically.

The support measured in target standard deviations depends on aspect ratio. MLP contractions were starved while expansions had excess room.

#### Total boundary-collision count is enough to predict damage

**Status:** ruled out as a sole objective.

Equal-sigma allocation reduced collisions 4.39 times but barely changed final BPB. Collision location and operator sensitivity matter.

#### A fixed centered-orthogonal phase codebook is an adequate head

**Status:** ruled out as the main head design for the tested tiny models.

The inherited 400-step probe reports that learning the codebook recovered about 1.28 BPB of a 1.716 BPB head tax, while a learned scale recovered only about 0.06. Sixteen learned angles reduced the gap to about 0.216 BPB at that horizon.

#### Wrapped-linear compact observation is equivalent to sine-centered observation after the BF16 fix

**Status:** ruled out in one inherited 1,000-step run.

Sine-centered reached 3.7559 IID BPB, only 0.0056 worse than Euclidean. Wrapped-linear reached 4.7927, about 1.0424 worse. This is a treatment-specific negative result, not a theorem about every periodic observation map.

#### Increasing same-class packet capacity far beyond 16 is the main route to longer byte fields

**Status:** ruled out by the inherited corpus census for that classifier and corpus.

At capacity 16, continuation fraction was already 0.01 percent and mean bytes per packet had saturated at 2.59. Multi-run product packets are needed for substantially larger byte coverage per state update.

### Supported, but not globally established

#### Circle-backed real coefficients can train at near parity

Supported at tiny scale, short horizon, one corrected 400-step seed with exact pairing, plus a separate three-seed 200-step screen using a weaker live-cosine compensation treatment.

Not established at billion-parameter scale, long horizons, or under distributed low-precision training.

#### Circle weights do not materially worsen the tested phase-state architecture

Supported by the three-seed matched screen. The phase arm’s compact tax was approximately 0.00087 BPB while the architecture gap was approximately 0.162 BPB.

Raw per-seed panel journals did not survive, so this is Tier B rather than Tier A.

#### Ten to twelve phase bits can make post-training snapping nearly lossless in the tiny screen

Supported by the surviving aggregate summary:

```text
Qwen-ish 10-bit mean delta:  +0.00197 BPB
Qwen-ish 12-bit mean delta:  +0.00030 BPB
phase-state 10-bit mean:     +0.00062 BPB
phase-state 12-bit mean:     -0.00025 BPB
```

This is post-training snapping of one short-run screen, not finite-grid training parity.

#### Product packets are byte-total and structurally expressive

Supported by the surviving implementation and tests. Their LM efficiency is not established.

#### Real Q/K plus RoPE is currently a strong bridge for phase values and phase state

Supported by inherited matched routing probes at the tested scale. It does not rule out better circular routing laws.

### Not ruled out

#### Phase-state parity with a Qwen-like real-state model

Not ruled out. The current 0.162 BPB gap localizes work to routing, state update, encoding, and readout. It does not establish a ceiling.

The next clean join is to put exact observed-coordinate compact optimization into the phase-state arm and then vary one architecture law at a time.

#### A genuinely intrinsic phase-state optimizer

Not ruled out and largely untested. Observed-coordinate AdamW solves a weight-coordinate confound. Hidden-state phase dynamics may still benefit from natural gradients, exponential-map updates, quotient-aware preconditioning, or harmonic adaptive methods.

#### Sensitivity-weighted support allocation

Not ruled out. Equal-sigma allocation was only a better null. A learned or pilot-estimated allocation may allow narrower total support or fewer bits at equal loss.

#### Dynamic or hierarchical support amplitudes

Not ruled out. Amplitudes could be fixed by operator role, learned slowly, or selected from a finite menu. Any learned amplitude must be charged as an additional parameter and regularized so it does not recreate an unbounded Euclidean escape route.

#### Finite-root training parity

Not settled. The surviving code implements error-feedback AdamW that keeps learned angles on roots of unity while retaining real Adam moments and a real sigma-delta residual. The earlier trajectory reported promising heterogeneous 7 to 10 bit plans, but the complete raw journals for those grid-training panels did not survive.

#### Fully finite optimizer state

Not tested. Current finite-torus learned points coexist with real-valued moments and error feedback. Integer or finite-state moments, modular momentum, and population samplers remain open.

#### Rotated finite-grid cosets

Implemented in the surviving optimizer as a harmonic-mean offset strategy, but no durable benchmark survived. A per-tensor grid offset may reduce initial snap error without changing grid cardinality.

#### Toroidal black-box optimization and sampling advantages

Not tested against strong baselines. Compact product spaces make wrapped random walks, coordinate Gibbs moves, Fourier proposals, parallel tempering, population methods, and exact finite-volume priors natural. That is an opportunity, not yet an empirical win.

#### Phase models being more robust to coarse quantization

The tiny post-training summary shows smaller 4, 6, and 8 bit snapping damage for the phase-state arm than the Qwen-ish arm, despite worse continuous BPB. This is suggestive but confounded by architecture and baseline quality. It is not a general robustness result.

#### Multi-segment packet gains under matched resources

Not tested. Required controls include:

- equal trainable parameters;
- equal FLOPs or wall time per source byte;
- equal byte receptive field;
- equal cumulative byte targets;
- exact byte BPB including all structural events;
- UTF-8 grapheme-aware segmentation rather than CP1252 classification.

#### Literal trailer versus predicted header versus administrative boundary

Open. Representation exactness does not choose the best causal factorization.

#### Actual Qwen3 parity

Not tested. The local screen is Qwen-ish and tiny. It matches broad laws and parameter scale, not the full Qwen3 architecture, training recipe, tokenizer, depth, data regime, or convergence horizon.

#### Long-horizon behavior

Not established. Several inherited gaps changed with step count. A 200 or 400 update screen can reject catastrophic mechanisms and expose local taxes, but it cannot establish an asymptotic ranking.

## Durable versus lost observations

### Fully present in replayable bundles

- imported repository notes and historical result records;
- corrected observed-coordinate AdamW harness;
- exact paired initialization and named RNG streams;
- fan-in versus equal-volume support panel;
- raw four-arm JSONL journals for that panel;
- operator collision attribution;
- compact-dance observed optimizer abstractions;
- compact-dance phase discretization laws and tests.

### Newly committed by this capsule from standalone survivors

- compact sine linear, embedding, and RMSNorm modules;
- finite-grid error-feedback AdamW;
- heterogeneous precision-plan compiler;
- matched Qwen-ish versus phase-state screen code;
- finite-torus plan-search runner;
- aggregate three-seed matched-screen summary;
- Unicode grapheme and multi-run product packetizer;
- packet tests;
- focused compact-circle smoke tests;
- direct `regex` dependency declaration.

### Surviving aggregate without complete raw source journals

- three-seed 200-update Qwen-ish versus phase-state summary;
- post-training 4, 6, 8, 10, and 12 bit snap deltas contained in that summary.

### Trajectory-only observations, not durable evidence

The following were reported during the earlier session but their raw journals were lost in the reboot and are not promoted by this capsule:

- the 1,600-step radius 8, 6, 4.5, and 3 sweep produced during that session;
- the active-bound sweep at half-widths 3.00, 2.40, 1.95, 1.50, and 1.20;
- the claimed two-dimensional readout-learning-rate and codebook-learning-rate grid;
- the heterogeneous finite-grid training plan results, including the reported approximately 7.86 average bits for the Qwen-ish arm;
- the rotated-coset benchmark that had not run before the reboot.

Some related inherited repository results exist, such as codebook multiplier sweeps and compact-support panels, but they are not interchangeable with these missing trajectory panels.

## Best next experiments

1. **Join exact observed-coordinate AdamW to the phase-state screen.** This removes the last optimizer-treatment mismatch between the strongest weight control and the phase-state architecture.
2. **Run a sensitivity-weighted support allocator.** Hold total standardized log-volume fixed and allocate support by dense-pilot demand times measured operator sensitivity.
3. **Commit a literal packet trailer codec and causal law.** Compare delayed commitment, predicted termination, and administrative packet boundaries under exact byte likelihood.
4. **Run a parameter, byte-context, and compute-matched product-packet panel.** Capacity 16 with multiple lexical runs is the natural first cell.
5. **Recreate finite-root training panels from committed code.** Preserve raw JSONL, exact seed schedules, support plans, and optimizer state. Separate learned-point bits from moment and residual precision.
6. **Only then test black-box samplers.** Compare wrapped Langevin, coordinate Gibbs, Fourier proposals, CMA-like population search on a torus, and gradient training at equal evaluation budgets.
7. **Scale the cleanest cells.** Repeat at deeper models and longer horizons before claiming parity or a ceiling.

## Compact conclusion

The strongest present conclusion is narrow and useful:

> Circle-backed learned coefficients are not the main performance bottleneck in the tested tiny transformer. Once optimizer state is placed in the emitted coefficient, their loss tax is only a few hundredths of one percent relative. The remaining meaningful deficit belongs to phase-state architecture, routing, encoding, readout, support allocation, and causal packet design.

The product-space opportunity remains real:

```text
continuous circles for smooth training
finite cyclic grids for discretization
wrapped proposals for black-box search
typed grapheme product packets for larger byte fields
```

But none of those opportunities should be credited before its own matched control exists.
