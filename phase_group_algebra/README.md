# Phase group algebra: exact multi-phase semantics with sparse holonomic compression

## The end goal

Build a phase-native latent object that is simultaneously:

- an exact carrier for bytes or Unicode codepoints;
- able to represent a pure meaning or a genuine unresolved mixture;
- equipped with cheap binding, unbinding, translation, and finite differences;
- compatible with pointwise/convolution exchange;
- differentiable in the model hot path;
- certifiable by an exact finite-field backend;
- compressible when the semantic state has only a few active phase atoms.

The object that actually supplies all of this is the group algebra of a finite
phase group, together with its Fourier/moment representations.

## Core object

For the three pairwise-coprime Unicode clocks

    m = (101, 103, 109)
    N = 101 * 103 * 109 = 1,133,927

we have

    C_101 x C_103 x C_109  ~=  C_N.

Choose a coefficient ring or field `A` and form

    V_A = A[C_N].

For neural use, `A = R`. For exact checks, this bundle also instantiates
`A = F_p` with

    p = 15,874,979 = 14 N + 1,

so the field contains an exact primitive `N`-th root of unity.

`V_A` is the free `A`-module with one basis atom `delta[c]` for every group
position `c`.

A pure semantic/codepoint state is

    x = r delta[c].

A mixed state is

    x = sum_c a[c] delta[c].

No component binding is lost. The scalar/module norm can carry global emphasis;
the normalized module direction can carry meaning.

## Algebra

Binding is group convolution:

    delta[a] * delta[b] = delta[(a+b) mod N].

Unbinding uses the involution

    delta[a]^* = delta[-a].

Translation by `h` is

    tau_h x = delta[h] * x.

A group finite difference is

    Delta_h x = tau_h x - x
              = (delta[h] - delta[0]) * x.

Pure binding, unbinding, and translation are exact index arithmetic. A sparse
mixture with `S` atoms translates in `O(S)`.

## Where the phases live

Let

    omega = exp(2 pi i / N).

The full Fourier/moment coordinates are

    M[k] = sum_c a[c] omega^(k c).

Then

    Fourier(x * y)[k] = M_x[k] M_y[k],
    Fourier(tau_h x)[k] = omega^(k h) M_x[k],
    Fourier(Delta_h x)[k] = (omega^(k h)-1) M_x[k].

For real coefficients, the full real module decomposes into one real axis plus
2-D rotation planes:

    R[C_N] ~= R + direct_sum_{k=1}^{(N-1)/2} R^2.

A group position `c` acts on plane `k` as rotation by `2 pi k c / N`.
This is the precise version of "a real vector space/module with angles as
semantic directions."

## The three-phase codepoint carrier is a sketch

The familiar CRT phases are exactly the three Fourier characters at frequencies

    k_1 = N/101,
    k_2 = N/103,
    k_3 = N/109:

    exp(2 pi i c/101) = omega^(k_1 c), etc.

For one pure codepoint, those three coordinates are injective. For a mixture,
they are only three linear measurements of the exact module state and can
collide.

The previous cross-clock moments are also ordinary Fourier samples:

    z_i(c) conj(z_j(c)) = omega^((k_i-k_j)c).

So the mixed-state repair was not mysterious density-matrix magic. It added
three difference frequencies to the phase sketch.

## Sparse mixtures become holonomic sequences

If

    x = sum_{j=1}^S a_j delta[g_j],

then

    M[k] = sum_{j=1}^S a_j lambda_j^k,
    lambda_j = omega^(g_j).

As a sequence in `k`, `M[k]` is C-finite/holonomic of generic order `S`. Its
annihilator is

    P(z) = product_j (z-lambda_j).

Consequences:

- `2S` consecutive moments recover an `S`-sparse scalar state exactly in the
  exact-field backend via Berlekamp-Massey/Prony plus a Vandermonde solve.
- the minimal recurrence order is the exact sparse support size generically;
- translation preserves order and updates recurrence coefficient `C[i]` by a
  geometric factor `mu^i`;
- addition has order at most `S_1+S_2`;
- convolution/binding has order at most `S_1 S_2`;
- group finite difference has order at most `2S`;
- finite difference along the moment index reweights existing atoms and
  preserves the annihilator generically.

This reconnects the original holonomic-representation idea to phase semantics
without invoking holonomy.

## Representation zoo

The same semantic state can use several execution representations:

1. **Pure point**: `(group_index, emphasis)`. Nominally 8 bytes.
2. **Sparse atoms**: sorted `(group_index, coefficient)` pairs. Exact.
3. **Phase moments**: selected/full Fourier planes. Translation, binding, and
   differences are pointwise.
4. **Holonomic record**: annihilator plus initial moments. Useful for capacity
   tracking, adaptive compression, and representation conversion.
5. **Dense atom basis**: one scalar per group point. Exact, 4.54 MiB for one
   fp32 scalar field over the Unicode group.
6. **Full spectrum**: exact invertible Fourier representation. Too large per
   model channel, but useful as a batch backend or oracle.

A semantic-cell implementation should switch representations according to
support/order and intended operations rather than declaring one universal form.

## What was implemented and checked

### Exact C++ / finite-field oracle

- CRT codepoint roundtrip across the Unicode range.
- pure binding and unbinding;
- sparse mixtures without the three-phase binding loss;
- translation and group finite differences;
- exact multidimensional NTT over the full 1,133,927-element Unicode phase
  group;
- convolution-to-pointwise exchange;
- finite-difference-to-pointwise-multiplier exchange;
- exact sparse recovery from `2S` moments through `S=256`;
- C-finite order/closure checks;
- sparse versus dense/NTT backend timing.

### Differentiable PyTorch reference

- vector-valued phase-moment state;
- vectorized and streaming encoders;
- translation, binding, finite difference, and query;
- dense circular-convolution oracle;
- gradient directional-derivative check;
- Hessian-vector-product check;
- forward/gradient/HVP timing.

### `semantic-cells` source landing

`crates/semantic-cells/src/phase_measure.rs` provides a paired-real moment state
with exact integer group addresses, vector payload insertion, translation,
finite differences, pointwise binding, and smooth query. Rust was not installed
in the execution environment and outbound DNS was unavailable, so this landing
is source-reviewed but not Cargo-certified. The C++ and Python implementations
are executable and passed their checks.

## Main measured results

On five Xeon Platinum 8573C vCPUs:

- full exact Unicode-group convolution by two forward transforms, one pointwise
  product, and one inverse transform: median **0.276 s** across nine focused
  repetitions;
- pointwise multiplication itself: roughly **0.4 ms** for all 1,133,927 field
  coordinates;
- direct sparse convolution with a dense accumulator:
  - about **0.218 s** near 4,100 atoms per operand;
  - about **0.521 s** near 8,200 atoms per operand;
  - crossover with the full exact transform therefore lands between those
    supports for random square convolutions in this implementation;
- exact `2S`-moment recovery succeeded in all tested trials through `S=256`;
  median decode time was dominated by the deliberately simple full-root scan:
  - `S=64`: about **0.14 s**;
  - `S=128`: about **0.27 s**;
  - `S=256`: about **0.66 s**;
- hot exact field operations stabilized near **0.9-1.1 ns per stored moment**
  for translation, binding, and finite difference;
- differentiable complex128 algebra matched dense/direct references at roughly
  `1e-14` relative error;
- vectorized versus streaming state matched at `2.7e-16`;
- JVP and HVP checks were about `3.5e-10` and `3.7e-10` relative error.

## Candidate neural primitive

For exact input group points `g_t`, real amplitudes `a_t`, and real value vectors
`v_t`, retain `K` complex moments:

    M[k] = sum_t a_t omega^(k g_t) v_t.

Then:

- semantic translation by `h` is `M[k] *= omega^(k h)`;
- scalar semantic binding is pointwise multiplication;
- group finite difference is `M[k] *= omega^(k h)-1`;
- a smooth query at `q` is a truncated inverse-Fourier correlation;
- optional exact sparse decode is outside the neural hot path;
- recurrence/Hankel order supplies an adaptive mixed-state complexity signal.

A temporal memory can add rational decay/rotation modes independently:

    State[r,k] <- lambda[r,k] State[r,k] + input_moment[k].

The semantic phase index `k` and temporal recurrence mode `r` are separate axes.

## The important capacity contract

A fixed bank of `K` consecutive phase moments is generically injective only for
scalar states with at most `K/2` distinct atoms. Addition and binding can grow
support/order:

    add:       S <= S_1 + S_2
    bind:      S <= S_1 S_2
    group diff S <= 2 S_1

The system therefore needs one of:

- adaptive moment/order growth;
- sparse atom fallback;
- learned or explicit compression/pruning;
- a declared lossy fixed-capacity phase sketch.

This is not a defect hidden behind "complex embeddings." It is an explicit,
computable semantic-capacity budget.
