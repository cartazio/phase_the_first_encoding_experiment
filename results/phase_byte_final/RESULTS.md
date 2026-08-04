# Phase bytes: phase as carrier, algebra, and confidence

## Idea

Encode byte `b` by characters of the cyclic group `Z/256Z`:

`chi_k(b) = exp(2 pi i k b / 256)`.

The radius is free to carry emphasis.  The phase tuple carries byte identity.
Componentwise multiplication performs byte addition; multiplication by the
conjugate performs byte subtraction.  This is not a feature analogy: it is the
group law executed in the representation.

## What worked

- All 256 identities and all 65,536 modular additions/subtractions decode exactly.
- The CRT carrier `(3,5,7,11)` exactly recovers ordinary sums in `0..510` and
  signed differences in `-255..255`; its product modulus is 1155.
- Scaling the phase tuple by radii spanning `exp(-8)..exp(8)` leaves byte decoding
  exact, so radius really can be used independently as emphasis.
- At angular noise sigma 0.05, one phase coordinate gets 0.194
  accuracy, four harmonics 0.976, and eight harmonics
  1.000.
- Summing noisy witnesses makes radius useful: bottom resultant-magnitude decile
  accuracy is 0.111; top decile is
  1.000.

## The decisive learned control

Train on 8,192 randomly selected byte pairs and evaluate on the other 57,344.
Mean unseen-pair accuracies over three seeds:

| model | parameters | unseen accuracy |
|---|---:|---:|
| analytic phase product + prototype decode | 0 | 1.0000 |
| phase product + learned linear head | 4,352 | 0.9850 +/- 0.0094 |
| fixed phase inputs, generic MLP | 28,000 | 0.4837 +/- 0.0166 |
| learned byte embeddings, generic MLP | 32,096 | 0.0019 +/- 0.0001 |
| random phase codes + product | 4,352 | 0.0060 +/- 0.0002 |

The phase carrier alone is not the result.  The product law is.  Random unit
phases do not generalize, and a generic MLP fed the same fixed phase coordinates
only partially rediscovers the algebra.

## Ordinary byte-model smoke

A tiny 16-byte-context MLP was trained for 300 updates on about 2 MB of repository
text.  Mean validation bits/byte over three seeds:

| input | bits/byte |
|---|---:|
| learned byte embedding | 3.4100 +/- 0.0771 |
| fixed phase carrier | 3.6348 +/- 0.0306 |
| fixed random carrier | 3.7874 +/- 0.0300 |
| fixed phase plus exact adjacent phase differences | 3.6670 +/- 0.0264 |

The fixed phase carrier beats a fixed random carrier, but loses to a learned
embedding in this ordinary predictor.  Explicit adjacent byte differences do not
help here.  So phase algebra is strongly useful on matching compositional tasks,
not a free universal language-model improvement.

## Long-horizon numerics and cost

Eight complex characters form a 64-byte float32 state.  On the available AMD
EPYC VM, the plain float32 update costs about
13.74 ns/byte at 100 million updates,
but eventually misdecodes because angle error accumulates.  Snapping the state
back to the nearest byte prototype every 1,024 updates costs
15.92 ns/byte and remains
correct.  Float64 costs 5.54 ns/byte
in this scalar build and remains correct.

The failure is useful: radius normalization alone cannot repair angular drift.
An exact symbolic carrier, float64, or occasional codebook projection is required
when the phase is meant to remain an exact byte register for arbitrarily long
rollouts.

## Scientific boundary

This establishes a working phase-native primitive:

1. phase carries a discrete input exactly;
2. multiplication/conjugation performs compositional relations;
3. magnitude can independently carry emphasis;
4. coherent summation produces a calibrated confidence signal.

It does not establish that all latent semantics should be phases, nor that a
phase input table automatically improves generic language modeling.  The next
model experiment should preserve and use the product/conjugate algebra inside
the sequence mixer instead of immediately feeding the carrier to an unrestricted
real MLP.
