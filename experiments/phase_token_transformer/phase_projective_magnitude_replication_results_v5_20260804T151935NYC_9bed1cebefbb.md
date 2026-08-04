# Projective magnitude transport replication: v5 understanding note

Author: Carter Schonwald

## Question

The v4 observed-magnitude arm was directionally better than its parameter-matched
zero-signal control on one root. Does that separation repeat across independent
model/training roots?

## Experiment and analysis integrity

The model is unchanged from v4. V5 only adds:

- one invocation can train both transports from the same root;
- a typed `ProseEvaluation` preserves aggregate metrics and every evaluation
  batch loss; and
- a strict standalone analyzer validates equal parameters, identical initial
  evaluations, unique roots, common source hashes, and paired batch counts.

Each root trains a zero-signal control followed by an observed-magnitude model
from identical initial learned tensors and paired samplers. Both arms have
492,729 trainable parameters. The output magnitude exponent remains fixed at
zero. Six roots are independent; the 20 evaluation batches inside each root are
nested measurements, not extra independent model replications.

## Six fresh paired roots

All numbers are bits per byte. Positive differences mean observed magnitude is
worse.

| Root prefix | Validation zero | Validation observed | Difference | Test zero | Test observed | Difference |
|---|---:|---:|---:|---:|---:|---:|
| `60a55a8c` | 3.110 | 3.151 | +0.042 | 3.216 | 3.252 | +0.036 |
| `22148c63` | 3.124 | 3.113 | -0.011 | 3.313 | 3.295 | -0.017 |
| `4cf2e0ff` | 3.120 | 3.512 | +0.392 | 3.251 | 3.609 | +0.358 |
| `a8b85220` | 3.131 | 3.110 | -0.020 | 3.269 | 3.258 | -0.011 |
| `db3ce9d2` | 3.127 | 3.874 | +0.748 | 3.255 | 4.020 | +0.765 |
| `7c2785bb` | 3.165 | 3.155 | -0.009 | 3.315 | 3.306 | -0.008 |

The root-level validation means are 3.129 control and 3.319 observed, a raw
observed-minus-control difference of `+0.190` bpb. Test means are 3.270 and
3.457, difference `+0.187` bpb. Root signs split 3 better / 3 worse. Median
differences are much smaller and still worse: `+0.016` validation and `+0.014`
test.

An exact two-sided sign-flip test over the six root pairs gives `p=0.25` on
validation and `p=0.281` on test. Exhaustive empirical root bootstrap intervals
for the mean difference are approximately `[-0.005, +0.443]` validation and
`[-0.005, +0.439]` test. With only six roots and a heavy right tail, there is no
statistically established mean effect. Extra decimal places would be theater.

## What did replicate

The small favorable effect did not replicate reliably. Three favorable roots
improved test bpb by only about 0.008--0.017. Two observed-magnitude roots
degraded by 0.358 and 0.765 test bpb. The original v4 root happened to be a
favorable draw; treating it as a win would have been selection by one seed.

The two large failures also show post-warmup gradient spikes. Their maximum
recorded gradient norms from step 25 onward are about 36.0 and 26.2, while the
paired controls remain at or below 1.62. The ordinary-performing observed arms
remain at or below 1.57, except the mildly worse first root at 4.45. This is
evidence of a seed-dependent optimization instability, not proof of its exact
cause.

Final coefficient magnitude does not explain the failures by itself: one failed
root's largest magnitude coefficient is only about 0.132, smaller than several
stable roots. We did not record the distribution of log-RMS signals or realized
residual scales during training, so attributing the instability more narrowly
would be invention.

## Decision and next falsification

Reject the current scalar magnitude-conditioned sigmoid residual scale as a
quality candidate. Its occasional tiny gains do not pay for its large failure
mode. Keep it as a negative control and mechanistic probe.

Before proposing another magnitude operator, instrument the actual log-RMS
signals and realized attention/feed-forward scales over time. The next useful
question is causal and diagnostic: do failed roots develop exceptional signal
distributions before their gradient spikes, or does instability arise elsewhere
in the block?

The `ProseEvaluation` abstraction is retained: it now has four real consumers
and prevents aggregate-only evaluation from erasing paired evidence. No further
transport framework is warranted. The two empty magnitude-transport ADT cases
remain slightly ceremonial; revisit them only if a future case carries distinct
data or laws.
