# Endpoint addition training learns a reusable full-adder circuit

Author: Carter Schonwald

## Question and entity boundary

The training signal is whole-addition endpoints at widths two through four;
neither intermediate carries nor local full-adder truth-table rows are labels.
The learned object is the circuit supplied as the fold function. Post-training
local evaluation identifies it as the complete Boolean full-adder circuit. The
nested multiplication execution then supplies that same learned circuit to an
outer multiplier-bit fold containing an inner carry-propagating addition fold.

These entities are distinct. The training learned the full-adder circuit. The
fold and the multiplication program were supplied. Exact multiplication is a
constructive execution of the learned circuit, plus a wiring check; it is not a
claim that the fold or multiplication algorithm was learned.

The outer fold walks multiplier bits and conditionally adds a shifted
multiplicand. The inner fold calls the learned full-adder circuit on accumulator
bit, addend bit, and carry, then propagates the returned carry. A width-`w`
product therefore uses outer depth `w`, inner depth `2w`, and `2w^2` sequential
applications of the learned circuit per operand pair.

## Frozen sources and evaluation panels

The clean pushed instrument commit is
`9c7ea0b53e9832b65d256c765b85310a20ae3693`. It loads four independently
verified calculator checkpoints: one historical-root replay and three fresh
training-root instances. Every checkpoint supplies five frozen argument banks:
shared, transported shared, balanced independent, balanced cloned, and the
prefix-only unshared diagnostic.

Three new executions elected distinct 256-bit OS-CSPRNG evaluation roots. Each
execution crossed all four source checkpoints with the same exhaustive operand
panels at widths 1 through 6 and the same 4,096-pair root-derived panels at
widths 8, 12, and 15. One execution performs 78,054,560 full-adder applications
across the four checkpoints and five banks. Width 15 has outer depth 15, inner
depth 30, and 450 sequential cell applications per product.

## Results

Counts below are incorrect products. A zero spans all four frozen checkpoints
and all three fresh evaluation roots.

| Argument bank | w1 | w2 | w3–w6 | w8 | w12 | w15 | Result |
|---|---:|---:|---:|---:|---:|---:|---|
| Shared | 0 | 0 | 0 | 0 | 0 | 0 | Exact |
| Transported shared | 0 | 0 | 0 | 0 | 0 | 0 | Exact |
| Balanced independent | 0 | 0 | 0 | 0 | 0 | 0 | Exact |
| Balanced cloned | 0 | 0 | 0 | 0 | 0 | 0 | Exact |
| Prefix unshared | 0 | 0 | 18–63 onward | 4,078–4,096 / 4,096 | 4,096 / 4,096 | 4,096 / 4,096 | First untrained cell breaks |

The exhaustive prefix-only counts are independent of the three sampled-panel
roots:

| Frozen checkpoint | w1 / 4 | w2 / 16 | w3 / 64 | w4 / 256 | w5 / 1,024 | w6 / 4,096 |
|---|---:|---:|---:|---:|---:|---:|
| Historical replay | 0 | 0 | 20 | 254 | 1,021 | 4,094 |
| Fresh 01 | 0 | 0 | 20 | 162 | 1,012 | 4,044 |
| Fresh 02 | 0 | 0 | 18 | 251 | 1,021 | 4,076 |
| Fresh 03 | 0 | 0 | 63 | 136 | 1,024 | 4,077 |

Every failed prefix measurement preserved product bits zero through three and
first differed at product bit four. All representations received the same kind
of whole-addition endpoint supervision; they differed in how that signal was
routed to parameter storage. Original exposure records show that prefix cells
four through twenty-nine received zero training exposure. Multiplication width
two uses exactly the trained four-cell prefix; width three first requires six
cells. The first wrong outer step varies with the frozen random cell and
operands, while the first wrong physical bit does not.

## Artifact identity and verification

| Execution | Result SHA3-256 prefix | Bundle SHA3-256 prefix |
|---|---|---|
| Fresh panel 01 | `47fa0ea6aa13` | `a3bec3c92663` |
| Fresh panel 02 | `5cf9fe0dfc1c` | `eb3150cb2773` |
| Fresh panel 03 | `b73f844d0685` | `ca14f7741a15` |

All three bundles passed content-name and full-digest checks, CRC checks,
thirteen source-snapshot checks, start/result identity, nested verification of
all four source calculator artifacts, restricted checkpoint reload, and exact
semantic regeneration of every multiplication measurement.

The v1 run record contains the exact commit, source hashes, configuration,
fresh root and derived panel seeds, but omits command and machine/runtime
identity required by the current archive protocol. The results remain
recomputable on the present checked source; future runners must record those
fields before execution rather than silently treating v1 as a complete runtime
provenance template.

## Supported boundary

Whole-addition endpoint training with latent carries produced the complete
full-adder circuit. That learned circuit can be frozen and supplied to a nested
fold, where it executes every declared multiplication pair through outer depth
15 and inner depth 30. Fully exposed fixed banks learn the same circuit in
every slot and also execute exactly; the prefix bank corrupts exactly where its
first physical slot never received the endpoint signal.

Once hard decoding makes the finite circuit exact, deeper composition under the
known fold is constructively entailed. The long execution is still useful
evidence that the learned object really is an interoperable fold argument and
that the implementation applies it correctly. It does not compare different
supervision semantics, learn multiplication, learn either fold, or test
continuous-state error accumulation.
