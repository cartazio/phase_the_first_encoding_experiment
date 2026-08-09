# Root-257 Positive-Mass Partial Terminal Record

Author: Carter Schonwald

Timestamp: 2026-08-09 00:42:02 NYC

## Treatment identity

The terminated treatment used singleton bytes, one ordered root-257 byte angle
copied into 260 input phase lanes, three semantic fact lanes, Euclidean matrix
parameters, FP32 compiled execution, and 263 direct positive circular-mass
output voters with one learned shared concentration. It loaded source commit
`4fb55a005f08758db6f931915073ad3e7ae2ada1` and ran under board key
`primephase_root257_singleton_repeated_input_positive_mass_votes_unit_concentration_float32_compiled_10k_seed1847293651__2026-08-08_23-13-06_NYC`.

Carter explicitly stopped the admitted 10,000-update run after it remained
decisively worse than the established joint categorical Phase decoder. The
exact trainer leaf was terminated while its supervisor remained alive long
enough to record the nonzero exit. The board is `failed` with
`full run returned 4294967295`; the dashboard independently classifies the
partial journal as `interrupted` with zero parse errors. No run artifact was
deleted.

## Partial terminal measurements

The journal ends at step 4,893 with train BPB `5.9888837459`, finite pre-clip
gradient norm `0.9392408133`, shared concentration `4.2852339745`, voter
coherence `0.9435668588`, and entropy `4.5803642273` nats. The last completed
validation is step 4,875: train/IID/OOD BPB `6.0088963351 / 6.0015866487 /
5.9961504239`, gradient norm `0.8342418671`, concentration `4.2620453835`,
coherence `0.9395667911`, and entropy `4.5949525833` nats.

The voters eventually began separating: coherence fell from approximately
`0.997` around step 2,000 to approximately `0.94` at termination while
concentration increased above four. That slow escape improved BPB smoothly but
did not recover the large gap to the established categorical Phase treatments;
it is evidence about slow symmetry breaking, not a successful 10K result.

## Integrity evidence

The partial journal contains 4,940 JSON records, including exactly 4,893 unique
and contiguous measurements spanning steps 1 through 4,893. All 196 expected
validations through step 4,875 are present. There are zero malformed records,
zero missing measurement steps, zero missing expected validations, and zero
completion records. The journal SHA3-256 is
`d7a5b4807cb3309e57e667e9b3a70b23c1494253fd98444b665ea22ae0ad8c8e`.

The last logarithmic checkpoint is step 4,871. A restricted
`torch.load(..., weights_only=True)` verified `step=4871`, configured terminal
step 10,000, input `repeated_root257`, output
`accumulated_positive_root257_circular_votes`, FP32, Euclidean matrices, and
`learned_unit_concentration`. Its SHA3-256 is
`2a2a24639561c2975f817a3f7169ee262a89961aa9bf3316dbfc28122ca1415a`.

Primary artifacts:

- `logs/productofmadnese/<board-key>__admitted_10k.ndjson`
- `runs/productofmadnese/checkpoints/<board-key>/full.step-004871.pt`
- `runs/productofmadnese/launches/<board-key>/worker.stderr.log`
- `runs/productofmadnese/experiment_board.json`

## Next treatment boundary

This run tested the ordered 256-points-on-a-circle input only with a direct
circular output law. It did not pair that input with the historical basic Phase
joint categorical decoder. The next admitted cell must use the same ordered
root-257 input and the historical learned 526-to-8 phase observer followed by
the fixed 256-way projective bit-code categorical decoder. Carter's separately
proposed direct-last-eight categorical decoder remains a different future cell.
