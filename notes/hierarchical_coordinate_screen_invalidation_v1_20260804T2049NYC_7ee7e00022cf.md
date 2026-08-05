# Hierarchical Coordinate Screen Invalidation Manifest

Author: Carter Schonwald

Recorded: 2026-08-04 20:44 EDT

Status: immutable disposition record

This manifest does not alter or delete either content-addressed result. It states
which measurements from the earlier completed run satisfy coordinate contract v2.

## Artifacts

Superseded for hierarchy-bound metrics:

- path:
  `results/phase_token_transformer/phase_prose_transformer_results_v12_20260804T202139NYC_773be937656e.json`
- SHA3-256:
  `773be937656ef34c6743947d6ec64a14e2e3d19d64648584df9c305b9b1ad306`
- source commit: `9138da8`
- source SHA3-256:
  `16bb834b2ce72b7ed230982f016b6700b7daef4c098891d5735e0c227996e047`
- completion: normal `run_completed` at 2026-08-04 20:21:39 EDT

Authoritative corrected run:

- path:
  `results/phase_token_transformer/phase_prose_transformer_results_v12_20260804T203046NYC_0df11540d748.json`
- SHA3-256:
  `0df11540d748e9c8aa15e367c858ddcb268e7090a27d644e4ebf2bc90c354832`
- source commit: `d85ff75`
- source SHA3-256:
  `ccb435f523afbed6ba53d46f117d1915d94a654c45dc5aa724c6a52ac7d4a827`
- completion: normal `run_completed` at 2026-08-04 20:30:46 EDT

Both runs used experiment root
`bc8fb3912d554280759ce5dfb045dd35c89b2f7c2f63af845ecc10577ac83bdf`.
The earlier run completed before a requested termination could take effect. It
must not be described as aborted.

The governing contract is
`notes/coordinate_state_contract_v2_20260804T2011NYC_acb7a573dbcc.md`,
SHA3-256
`acb7a573dbcc71956d7eec1b5d4c4c458057ff44588993c95a65254f1ded9107`.

## Cause

The earlier evaluator treated these child-local ordinals as globally independent
identities:

- `line_within_paragraph`
- `byte_within_line`

Contract v2 instead defines nested path identity:

- paragraph exact: predicted paragraph equals target paragraph
- line exact: paragraph exact and local line exact
- byte exact: line exact and local byte exact

Innovation must cascade through the same hierarchy. A changed paragraph makes the
line path innovative even if the local line ordinal coincides. A changed line
makes the byte path innovative even if the local byte ordinal coincides.

The corrected source centralizes these laws in
`hierarchical_path_exact_masks` and `hierarchical_innovation_masks`, applies them
to corpus audits, true forecast metrics, and predicted-innovation metrics, and
contains a coincidence fixture that fails if a parent mismatch is ignored.

## Disposition

The following earlier measurements remain valid:

- causal byte-language-model train and validation losses
- byte accuracies and all byte-loss trajectories
- optimizer objectives and gradient telemetry
- forecast marginal NLLs for paragraph, line, and byte banks
- forecast posterior entropy and phase-moment radius
- paragraph-only exactness and paragraph innovation metrics
- seeds, model configuration, parameter count, and throughput as recorded

The following earlier measurements are superseded and must not be cited as
parent-scoped path results:

- line and byte exact accuracy
- line and byte continuation accuracy
- line and byte innovation-conditioned exact accuracy
- line and byte true or predicted innovation rates
- line and byte innovation precision or recall
- corpus line and byte hierarchy-audit counts or rates

Old child-local values may be retained only as explicitly labeled local-ordinal
diagnostics.

## Replay proof

The strict analysis
`results/phase_token_transformer/hierarchical_coordinate_screen_analysis_v1_20260804T204119NYC_d1337a6fc0ab.json`
has SHA3-256
`d1337a6fc0ab73563b48601d54f9cedd2bd8d024ff4b9fb954d77acc878063f5`.

It recursively compared both JSON artifacts:

- 429 scalar differences were observed
- 401 were corrected hierarchy-coordinate reports
- 20 were corrected hierarchy corpus audits
- one was the new hierarchy preflight law
- one was the changed transformer source digest
- six were wall-clock timing
- unexpected differences: zero

It additionally verified exact equality of 123 training records, 21 byte
observations, and 21 forecast-distribution summaries. The correction changed
measurement semantics, not the trained trajectories.

The corrected artifact is authoritative for all scientific conclusions about
hierarchical coordinate forecasting.
