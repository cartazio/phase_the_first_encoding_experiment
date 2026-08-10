# Replication record — 2026-08-10, CPU (4-core container, torch 2.13.0+cpu)

Every imported panel re-run from its landed harness at the recorded seeds.
Raw journals in this directory.

## Attention microbench headline panel (500 steps, seed 20260809, eval_bpb)

| arm | archived | replay | diff |
|---|---:|---:|---:|
| phase_original | 3.290191 | 3.290191 | −3e−7 |
| phase_rope_clocks | 3.188218 | 3.188220 | +2e−6 |
| phase_realQK_no_rope | 3.305895 | 3.305894 | −1e−6 |
| phase_realQK | 3.067263 | 3.067263 | −2e−7 |
| qwen_micro | 2.832298 | 2.832505 | +2e−4 |
| qwen_fixed_phase_input | 3.045582 | 3.058182 | **+1.26e−2** |

The four phase arms replicate at the run-to-run noise floor: the
3.290 → 3.067 routing/position ablation is locally re-derived. The
`qwen_fixed_phase_input` discrepancy is the retired `seed + 31*i` law made
visible — the archived record evidently ran at a shifted seed, so one arm's
seed noise (~0.013 BPB) already exceeds half the note's claimed 0.022
"near-equality". Combined with the parameter confound, the Qwen comparison
rows should not be cited until re-run parameter-matched and seed-matched.

## Compact-support panel (400 steps, seed 20260810, final validation BPB)

vanilla_full 3.4327, box_full 3.6047, stiefel_full 3.6934 — identical to the
archived records at four decimals. vanilla_phase8 5.1515 vs archived 5.1487
(+0.0028; the projective-distance path is the most reduction-order-sensitive).

## Class-run packet panel (340 steps, seed 20260810, final validation BPB)

packet_box 2.9839 — exact. packet_vanilla 2.7709 vs archived 2.7714 (−0.0005).

## Not replayable here

The pretrained-input micro-Qwen3 run and every prime-backbone campaign run
require `gitenberg_math_scifi_v1.bin` (untracked, on the Windows box) and, for
the campaign, CUDA. One-command completions from that machine:

    uv run python experiments/language_models/qwen3_inputs/run.py \
      --treatment byte --batch-size 32   # the missing control arm, ~300 s
