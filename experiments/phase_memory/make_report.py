from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def save_relation(results: Path, plots: Path) -> None:
    df = pd.read_csv(results / "relation_results.csv")
    part = df[df["split"] == "heldout_roles_long_horizon"]
    stats = part.groupby("model")["normalized_mse"].agg(["mean", "std"]).sort_index()
    plt.figure(figsize=(7.2, 4.2))
    plt.bar(stats.index, stats["mean"], yerr=stats["std"], capsize=4)
    plt.yscale("log")
    plt.ylabel("Normalized MSE, held-out roles, 32 writes")
    plt.title("Compositional relation kernel")
    plt.tight_layout()
    plt.savefig(plots / "relation_composition.png", dpi=180)
    plt.close()


def save_latest(results: Path, plots: Path) -> None:
    df = pd.read_csv(results / "latest_results.csv")
    df = df[df["split"] == "heldout_roles"]
    stats = df.groupby(["model", "collision_probability"])["accuracy"].agg(["mean", "std"]).reset_index()
    plt.figure(figsize=(7.2, 4.2))
    for model, group in stats.groupby("model"):
        plt.errorbar(group["collision_probability"], group["mean"], yerr=group["std"], marker="o", capsize=3, label=model)
    plt.axhline(1 / 8, linestyle=":", linewidth=1, label="chance")
    plt.xlabel("Probability an earlier write uses the queried key")
    plt.ylabel("Latest-value accuracy")
    plt.title("Overwrite retrieval")
    plt.ylim(0, 1.05)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots / "latest_overwrite.png", dpi=180)
    plt.close()


def save_cpp(results: Path, plots: Path) -> None:
    df = pd.read_csv(results / "phase_memory_timing.csv")
    order = ["complex_raw", "amp_phase", "real_pair_phase", "phase_local_hard", "phase_local"]
    plt.figure(figsize=(7.2, 4.4))
    for model in order:
        group = df[df["model"] == model].sort_values("n")
        if group.empty:
            continue
        plt.plot(group["n"], group["median_ns_per_token"], marker="o", label=model)
    plt.xscale("log", base=2)
    plt.xlabel("Sequence length N")
    plt.ylabel("Median nanoseconds per token")
    plt.title("Pinned single-core C++ streaming latency")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots / "cpp_latency.png", dpi=180)
    plt.close()

    local = pd.read_csv(results / "phase_memory_local_windows.csv")
    plt.figure(figsize=(7.2, 4.2))
    for model, group in local.groupby("model"):
        group = group.sort_values("local_window")
        plt.plot(group["local_window"], group["median_ns_per_token"], marker="o", label=model)
    plt.xscale("log", base=2)
    plt.xlabel("Local suffix window W")
    plt.ylabel("Median nanoseconds per token")
    plt.title("Soft training path versus hard inference retrieval")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots / "local_window_latency.png", dpi=180)
    plt.close()


def save_lm(results: Path, plots: Path) -> None:
    df = pd.read_csv(results / "lm_summary.csv")
    plt.figure(figsize=(7.2, 4.2))
    plt.bar(df["model"], df["validation_bits_per_byte"])
    plt.ylabel("Validation bits per byte")
    plt.title("Tiny byte-LM trainability smoke, one seed")
    plt.tight_layout()
    plt.savefig(plots / "lm_bits_per_byte.png", dpi=180)
    plt.close()

    plt.figure(figsize=(7.2, 4.2))
    plt.bar(df["model"], df["ms_per_step"])
    plt.ylabel("Milliseconds per training step")
    plt.title("Tiny Python-autograd training cost")
    plt.tight_layout()
    plt.savefig(plots / "lm_step_time.png", dpi=180)
    plt.close()


def fnum(x: float, digits: int = 3) -> str:
    return f"{x:.{digits}f}"


def report(results: Path) -> str:
    rel = pd.read_csv(results / "relation_results.csv")
    rel_stats = (
        rel[rel["split"] == "heldout_roles_long_horizon"]
        .groupby("model")["normalized_mse"]
        .agg(["mean", "std"])
    )
    latest = pd.read_csv(results / "latest_results.csv")
    latest_stats = (
        latest[(latest["split"] == "heldout_roles") & (latest["collision_probability"] == 0.5)]
        .groupby("model")["accuracy"]
        .agg(["mean", "std"])
    )
    timing = pd.read_csv(results / "phase_memory_timing.csv")
    t8192 = timing[timing["n"] == 8192].set_index("model")
    windows = pd.read_csv(results / "phase_memory_local_windows.csv")
    w64 = windows[windows["local_window"] == 64].set_index("model")
    lm = pd.read_csv(results / "lm_summary.csv").set_index("model")
    deriv = pd.read_csv(results / "derivative_audit.csv").set_index("model")
    eq = json.loads((results / "equivalence_audit.json").read_text())
    checks = pd.read_csv(results / "phase_memory_correctness.csv").set_index("check")["value"]

    relation_rows = []
    for model in ["real_linear", "complex_raw", "amp_phase"]:
        row = rel_stats.loc[model]
        relation_rows.append(f"| `{model}` | {row['mean']:.6g} | {row['std']:.2g} |")
    latest_rows = []
    for model in ["real_linear", "complex_raw", "amp_phase", "phase_local"]:
        row = latest_stats.loc[model]
        latest_rows.append(f"| `{model}` | {row['mean']:.4f} | {row['std']:.4f} |")
    timing_rows = []
    for model in ["complex_raw", "amp_phase", "real_pair_phase", "phase_local_hard", "phase_local", "real_linear"]:
        row = t8192.loc[model]
        kib = row["recurrent_scalars"] * 4 / 1024
        timing_rows.append(
            f"| `{model}` | {row['median_ns_per_token']:.1f} | {row['tokens_per_second']/1e3:.1f}k | {int(row['recurrent_scalars'])} | {kib:.1f} KiB |"
        )
    lm_rows = []
    for model in ["real_linear", "complex_raw", "amp_phase", "phase_local"]:
        row = lm.loc[model]
        lm_rows.append(f"| `{model}` | {int(row['parameters'])} | {row['validation_bits_per_byte']:.4f} | {row['ms_per_step']:.2f} |")

    amp = t8192.loc["amp_phase", "median_ns_per_token"]
    raw = t8192.loc["complex_raw", "median_ns_per_token"]
    pair = t8192.loc["real_pair_phase", "median_ns_per_token"]
    hard = t8192.loc["phase_local_hard", "median_ns_per_token"]
    soft = t8192.loc["phase_local", "median_ns_per_token"]
    w64_hard = w64.loc["phase_local_hard", "median_ns_per_token"]
    w64_soft = w64.loc["phase_local", "median_ns_per_token"]

    return f"""# Phase-addressed rational memory: implementation and evidence

## The idea

Use a narrow complex address to bind a wide value into a small bank of recurrent memories. Let:

- `D` be the number of complex address features;
- `V` be the number of real value channels;
- `R` be the number of recurrence modes;
- `q_t, k_t in C^D` be the query and key at token `t`;
- `v_t in R^V` be the value;
- `lambda[r,a] in C` be the recurrence root for mode `r` and address feature `a`.

For phase addressing, normalize each complex coordinate independently:

```text
unit(z) = z / sqrt(|z|^2 + epsilon^2)
```

The recurrent state `S[r,a] in C^V` is updated by

```text
S[r,a] <- lambda[r,a] * S[r,a] + conjugate(unit(k_t[a])) * v_t
```

and read by

```text
y_t = sum over r,a of c[r] * unit(q_t[a]) * S[r,a].
```

Matching relations add coherently. Incompatible relations cancel by phase. Complex multiplication supplies binding, conjugation supplies unbinding, and complex recurrence roots supply decay plus oscillation. The exact streaming cost is `O(N R D V)` with `2 R D V` real recurrent scalars.

The local hybrid additionally stores the last `W` keys and values. Training uses a soft phase-match distribution. Inference may select the best recency-biased phase match directly, avoiding the `W x V` value blend.

## Implemented artifacts

- A Rust reference module in `crates/semantic-cells/src/phase_memory.rs`.
- Trainable PyTorch reference cells and mechanism tasks in `experiments/phase_memory/`.
- A scalar C++20 streaming implementation and matched paired-real expansion in `benches/reference/phase_memory_cells.cpp`.
- A tiny byte-language-model smoke test.
- Forward, reverse-gradient, finite-difference, and Hessian-vector audits.

The main hand-written-adjoint transformer is **not** wired to this operator yet. The Rust module was not compiled in this environment because neither `cargo` nor `rustc` was installed. Python and C++ artifacts were executed.

## 1. Phase earns itself on compositional relations

The task uses roles in `Z_8^3`. The target coefficient is a group character of the relative role, so composing three coordinate relations requires a multiplicative representation. Models train on sums of 8 writes, then evaluate on withheld role combinations and 32-write sums.

| model | held-out 32-write normalized MSE | seed std |
|---|---:|---:|
{chr(10).join(relation_rows)}

The amplitude-phase map reaches about `1e-4` normalized MSE and preserves that error under a fourfold increase in set size. The two additive encoders remain at the normalized zero-predictor loss.

This does **not** establish uniquely complex expressivity. A real sine/cosine pair implements the same group representation. The point is that the phase parameterization exposes the multiplicative law directly, rather than asking an additive embedding to synthesize it.

![Compositional relation result](plots/relation_composition.png)

## 2. A commutative global memory needs an overwrite escape hatch

The latest-value task always places the authoritative write last and injects earlier writes with the same key. A global sufficient statistic sums matching values and therefore cannot identify which matching write was latest. The suffix-local phase branch supplies that missing order information.

At collision probability `0.5`, held-out-role accuracy across three seeds was:

| model | accuracy | seed std |
|---|---:|---:|
{chr(10).join(latest_rows)}

The local hybrid remains at 100% throughout the tested collision range. This is a deliberately scoped result: the queried overwrite is guaranteed to be inside the local window.

![Overwrite result](plots/latest_overwrite.png)

## 3. Complex notation is not hiding extra real state

The native complex contraction and an explicit real-pair expansion use the same number of recurrent real scalars. The independent audit found:

- forward maximum absolute error: `{eq['complex_vs_explicit_real_pair_max_abs_error']:.3g}`;
- query-gradient maximum absolute error: `{eq['complex_vs_explicit_real_pair_query_grad_max_abs_error']:.3g}`;
- key-gradient maximum absolute error: `{eq['complex_vs_explicit_real_pair_key_grad_max_abs_error']:.3g}`;
- value-gradient maximum absolute error: `{eq['complex_vs_explicit_real_pair_value_grad_max_abs_error']:.3g}`;
- positive per-coordinate rescaling invariance error: `{eq['phase_positive_rescaling_invariance_max_abs_error']:.3g}`.

The streaming C++ implementation also compares the same multi-mode complex recurrence against its explicit paired-real state machine over 64 updates. Its maximum discrepancy is `{checks['complex_vs_real_pair_stream_max_abs']:.3g}`.

The semantic gain is the group-structured parameterization and its composition law, not a claim that real arithmetic cannot express the operator.

## 4. Pinned C++ latency

Environment: one pinned virtual AMD EPYC 9V74 core, `g++ -std=c++20 -O3 -march=native -DNDEBUG`. Each of five independent runs performs four warmups and takes the median of seventeen timed repetitions. The table below uses `D=16`, `V=64`, `R=4`, `N=8192`.

| implementation | ns/token | tokens/s | recurrent fp32 scalars | state bytes |
|---|---:|---:|---:|---:|
{chr(10).join(timing_rows)}

Key observations:

- phase normalization costs `{amp/raw:.2f}x` relative to unconstrained complex addressing here;
- native phase and the exact paired-real implementation are close: `{amp/pair:.2f}x` at `N=8192`, with either implementation winning by a small amount at different widths and lengths;
- the hard local inference path costs `{hard/amp:.2f}x` the phase-only global path and is `{soft/hard:.2f}x` faster than the soft local path at `W=64`;
- at `N=2048, W=64`, hard retrieval is `{w64_soft/w64_hard:.2f}x` faster than the soft value mixture;
- latency and state grow approximately linearly in address width `D`.

This is scalar reference C++, not a SIMD or GPU kernel. The result establishes that the mechanism is computationally ordinary enough to optimize, not that these are final production numbers.

![C++ latency](plots/cpp_latency.png)

![Local window latency](plots/local_window_latency.png)

## 5. Gradient and Hessian-vector audit

All four trainable reference cells pass centered directional finite differences and finite-difference-of-gradient HVP checks. The largest directional relative error is `{deriv['directional_relative_error'].max():.3g}` and the largest HVP relative error is `{deriv['hvp_relative_error'].max():.3g}`.

The measured PyTorch costs are reference-autograd costs on a small CPU batch, not kernel estimates. They show no hidden quadratic derivative path.

## 6. Tiny byte-model smoke

One tiny pre-norm block was trained for 300 CPU steps on a 10,307-byte stream. This test asks only whether the cells train stably in an ordinary next-byte objective.

| model | parameters | validation bits/byte | ms/step |
|---|---:|---:|---:|
{chr(10).join(lm_rows)}

All variants train. The phase models remain within `0.012` bits/byte of the raw-complex model. One corpus and one seed are not evidence of language-model superiority.

![Tiny LM validation](plots/lm_bits_per_byte.png)

![Tiny LM step time](plots/lm_step_time.png)

## What the evidence supports

The live hypothesis is:

```text
narrow phase-addressed long memory
+ exact rational recurrence modes
+ a small local hard-retrieval path
+ ordinary nonlinear channel mixing
```

The phase path is useful when the task rewards reversible binding, relative group composition, coherent reinforcement, or cancellation. The local path handles noncommutative order facts such as overwrite recency that a global sum cannot retain.

## What remains unproved

- No language-model quality advantage has been demonstrated.
- The group-character task is deliberately matched to phase composition.
- No CUDA kernel has been written.
- The main trainer's hand VJP, checkpoint format, optimizer state, and execution-plan integration remain to be implemented and tested.
- The correct allocation of address width, recurrence modes, and local window at model scale is unknown.

The next high-information experiment is a matched small model with the phase memory integrated into the real trainer, compared against a paired-real phase implementation, real linear attention, and the existing sparse-attention path at equal state bytes and measured FLOPs.
"""


def main() -> None:
    here = Path(__file__).resolve().parent
    repo = here.parents[1]
    results = repo / "results" / "phase_memory_final"
    plots = results / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    save_relation(results, plots)
    save_latest(results, plots)
    save_cpp(results, plots)
    save_lm(results, plots)
    text = report(results)
    (results / "RESULTS.md").write_text(text)
    (here / "RESULTS.md").write_text(
        "# Phase-memory results\n\n"
        "See the stamped [result report](../../results/phase_memory_final/RESULTS.md), "
        "including raw tables and plots.\n"
    )


if __name__ == "__main__":
    main()
