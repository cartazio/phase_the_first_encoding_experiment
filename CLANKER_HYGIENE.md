# Clanker hygiene

Author: Carter Schonwald

This is the operational map for humans and automated agents working on Phase:
The First Encoding Experiment. The code is for Carter. Compilation and static
checks are necessary; formatting is a changeset operation, not ambient cleanup.
Preserve logical changeset boundaries.

This file adapts the general hygiene and reboot protocol from Carter's
`sparsest_ninja_model_trainer` repository to this Python/CUDA experiment tree.

## Agent authorization gate

Before doing substantive work in this repository, an automated agent must:

1. Read this file completely.
2. Read [`writing_requirements.md`](writing_requirements.md) completely and use
   its document-level meaning requirements for prose, identifiers, schemas,
   tests, logs, and result summaries.
3. Load and apply the environment-provided critical-reading discipline.

If the critical-reading discipline cannot be loaded, the agent must stop before
analyzing or modifying repository state and report the missing capability to
Carter. A summary, handoff, excerpt, or prior familiarity is not a substitute.

## Carter collaboration invariant

Do not silently do something other than Carter requested. Do not manufacture
controls or gates. Subject to reproducible code and run records, jump among
promising ideas, find behavior that works, and then ablate successful
mechanisms. Surface a proposed deviation before acting on it.

## Tool-builder invariant

We are tool-using tool builders. Default to reusable libraries, well-typed
operations, composable command-line tools, and inspectable mechanisms—not
applications.

A library owns its types, equations, pure transformations, stable interfaces, and
tests. Its callers own application policy: traversal, orchestration, batching,
persistence, caching, services, user interfaces, and model-specific wiring.
Do not invent those application layers as prerequisites for completing a
library. Build an app only when Carter requests one or the task's actual
external behavior requires one.

Library-first does not prescribe repository topology. A coherent monolib with
internal modules and a diversity of small libraries are both valid. Choose the
boundary that preserves reuse, explicit behavior, and comprehensibility; do not manufacture
repos, packages, processes, or deployment units merely to look modular.

Corpus/data libraries own acquisition, normalization, provenance, splits, and
byte-exact delivery. Tokenization and representation choices—including
grapheme grouping, class runs, packets, capacities, semantic lanes, and
byte-to-state encodings—belong to model-design libraries. Do not push a model
choice downward merely because several model experiments may reuse it.

Subagents are informational only. Their reports must be surfaced to Carter; no
edit, command, process action, plan change, or decision may follow from a report
until Carter explicitly authorizes that concrete action.

## Non-negotiable rules

1. Read before changing. Do not infer a subsystem from filenames or one call
   site.
2. Inspect `git status`, staged state, and relevant diffs before mutation.
3. Existing dirty changes are evidence. Never overwrite, reformat, stage, or
   commit them merely because they are nearby.
4. A formatter may touch only the coherent changeset currently being authored.
   Repository-wide formatting requires a green committed tree and its own
   changeset.
5. Stage semantic changes by exact path or hunk. Inspect `git diff --cached`,
   `git diff --cached --check`, and the staged stat before commit.
6. Checkpoint coherent work promptly. One commit should state one fact; an
   explicitly named WIP commit is preferable to unrecoverable partial state.
7. Run Python tools through `uv`. Typecheck and lint a script before executing
   it.
8. Use native Windows paths, Git, Python, `uv`, and CUDA unless Carter
   explicitly asks for WSL.
9. Every new program execution elects fresh 256-bit roots from the
   operating-system CSPRNG and records each named root plus its provenance in
   the run log and checkpoint. Training/initialization owns a different root
   from evaluation, diagnostics, proposals, and other non-training uses. Reuse
   a training root across matched arms only for the same logical random object;
   deterministic named substreams stay beneath their owning root. A recorded
   root may be supplied explicitly for replay, never as the default new run.
10. Never print, copy, commit, or persist credentials from the environment.
11. Generated measurements are not source. Preserve command, configuration,
    corpus hashes, code state, machine/runtime identity, seed, and raw output.

## Reboot protocol for big models with small working context

Maintain a short top-level `REBOOT.md` containing:

- one pointer to `TODO_QUEUE.md`, which owns the canonical ordered task list
  and per-task checklists; do not duplicate that queue into reboot prose;

- the exact goal and current continuation point;
- Carter's hard corrections in project vocabulary;
- decisions and the evidence that selected them;
- rejected approaches that must not silently return;
- facts labeled `verified`, `agent-reported`, or `not done`;
- live subagent jobs, their read/write scope, and blockers;
- clarifying source, code, corpus, log, and checkpoint paths;
- the exact admission gate before tests, timings, launches, or publication
  claims count;
- the first commands to run after restart.

Keep general rules here and task state in `REBOOT.md`. Treat `REBOOT.md` as an
operational artifact, not authority. After restart: reload Carter's preferences
and skills, read this file and `REBOOT.md`, inspect live agents, then verify Git,
code, diffs, processes, logs, and checkpoints before acting.

## Experimental evidence protocol

Every result intended as evidence records:

- exact commit and dirty/clean state, plus content hashes of relevant dirty
  source files;
- complete command and configuration;
- corpus identity, split definition, and content hashes;
- machine, OS, Python, PyTorch, CUDA, compiler, and GPU identity;
- full-width CSPRNG-originated root seed and typed derived streams;
- raw output, synchronized timing, throughput, and peak memory;
- metric definitions, stopping rule, failures, and excluded runs.

For matched comparisons, reuse the root only for the same logical random
objects. Optional consumers must have independent derived streams so enabling a
logger, evaluator, or treatment does not shift training samples.

## Checkpoint contract

A resumable checkpoint includes model, optimizer, completed update, sampler
state at the last consumed logical batch, CPU and CUDA RNG state, configuration,
architecture/schema identity, corpus/split identity, and code provenance.
Checkpoint writing alone is not reboot hygiene: exercise the load path and one
continued update before launching a long run.

Save the terminal checkpoint and intermediate checkpoints appropriate to the
run's time scale. Write checkpoints atomically through a temporary sibling.
Never label a run complete before its terminal checkpoint and completion record
are durable.

## Python and formatting foot-guns

- `ruff format` mutates files. Never run it broadly across mixed dirty work.
- `ruff check` and Pyright in a dirty tree do not prove a staged snapshot.
- `torch.compile` correctness must be compared against eager forward, loss, and
  gradients on the intended device/dtype before throughput evidence counts.
- CUDA synchronization in logging, scalar extraction, evaluation, or corpus
  transfer can dominate tiny-model wall clock. Profile end-to-end before naming
  a bottleneck.
- A synthetic batch-cap sweep diagnoses model/optimizer geometry; it does not
  determine real pipeline throughput.
- A checkpoint with untested deserialization is merely a file.
- TensorBoard is not the active dashboard. Do not resurrect it implicitly.

## Git procedure

Before work:

```text
git status --short --branch
git diff --check
git diff --stat
```

Before commit:

```text
git diff --cached --check
git diff --cached --stat
git diff --cached
```

Never use `git reset --hard`, broad `git restore`, or checkout as a cleanup
shortcut. Preserve mixed work first, then separate it by proven paths or hunks.

## Artifact integrity

Final non-VCS evidence artifacts normally use:

```text
{description}_v{n}_{YYYYMMDDTHHMMSS}NYC_{sha3-prefix}
```

The suffix is the first twelve hex digits of SHA3-256 over exact contents; the
timestamp is America/New_York. Git-versioned live source and stable navigation
files use descriptive names without timestamp churn.
