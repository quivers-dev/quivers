# Noisy semantic parser

The QVR module declares a two-tape edit channel, a deduction, and a Boolean
interpretation. The learning provider specializes the channel's supported
edit occurrences, enumerates typed proofs with `parse_proofs`, and applies
the checked interpretation to each proof. Parallel edits retain distinct
identities even when they produce the same canonical word.

Prepare an evidence bundle from the repository root.

```sh
python demos/noisy-parser/publish.py /tmp/noisy-parser-publication
```

This command runs the locked native marginal, the finite evaluation, and
the three training stages. It writes the snapshot references used by
preferences and rewards before locking their experiments. The initial
probability and expected reward are `13/20` and `21/40`. The preference
stage freezes the meaning-label snapshot and compares the probabilities
of the two meanings after summing over edits and proofs. The reward stage
samples edit/proof pairs and retains each action's behavior log probability.

Render the exported project with Quarto and a standard-library Python 3.10
or later on `PATH`.

```sh
cd /tmp/noisy-parser-publication
quarto render report.qmd
```

The pre-render hook reads `report.qmd`, the run receipts under `evidence/`,
and the source and data files pinned by those receipts. The HTML includes
the run and projection IDs. The `.cache` directory holds fitted snapshots,
checkpoint state, and other reusable execution products. The renderer
works with the exported project when this directory and the training
environment are absent.

Inspect the same report with `qvr weave --verify report.qmd` or
`:evidence report.qmd` in the QVR REPL and TUI. The language server reports
the same diagnostics and shows the projection on hover.

The finite provider accepts a single observed symbol, a one-step edit
channel with distinct weight slots, a unit-weight bounded proof query,
and Boolean feedback. Its optimizer is CPU float64 AdamW. A
`--stop-after` checkpoint resumes at the next completed update or rollout
group using `qvr experiment run ... --resume CHECKPOINT`.
