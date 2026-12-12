# Bayesian Semantics Case Study

## Overview

When the parser in De Santo (2025) reads *Who do the Gems love?*, it predicts a
position for *do* before it confirms the base position of *who*. The prediction
for *do* remains in memory for seven parser steps. The prediction for *who*
remains for one. This duration, termed *Tenure*, is the difference between the
step at which the parser confirms a node (Outdex) and the step at which it first
predicts that node (Index). [De Santo 2025, §2.3 and Figure 1](https://aclanthology.org/2025.cmcl-1.5/)

We first recover the five lexical Tenure values in Figure 1 from a checked
Minimalist Grammar (MG) proof. We then use those values in a Bayesian
reading-time model with five constructed observations. The paper's empirical
analysis uses word-by-word reading times for subject and object relative
clauses, with lexical controls, surprisal, and participant and item effects.
The constructed observations below serve to check the likelihood calculation.
[De Santo 2025, §§3–4](https://aclanthology.org/2025.cmcl-1.5/)

## QVR source

The manifest selects the versions of the two packages.

```toml
--8<-- "docs/examples/source/bayesian_semantics_case_study/qvr.toml"
```

The grammar module constructs the proof and assigns input locations using
`project` and `map_locations`.

```qvr
--8<-- "docs/examples/source/bayesian_semantics_case_study/bayesian_semantics_case_study/grammar.qvr"
```

The traversal uses the projected tree to compute Index, Outdex, and Tenure.

```qvr
--8<-- "docs/examples/source/bayesian_semantics_case_study/bayesian_semantics_case_study/tenure.qvr"
```

The root module defines the likelihood conditional on the Tenure values.

```qvr
--8<-- "docs/examples/source/bayesian_semantics_case_study/bayesian_semantics_case_study.qvr"
```

The study links the likelihood to the replayed proof and the reading-time table.

```qvr
--8<-- "docs/examples/source/bayesian_semantics_case_study/bayesian_semantics_case_study/study.qvr"
```

## Understanding the model

We let \(\beta\) increase or decrease the expected reading time by a fixed
number of milliseconds per step of Tenure. For a word \(i\) with Tenure
\(x_i\), we put \(\beta \sim \operatorname{Normal}(0, 10)\) and observe
\(y_i \sim \operatorname{Normal}(400 + \beta x_i, 20)\), with the second
argument of each Normal giving its standard deviation. The intercept and
residual scale are fixed. The experiment obtains \(x_i\) by replaying the
proof and reads the constructed \(y_i\) from the example's CSV.

## Walkthrough

### Checking the proof

The lexicon has entries for the five words and two silent heads. Merge combines
*love* with *who* at the latter's base position. A later Move places *who*
before *do*. The function `sentence` checks the explicit Merge and Move choices
with `mg.derivations.realize`. The projected proof retains the order of the
children in that derivation and associates lexical occurrences with their
positions in the input.
[Proof projection in mg 0.2.0](https://quivers.dev/packages/?package=at%3A%2F%2Fdid%3Aplc%3Af5ikyd5ukm7tugfwrqb5mbpq%2Fdev.quivers.package.package%2Fmg&version=0.2.0&module=mg.derivations#qvr-doc-inspecting-a-proof)
[Input locations in grammar 0.2.0](https://quivers.dev/packages/?package=at%3A%2F%2Fdid%3Aplc%3Af5ikyd5ukm7tugfwrqb5mbpq%2Fdev.quivers.package.package%2Fgrammar&version=0.2.0&module=grammar.derivation#qvr-doc-assigning-input-locations)

Here is the projection function from `mg.derivations`. A tip starts with an
entry index and an unspecified location. The example assigns an input position
after projection.

<!-- compile: false, because the projection excerpt uses types and imports from mg.derivations -->
```qvr
export define project(proof : Tree) : V.Tree[ProofStep] !{} =
    case proof
        Leaf(index) =>
            return V.Tip(LexicalEntry(index), V.Unlocated)
        Join(spell, selector, selected) =>
            let head <- project(selector)
            let argument <- project(selected)
            return V.DerivationBranch(MergeStep(spell), D.Cons(head, D.Cons(argument, D.Nil)))
        Attract(which, spell, subtree) =>
            let child <- project(subtree)
            return V.DerivationBranch(MoveStep(which, spell), D.Cons(child, D.Nil))
```

### Recovering the parser steps

The traversal is fixed to the proof in Figure 1. For each node, its first
descendant in scan order determines when the parser visits it. If several nodes
share that first descendant, the parser visits the shallower one first. The
silent heads are scanned after *Gems* and before *love*, following Figure 1b.
Index is the visit to the lexical node's parent and Outdex is the visit to the
node itself. This gives the sequence below in input order.
[De Santo 2025, §2.2 and Figure 1](https://aclanthology.org/2025.cmcl-1.5/)

| Word | Index | Outdex | Tenure |
| --- | ---: | ---: | ---: |
| *who* | 8 | 9 | 1 |
| *do* | 3 | 10 | 7 |
| *the* | 11 | 12 | 1 |
| *Gems* | 11 | 13 | 2 |
| *love* | 8 | 16 | 8 |

## Try it

From the Quivers checkout, use Python 3.14 with the `quivers[layers]` extra.
Fetch the package dependencies and check the proof and its timing.

```sh
cd docs/examples/source/bayesian_semantics_case_study
qvr lock
qvr fetch
qvr test .
```

### Run the experiment

```sh
qvr experiment run bayesian_semantics_case_study/study.qvr:replay_reading_times --locked
```

The experiment uses `infer sample` for a reproducible forward execution with
observations. To check the Bayesian calculation at a fixed coefficient, run
the following from the repository root. We compare the QVR log joint with the
sum of the Normal prior and five observation log densities. A coefficient
of seven fits these constructed observations better than a coefficient of zero.

```python
import csv
import math
from pathlib import Path

from quivers.dsl import load
from quivers.qiec.program_runtime import run_program

source = Path("docs/examples/source/bayesian_semantics_case_study")
model = load(source / "bayesian_semantics_case_study.qvr")
replay = load(source / "bayesian_semantics_case_study/tenure.qvr")
predictor = replay.run("figure_one_tenure").value
tenure = tuple(float(value) for value in predictor)
assert tenure == (1.0, 7.0, 1.0, 2.0, 8.0)

with (source / "data/trials.csv").open() as handle:
    observed = tuple(float(row["reading_time_ms"]) for row in csv.DictReader(handle))


def normal_log_density(value, location, scale):
    standardized = (value - location) / scale
    return -0.5 * standardized**2 - math.log(scale * math.sqrt(2.0 * math.pi))


def log_joint(slope):
    scored = run_program(
        model.qiec,
        "reading_times",
        data={"tenure": tenure, "reading_time_ms": observed},
        sites={"slope": slope},
    )
    expected = normal_log_density(slope, 0.0, 10.0) + sum(
        normal_log_density(y, 400.0 + slope * x, 20.0)
        for x, y in zip(tenure, observed, strict=True)
    )
    assert math.isclose(scored.log_joint, expected, abs_tol=1e-8)
    return scored.log_joint


assert log_joint(7.0) > log_joint(0.0)
```

## See also

- [Capturing Online SRC/ORC Effort with Memory Measures from a Minimalist Parser](https://aclanthology.org/2025.cmcl-1.5/)
- [Data and analysis scripts for the study](https://osf.io/8amqp/)
- [Quivers experiment reference](../reference/qvr/experiments.md)
