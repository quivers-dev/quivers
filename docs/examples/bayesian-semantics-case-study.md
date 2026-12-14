# Bayesian Semantics Case Study

## Overview

A top-down parser for a
[Minimalist Grammar](https://en.wikipedia.org/wiki/Minimalist_grammar)
(MG) predicts the nodes of a derivation before it can confirm them
against the input, and a predicted node occupies memory until it is
confirmed. In *Who do the Gems love?*, for instance, the parser predicts
a position for *do* at its third step but cannot confirm it until its
tenth, after it has found the base position of *who*.
[De Santo (2025)](https://doi.org/10.18653/v1/2025.cmcl-1.5)
takes the length of this interval, termed
*Tenure*, as a word-by-word measure of memory load, and shows that it
improves the fit of regression models to self-paced reading times for
English subject and object relative clauses beyond what surprisal
provides.

We reproduce the worked example in §2.3 and Figure 1 of that paper: the
five Tenure values for *Who do the Gems love?*, computed from an MG
derivation that a QVR test checks. We do not reproduce the paper's
empirical analysis. In its place, a regression of five constructed
reading times on Tenure shows how a QVR experiment passes a measure
computed from a proof to a probabilistic program. We first define the
measure and the regression, then describe the four modules that compute
them, and finally run the tests and check the program's log joint
against a direct calculation.

## QVR source

The manifest declares dependencies on the
[`grammar`](https://github.com/quivers-dev/grammar) and
[`mg`](https://github.com/quivers-dev/mg) packages.

```toml
--8<-- "docs/examples/source/bayesian_semantics_case_study/qvr.toml"
```

The grammar module states the lexicon and the derivation, checks that
the derivation yields the sentence, and assigns each leaf of the
derivation a location in the input.

```qvr
--8<-- "docs/examples/source/bayesian_semantics_case_study/bayesian_semantics_case_study/grammar.qvr"
```

The Tenure module orders the nodes of the located derivation as the
parser visits them and reads off the two steps for each word.

```qvr
--8<-- "docs/examples/source/bayesian_semantics_case_study/bayesian_semantics_case_study/tenure.qvr"
```

The root module states the regression, with the Tenure values as an
input.

```qvr
--8<-- "docs/examples/source/bayesian_semantics_case_study/bayesian_semantics_case_study.qvr"
```

The study module declares an experiment that supplies that input from
the derivation and the reading times from a table.

```qvr
--8<-- "docs/examples/source/bayesian_semantics_case_study/bayesian_semantics_case_study/study.qvr"
```

## Understanding the model

### Tenure

The measure is defined over the derivation tree of a sentence, whose
leaves are lexical items and whose internal nodes are applications of
Merge and Move. De Santo assumes the top-down MG parser of
[Stabler (2013)](https://doi.org/10.1111/tops.12031)
with a perfect oracle, so that the parser builds exactly this tree. The
parser works downward from the root, and when it predicts a Move node,
it follows the path to the mover's base position before it resumes the
top-down traversal where it paused.

Following
[Kobele, Gerth & Hale (2013)](https://doi.org/10.1007/978-3-642-39998-5_3),
each node \(n\) is annotated with two steps of the
parse: \(\mathrm{Index}(n)\), at which the parser first conjectures
\(n\) and places it in memory, and \(\mathrm{Outdex}(n)\), at which it
completes \(n\) and removes it from memory. The Tenure of a node is the
difference between the two.

\[
\mathrm{Tenure}(n) = \mathrm{Outdex}(n) - \mathrm{Index}(n)
\]

Figure 1 of the paper gives the following values for the pronounced
lexical items of the example, in the order of the input.

| Word | Index | Outdex | Tenure |
| --- | ---: | ---: | ---: |
| *who* | 8 | 9 | 1 |
| *do* | 3 | 10 | 7 |
| *the* | 11 | 12 | 1 |
| *Gems* | 11 | 13 | 2 |
| *love* | 8 | 16 | 8 |

The Tenure module computes these steps from an ordering of the nodes.
Let \(s(n)\) be the earliest position in the scan order of any leaf that
\(n\) dominates, where the scan order is the order of the input with the
two silent heads placed immediately before *love*, as in the parse
actions of Figure 1b. Let \(d(n)\) be the depth of \(n\). The parser
visits the nodes in increasing order of the pair \((s(n), d(n))\), and
the root, which is conjectured at step 1, is visited at step 2. With
\(\mathrm{visit}(n)\) the step at which \(n\) is visited and
\(\mathrm{parent}(n)\) the node that immediately dominates \(n\), the
two annotations are as follows.

\[
\mathrm{Outdex}(n) = \mathrm{visit}(n)
\qquad
\mathrm{Index}(n) = \mathrm{visit}(\mathrm{parent}(n))
\]

This ordering recovers Figure 1 for the derivation at hand. We do not
claim that it implements Stabler's parser for an arbitrary derivation.

### A regression on Tenure

De Santo's analysis fits linear mixed-effects models to reading times
for 24 sets of relative clauses, with lexical controls, surprisal, and
Tenure at the current word and the two preceding words as predictors and
with random effects for participants and items. The program here is a
much smaller model of the same form. For word \(i\) with Tenure \(x_i\)
and reading time \(y_i\) in milliseconds,

\[
\beta \sim \operatorname{Normal}(0, 10)
\qquad
y_i \sim \operatorname{Normal}(400 + \beta x_i,\ 20),
\]

where the second argument of each Normal is a standard deviation. The
intercept and the residual scale are fixed, and the five values of
\(y_i\) are constructed for this example, not measured.

## Walkthrough

### Checking the proof

The lexicon has seven entries, each a pronunciation and a sequence of
features from
[`mg.chains`](https://github.com/quivers-dev/mg/blob/main/mg/chains.qvr.md):
the five words and two silent heads, a tense head and a light verb. The
entry for *who* is a determiner phrase that also bears a `wh` licensee,
and the entry for *do* selects a tense phrase and licenses that `wh`
feature. The proof is an explicit tree of
[`mg.derivations`](https://github.com/quivers-dev/mg/blob/main/mg/derivations.qvr.md):
a `Leaf` indexes the lexicon, a `Join` applies Merge to a selector and
the expression that it selects, and an `Attract` applies Move. The verb
merges with *who* in its base position, the tense head attracts the
subject, and the final `Attract` moves *who* to the front of the clause.

The function `sentence` passes the lexicon, the proof, and the
`standard()` rules to `realize`, which returns the pronounced string
only if every step of the proof is licensed and the result has the start
category `c`. The first test expects *who do the Gems love*.

To measure the proof, `located_proof` converts it to the tree type of
[`grammar.derivation`](https://github.com/quivers-dev/grammar/blob/main/grammar/derivation.qvr.md),
which is independent of any one grammar's proofs.
[`project`](https://github.com/quivers-dev/mg/blob/main/mg/derivations.qvr.md#inspecting-a-proof)
copies the shape of the proof, with the selector as the first child of
each Merge node, and leaves each leaf unlocated.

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

[`map_locations`](https://github.com/quivers-dev/grammar/blob/main/grammar/derivation.qvr.md#assigning-input-locations)
then applies `position` to each leaf. A pronounced entry receives the
index of its token, and the two silent heads receive the boundary before
*love*.

### Recovering the parser steps

`scan_order` implements the scan order: a pronounced leaf takes the
index of its token, except that the tense head, the light verb, and
*love* take positions 4, 5, and 6. `first_scan` computes \(s(n)\) by
recursion over a subtree. `events` lists every node with its own visit
key, its parent's key, and its location, and `visit_step` turns a key
into a step by counting the nodes whose keys precede it.

For a token, `token_steps` returns the step of the parent of its leaf as
the Index and the step of the leaf as the Outdex. `figure_one_tenure`
collects the five differences into a value of the family `TokenValues`.
The second and third tests expect the five pairs and the five Tenure
values of the table above.

### Passing Tenure to the program

In `reading_times`, `tenure` is a data input and `reading_time_ms` an
observed variable, each with one value per `Word`. The experiment
`replay_reading_times` binds the first with `let tenure <-
figure_one_tenure()`, which runs the traversal, and reads the second
from `data/trials.csv`. The predictor of the regression is thus
computed from the checked proof each time the experiment runs.

## Try it

From the repository root, with Quivers and its `layers` extra installed,
fetch the two packages and run the three tests.

```sh
cd docs/examples/source/bayesian_semantics_case_study
qvr lock
qvr fetch
qvr test .
```

### Run the experiment

Run the experiment from the same directory.

```sh
qvr experiment run bayesian_semantics_case_study/study.qvr:replay_reading_times --locked
```

The method `infer sample` runs the program once on the
[reference evaluator](../developer/qiec.md#reference-evaluator): it
draws the slope from its prior under the declared seed and scores the
five reading times at that draw. The flag `--locked` requires the table
to match the digest in `qvr.experiments.lock`. The
[experiment reference](../reference/qvr/experiments.md) describes the
methods that fit a posterior.

To check the log joint at a fixed slope, run the following from the
repository root. [`load`](../api/dsl/index.md#quivers.dsl.load) compiles
each module,
[`Program.run`](../api/program.md#quivers.program.Program.run) evaluates
`figure_one_tenure`, and
[`run_program`](../api/qiec/program_runtime.md#quivers.qiec.program_runtime.run_program)
replays `reading_times` with the slope fixed.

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

The traversal returns the Tenure values \((1, 7, 1, 2, 8)\). At each of
the two slopes, the log joint equals the Normal log density of the slope
under the prior plus the five log densities of the observations. A slope
of seven milliseconds per step has a higher log joint than a slope of
zero, since the constructed reading times lie within a few milliseconds
of \(400 + 7x_i\).

## Discussion

The Tenure values of De Santo's Figure 1 follow from a derivation that
the `mg` package checks and a traversal written against the tree type of
the `grammar` package. The traversal recurses over that tree type and
consults the MG labels only to order the two silent heads, though the
scan order and the token positions here are specific to this sentence.

The regression is a placeholder for the paper's empirical analysis. That
analysis uses the reading times of the Syntactic Ambiguity Processing
benchmark, surprisal from two language models, and random effects, none
of which the example includes, and the five reading times here were
constructed to increase with Tenure. The example thus says nothing about
whether Tenure predicts reading times.

## See also

- [De Santo (2025)](https://doi.org/10.18653/v1/2025.cmcl-1.5), with its
  [data and analysis scripts](https://osf.io/8amqp/)
- [Experiment reference](../reference/qvr/experiments.md)
