# Tenure in Minimalist Parsing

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
five Tenure values for *Who do the Gems love?*, which the
[`mg.memory`](https://github.com/quivers-dev/mg/blob/main/mg/memory.qvr.md)
module computes from an MG derivation that a QVR test checks. We do not
reproduce the paper's empirical analysis. In its place, a regression of
five constructed reading times on Tenure shows how a QVR experiment
passes a measure computed from a proof to a probabilistic program. We
first define the measure and the regression, then describe how the four
modules compute them, and finally run the tests and check the program's
log joint against a direct calculation.

## QVR source

The manifest declares dependencies on the
[`grammars/grammar`](https://github.com/quivers-dev/grammars) and
[`grammars/mg`](https://github.com/quivers-dev/grammars) packages.

```toml
--8<-- "docs/examples/source/minimalist_parsing_tenure/qvr.toml"
```

The grammar module states the lexicon and the derivation and checks
that the derivation yields the sentence.

```qvr
--8<-- "docs/examples/source/minimalist_parsing_tenure/minimalist_parsing_tenure/grammar.qvr"
```

The Tenure module passes the lexicon and the derivation to `mg.memory`,
which locates each leaf in the input and annotates each node with the
two steps of the parse at which the parser conjectures and completes it.
The module then reads off the two steps for each word.

```qvr
--8<-- "docs/examples/source/minimalist_parsing_tenure/minimalist_parsing_tenure/tenure.qvr"
```

The root module states the regression, with the Tenure values as an
input.

```qvr
--8<-- "docs/examples/source/minimalist_parsing_tenure/minimalist_parsing_tenure.qvr"
```

The study module declares an experiment that supplies that input from
the derivation and the reading times from a table.

```qvr
--8<-- "docs/examples/source/minimalist_parsing_tenure/minimalist_parsing_tenure/study.qvr"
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

The Tenure module obtains these steps from
[`annotate`](https://github.com/quivers-dev/mg/blob/main/mg/memory.qvr.md#the-order-of-a-top-down-parse),
which computes the annotation by simulating the parser's priority queue
over the nodes of the proof, in the formulation of
[Graf, Monette & Zhang (2017, §2.3)](https://doi.org/10.15398/jlm.v5i1.157).
Let \(\rho(l)\) be the rank of a leaf \(l\) in the string that the proof
derives, where a silent head has a rank just as a pronounced word does,
and let the key of a node \(n\) be the least rank among the leaves that
it dominates.

\[
\kappa(n) = \min \{\, \rho(l) : l \text{ is a leaf and } n \text{ reflexively dominates } l \,\}
\]

The queue initially holds the root, whose Index is 1. At step
\(c = 1, 2, \ldots\), the parser removes the node with the least key
from the queue, assigns it the Outdex \(c + 1\), and adds its daughters
to the queue with the Index \(c + 1\). A leaf is completed by scanning
it, which also takes one step. With \(\mathrm{parent}(n)\) the node that
immediately dominates \(n\), the Index of every node other than the root
is thus the Outdex of its parent.

\[
\mathrm{Index}(n) = \mathrm{Outdex}(\mathrm{parent}(n))
\]

Of two sisters in the queue, the parser expands first the one that
dominates the leftmost leaf, which is the criterion by which Graf,
Monette & Zhang order sisters. This criterion derives the delay on *do*:
*do* and the constituent that contains *who* are conjectured together at
step 3, but *who* precedes *do* in the string, and so the parser
descends to *who* before it scans *do*.

The ranks are themselves computed from the proof.
[`ranks`](https://github.com/quivers-dev/mg/blob/main/mg/memory.qvr.md#reading-positions-off-indicator-spellings)
evaluates the proof once for each leaf, with that leaf spelled
distinctly from every other, and reads the position of the leaf off the
resulting string. The order in which the parser visits the nodes is thus
determined by the rules, the lexicon, and the proof alone.

Two limits on this annotation are of note. First, `mg.memory` does not
prove the simulation equivalent to the declarative definition that Graf,
Monette & Zhang give (their Definition 1), though it reproduces every
Index and Outdex of the derivation in their Figure 7. Second, the
annotation is read off a completed proof, and so it measures what a
parser that follows this derivation would hold, not what a parser holds
at a prefix of the string for which several derivations remain open.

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

The function `rules` fixes the order of Merge. A lexical head takes its
argument on the right and a derived head on the left. The function
`sentence` passes these rules, the lexicon, and the proof to `realize`,
which returns the pronounced string only if every step is licensed and
the result has the start category `c`. The first test expects *who do
the Gems love*.

### Recovering the parser steps

`token_visit` passes the same rules, the lexicon, the start
category, and the proof to two functions of `mg.memory`.
[`locate`](https://github.com/quivers-dev/mg/blob/main/mg/memory.qvr.md#locating-tips-in-the-input)
returns the proof as a tree of
[`grammar.derivation`](https://github.com/quivers-dev/grammar/blob/main/grammar/derivation.qvr.md)
in which each leaf carries its location in the derived string: a
pronounced entry is at the index of its token, and a silent head is at a
boundary between tokens. `annotate` returns one `Visit` for each node of
the proof, a record of the node's address, its proof step, its `index`,
and its `outdex`. Each function returns `D.None` for a proof that does
not converge at the start category, so a step is only reported for a
derivation that the rules license.

To find the visit for a word, `spoken_at` searches the located tree for
the leaf at a given token and returns its proof step, and `visit_of`
searches the list of visits for the visit with that step. This lookup
identifies a leaf by its step because the proof uses each lexical entry
once.

For a token, `figure_one_steps` returns the `index` and the `outdex` of
its visit as a pair, and it returns `D.None` for a position with no
token. `figure_one_tenure` applies
[`tenure`](https://github.com/quivers-dev/mg/blob/main/mg/memory.qvr.md#tenure-and-size)
to the visit for each of the five tokens and collects the differences
into a value of the family `TokenValues`. The second and third tests
expect the five pairs and the five Tenure values of the table above.

### Passing Tenure to the program

In `reading_times`, `tenure` is a data input and `reading_time_ms` an
observed variable, each with one value per `Word`. The experiment
`replay_reading_times` binds the first with `let tenure <-
figure_one_tenure()`, which runs the annotation, and reads the second
from `data/trials.csv`. The predictor of the regression is thus
computed from the checked proof each time the experiment runs.

## Try it

From the repository root, with Quivers and its `layers` extra installed,
fetch the two packages and run the three tests.

```sh
cd docs/examples/source/minimalist_parsing_tenure
qvr lock
qvr fetch
qvr test .
```

### Run the experiment

Run the experiment from the same directory.

```sh
qvr experiment run minimalist_parsing_tenure/study.qvr:replay_reading_times --locked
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

source = Path("docs/examples/source/minimalist_parsing_tenure")
model = load(source / "minimalist_parsing_tenure.qvr")
replay = load(source / "minimalist_parsing_tenure/tenure.qvr")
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

The annotation returns the Tenure values \((1, 7, 1, 2, 8)\). At each of
the two slopes, the log joint equals the Normal log density of the slope
under the prior plus the five log densities of the observations. A slope
of seven milliseconds per step has a higher log joint than a slope of
zero, since the constructed reading times lie within a few milliseconds
of \(400 + 7x_i\).

## Discussion

The Tenure values of De Santo's Figure 1 follow from a derivation that
the `grammars/mg` package checks and an annotation that the same package computes
from that derivation. Neither the positions of the words nor the order
in which the parser visits the nodes is stated for the sentence, since
`mg.memory` computes both from the proof, and so the same calls apply to
other proofs that converge under the rules, within the limits that the
module states for itself.

What remains specific to the example is its input: (i) the lexicon and
the proof of one sentence, the latter written out as a tree and not
found by a parser; and (ii) the lookup of a word's visit by its proof
step, which relies on each lexical entry being used once. Extending the
example to the relative clauses of the paper would require a lexicon and
a proof for each sentence, along with a lookup by address for a proof
that uses an entry more than once.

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
