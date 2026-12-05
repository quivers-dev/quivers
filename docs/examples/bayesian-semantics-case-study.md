# Bayesian Semantics Case Study

## Overview

The reading-time model pools participant and item effects and sums over two
analyses shared by the trials for each item. A categorial parser contributes
the summed weight of the derivations of a sentence. An indexed family tracks
whether a measurement is observed, and a handler places the intercept on the
log-millisecond scale.

The package also declares a reconstruction loss for an autoencoder over
logical forms. That loss trains the encoder and decoder independently of the
reading-time likelihood.

## QVR source

The manifest names the package's root module.

```toml
--8<-- "docs/examples/source/bayesian_semantics_case_study/qvr.toml"
```

`bayesian_semantics_case_study.grammar` declares the categorial parser.

```qvr
--8<-- "docs/examples/source/bayesian_semantics_case_study/bayesian_semantics_case_study/grammar.qvr"
```

`bayesian_semantics_case_study.logical_forms` declares the logical forms as an [object language](../reference/qvr/object-languages.md) and defines the structural autoencoder.

```qvr
--8<-- "docs/examples/source/bayesian_semantics_case_study/bayesian_semantics_case_study/logical_forms.qvr"
```

`bayesian_semantics_case_study.measurement` declares the [indexed family](../reference/qvr/types-and-indexed-families.md) that separates observed from missing measurements.

```qvr
--8<-- "docs/examples/source/bayesian_semantics_case_study/bayesian_semantics_case_study/measurement.qvr"
```

`bayesian_semantics_case_study.scale` places the intercept on the measurement scale through an effect and its handler.

```qvr
--8<-- "docs/examples/source/bayesian_semantics_case_study/bayesian_semantics_case_study/scale.qvr"
```

The root module defines the reading-time program and an experiment that runs it on simulated trial data.

```qvr
--8<-- "docs/examples/source/bayesian_semantics_case_study/bayesian_semantics_case_study.qvr"
```

## Understanding the model

Read the response model one trial at a time. The trial belongs to one
participant and one item, so [two index lookups](../tutorials/qvr/09-indexed-data.md#5-transfer-the-pattern-to-statistical-data) select the corresponding
random effects. An item can have two analyses. All trials for that item
share its analysis, so their evidence is combined before [summing over the two possibilities](../tutorials/qvr/04-marginalize.md#hierarchical-mixtures-with-grouping). The parser contributes a different source of evidence,
the summed weight of the sentence's derivations.

The [structural encoder and decoder](../tutorials/qvr/12-structural-autoencoders.md#3-invoke-the-checked-loss) map logical forms to codes and back, under
the `reconstruct` loss. No entry of the response program calls them, so their
parameters receive no gradient from the reading-time likelihood.

### Statistical structure

For trial $n$ with participant $p[n]$ and item $i[n]$, the response model is

\[
\log y_n \sim \operatorname{Normal}(\mu_n, \sigma),
\qquad
\mu_n = \underbrace{6 + \tfrac{1}{2} a}_{\text{intercept}} +
        \tau_p u_{p[n]} +
        \tau_i v_{i[n]},
\]

with $a, u_p, v_i \sim \operatorname{Normal}(0, 1)$, so the intercept is
$\operatorname{Normal}(6, 0.5)$ on the log-millisecond scale, a prior centred
near $e^{6} \approx 403$ ms. The scales are half-Student-t:
$\tau_p, \tau_i \sim t^{+}_{3}(0, 0.5)$ and $\sigma \sim t^{+}_{4}(0, 0.25)$.
Participant and item effects are non-centered. Each item $i$ also has a
two-state latent analysis $z_i$ with its own simplex
$\pi_i \sim \operatorname{Dirichlet}(c, c)$, and each trial's ambiguity rating
$r_n \sim \operatorname{Normal}(\delta_{z_{i[n]}}, \sigma)$ with
$\delta_a \sim \operatorname{Normal}(0, 0.5)$. The program integrates $z_i$
out exactly, per item:

\[
\sum_i \log \sum_{a \in \{0, 1\}} \pi_{i,a}
\prod_{n : i[n] = i} \operatorname{Normal}(r_n; \delta_a, \sigma).
\]

The parser's inside log weight adds a sentence-level factor, and the
held-out reading time adds its contamination density at a predicted value.
Thus syntactic evidence and experimental variation are separate terms of one
joint score.

The module's data flow is:

```mermaid
flowchart LR
    W["sentence tokens"] --> P["categorial parser"]
    P --> Z["inside log weight"]
    Z --> J["joint score"]
    A0["standardized intercept"] --> L["scale handler"]
    L --> H["hierarchical predictor"]
    X["trial covariates"] --> H
    H --> Y["reading-time likelihood"]
    Y --> J
    A["item analysis"] --> M["exact grouped marginal"]
    M --> J
    H --> C["held-out contamination draw"]
    C --> J
    T["logical-form term"] --> E["encoder"]
    E --> D["decoder NLL"]
    class W,X,A,A0,T qv-input
    class P,H,M,E,Z,Y,L,C qv-checked
    class J,D qv-output
```

## Walkthrough

### Indexed missingness

The `Measurement` family makes observation status part of the type:

<!-- compile: qiec -->
```qvr
index Availability = Observed | Missing

family Measurement(s : Availability) : Type
    constructor Present : Real -> Measurement(Observed)
    constructor Absent : Measurement(Missing)

instance random : Random
instance score : Score

define contamination(location : Real, scale : Real) : Sampleable[Real] !{} =
    return Mixture(weights=[0.95, 0.05], components=[Normal(loc=location, scale=scale), StudentT(df=3.0, loc=location, scale=scale)])

define complete[s : Availability](measurement : Measurement(s), location : Real, scale : Real) : Real !{random, score} =
    let likelihood <- contamination(location, scale)
    case measurement motive (t : Availability) => Real
        Present(value) =>
            perform score.add(log_prob(likelihood, value))
            return value
        Absent =>
            let value <- perform random.sample(site("held_out_reading_time"), likelihood)
            return value
```

The observed branch scores a provided value. The missing branch draws a
predictive value under the parameters provided to it. Posterior prediction
requires those parameters to come from a posterior. `contamination` uses the
measure algebra to mix a 95% Normal component with a 5% Student-t component
on three degrees of freedom, with density

\[
0.95\,\operatorname{Normal}(y; \mu, \sigma) +
0.05\,t_{3}(y; \mu, \sigma),
\]

without introducing a sampled mixture label. A caller cannot construct
`Present` at the `Missing` index or reach the wrong branch through a runtime
flag. The type of `Absent()` fixes the `Missing` index in
`complete(Absent(), intercept, residual_scale)`. The component measures fix the
sample type at `Real`, so the held-out site draws from the mixture at the
model's intercept and residual scale.

### Authored scale handler

The program samples its intercept on a standardized scale and asks a handler
to place it on the measurement scale:

<!-- compile: qiec -->
```qvr
effect Scale
    locate : Real -> Real

instance scale : Scale

handler log_milliseconds for Scale : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    locate(z : Real) resumes 1 =>
        resume(6.0 + 0.5 * z)

define locate_intercept(z : Real) : Real !{} =
    handle scale with log_milliseconds in
        let located <- perform scale.locate(z)
        return located
```

Because the program draws `intercept_raw` from a unit Normal and passes it
through `locate_intercept`, the handler fixes the intercept's prior:
$6 + 0.5\,a$ with $a \sim \operatorname{Normal}(0, 1)$ is
$\operatorname{Normal}(6, 0.5)$. This is the non-centered form of that prior,
and the handler is where the measurement scale lives. A study that records
reading times in seconds would swap in a handler resuming with
$-0.91 + 0.5\,z$ (since $\log 0.403 \approx -0.91$) and leave the model text alone.
`locate_intercept` is pure after handling, though its trace still records the
request, the clause, and the resumption.

### Parser and structural heads

The parser is a deduction over the categories of the standard library's [`std.grammar.ccg`](../reference/stdlib/grammar/ccg.qvr.md), in which the result comes first: `Fwd(X, Y)` is $X/Y$ and `Bwd(X, Y)` is $X\backslash Y$, which takes its $Y$ argument on the left and returns $X$ [@steedman2000syntactic]. It takes three rules from the library,

- `forward_application`: $X/Y,\ Y \vdash X$;
- `backward_application`: $Y,\ X\backslash Y \vdash X$;
- `forward_harmonic_1_Fwd`: $X/Y,\ Y/Z \vdash X/Z$, harmonic forward composition of degree one,

by extending `C.HarmonicComposition[n <= 1, e == Fwd]`. All three preserve word order, so the grammar is order-sensitive: no rule lets a functor take its argument on the side its slash does not name. The [category sets](../reference/qvr/lexical-entries.md#category-sets) `Atom` and `Depth1` name the three atoms $\{N, NP, S\}$ and the 21 categories of depth at most one, the atoms and every $A/B$ and $A\backslash B$ of two atoms, and each word is a [polymorphic entry](../reference/qvr/lexical-entries.md#polymorphic-entries) over `Depth1`: one entry per category, all reading the word's one learned weight. At zero weights every derivation counts once, so the inside weight of a sentence is the log of its number of `S`-rooted derivations: 6 for two tokens, 45 for three, 378 for four. The checked search entry sums those derivations under a `Weight[LogWeight]` handler by explicit enumeration, so its cost grows with that count. The Try-it uses a two-token sentence for that reason.

The structural head lowers `Enc`, `Dec`, and `Dec__nll` to typed `Compute`
requests, with `reconstruct` as their composed loss. These entries use
different runtime capabilities. The core provider can run the authored
handler and the parser search. The structural loss also needs the compiled
PyTorch attachments. A transpiler must preserve the capability of every entry
the selected program can reach.

### Grouped exact marginalization

The response model gives each item its own probability over two analyses:

<!-- compile: false, because it repeats the response model of bayesian_semantics_case_study.qvr, included in full above, whose program binds concentration, analysis_shift, residual_scale and item_idx -->
```qvr
let analysis_prob : Item <- sample Dirichlet(concentration=concentration) [over=Analysis, iid_over=Item]

marginalize analysis : Analysis <- Categorical(probs=analysis_prob) [over=Item, reduction=logsumexp]
    observe ambiguity_rating : Trial <- Normal(loc=analysis_shift[analysis], scale=residual_scale) [via=item_idx]
```

`item_idx` maps trials to items. The runtime first sums trial log likelihoods
within each item-analysis cell, then reduces over the analysis atoms with
`logsumexp`, which is the per-item sum in the display above. This differs
from marginalizing every trial independently: the item shares one latent
analysis across its trials. The Try-it measures that difference.

## Try it

### Run the experiment

For each of two Dirichlet concentrations, `replay_reading_times` draws the
parameters from their priors and evaluates the joint score on the same 640
simulated trials. The CSV stores times in milliseconds. `TrialIndices` and
`TrialValues` both require 640 entries and distinguish integer indices from
real measurements.

The experiment projects the index and rating columns with `let =` and binds
the log-transformed times with `let <-`. The second sweep point reuses that
transformation because both points read the same pinned file.

```sh
cd docs/examples/source/bayesian_semantics_case_study
qvr experiment run bayesian_semantics_case_study.qvr:replay_reading_times --locked
```

Run `qvr experiment lock bayesian_semantics_case_study.qvr:replay_reading_times --update`
after changing the CSV. The run record stores the input pin and identifies each
reused binding. [Experiment reference](../reference/qvr/experiments.md)

### Inspect the checked entries

Compile the package, inspect its entries, and run the authored handler. An entry a module of the package declares is named by its module path and its name, `bayesian_semantics_case_study.scale:locate_intercept`; the root module's own entries keep their bare names:

```python
from quivers.dsl import load

model = load("docs/examples/source/bayesian_semantics_case_study/bayesian_semantics_case_study.qvr")
entries = {entry.name: entry for entry in model.entry_points()}

assert entries["bayesian_semantics_case_study.grammar:SemanticParser.run"].kind == "computation"
assert entries["bayesian_semantics_case_study.logical_forms:reconstruct"].kind == "computation"
assert entries["reading_times"].kind == "program"
assert entries["complete"].statics == ("s",)
assert entries["contamination"].result == "Sampleable[Real]"

run = model.run("bayesian_semantics_case_study.scale:locate_intercept", 2.0)
assert run.value == 7.0
assert run.result.runtime == "core+structural"
print(run.value, len(run.result.trace), "trace events")
```

The runtime label includes `structural` because the compiled module owns the
encoder and decoder attachments, even though this entry does not call them.

### The parser against an independent count

At zero weights the parser's inside weight is the log number of derivations.
A short CKY count over the same 21-category inventory and the same three
rules, written without reference to the compiler, gives that number:

```python
import math
from quivers.qiec.program_runtime import run_deduction

atoms = ["N", "NP", "S"]
categories = atoms + [(slash, a, b) for slash in "/\\" for a in atoms for b in atoms]


def combine(left, right):
    """Categories that forward and backward application and forward
    harmonic composition build from a pair."""
    out = []
    if isinstance(left, tuple) and left[0] == "/" and left[2] == right:
        out.append(left[1])
    if isinstance(right, tuple) and right[0] == "\\" and right[2] == left:
        out.append(right[1])
    if (isinstance(left, tuple) and isinstance(right, tuple)
            and left[0] == right[0] == "/" and left[2] == right[1]):
        out.append(("/", left[1], right[2]))
    return out


def count_s_derivations(n):
    chart = {(i, i + 1): {c: 1 for c in categories} for i in range(n)}
    for width in range(2, n + 1):
        for i in range(n - width + 1):
            cell = {}
            for k in range(i + 1, i + width):
                for a, x in chart[(i, k)].items():
                    for b, y in chart[(k, i + width)].items():
                        for c in combine(a, b):
                            cell[c] = cell.get(c, 0) + x * y
            chart[(i, i + width)] = cell
    return chart[(0, n)].get("S", 0)


assert [count_s_derivations(n) for n in (2, 3, 4)] == [6, 45, 378]
sentence = ("linguist", "predicts")
parser = "bayesian_semantics_case_study.grammar:SemanticParser"
parser_weight = run_deduction(model.qiec, parser, tokens=sentence).weight
assert abs(parser_weight - math.log(count_s_derivations(2))) < 1e-12
print("inside log weight:", parser_weight)
```

### The reading-time joint against a hand-written density

Replaying every latent at known values and scoring the program on the
[reference machine](../developer/qiec.md#reference-evaluator) with
[`run_program`](../api/qiec/program_runtime.md#quivers.qiec.program_runtime.run_program)
must give the density written out above, term by term, with
`torch.distributions`. The CSV contains trials simulated at these values.

```python
import csv
from pathlib import Path

import torch
from torch.distributions import Dirichlet, Normal, StudentT
from quivers.qiec.program_runtime import run_program

torch.manual_seed(1)
torch.set_default_dtype(torch.float64)
P, I, T = 40, 64, 640
trial_file = Path("docs/examples/source/bayesian_semantics_case_study/data/trials.csv")
with trial_file.open() as trials:
    rows = list(csv.DictReader(trials))
assert len(rows) == T
participant_idx = torch.tensor([int(row["participant_idx"]) for row in rows])
item_idx = torch.tensor([int(row["item_idx"]) for row in rows])
log_rt = torch.tensor([float(row["reading_time_ms"]) for row in rows]).log()
rating = torch.tensor([float(row["ambiguity_rating"]) for row in rows])
concentration = 2.0
truth = {
    "participant_scale": 0.3, "item_scale": 0.2, "residual_scale": 0.4,
    "participant_raw": torch.randn(P), "item_raw": torch.randn(I),
    "analysis_shift": torch.tensor([-0.5, 0.7]),
    "analysis_prob": Dirichlet(torch.full((2,), concentration)).sample((I,)),
    "intercept_raw": 0.3,
}
intercept = 6.0 + 0.5 * truth["intercept_raw"]
mean_log_rt = (intercept
               + truth["participant_scale"] * truth["participant_raw"][participant_idx]
               + truth["item_scale"] * truth["item_raw"][item_idx])
held_out = 6.4


def host(value):
    """A tensor as the nested tuples the reference machine reads."""
    value = value.tolist() if torch.is_tensor(value) else value
    return tuple(host(v) for v in value) if isinstance(value, list) else value


replayed = {name: host(value) for name, value in truth.items()}
replayed["held_out_reading_time"] = held_out
scored = run_program(
    model.qiec,
    "reading_times",
    data={
        "concentration": concentration,
        "sentence": sentence,
        "participant_idx": host(participant_idx),
        "item_idx": host(item_idx),
        "log_rt": host(log_rt),
        "ambiguity_rating": host(rating),
    },
    sites=replayed,
)


def half_student_t(df, scale, x):
    return math.log(2.0) + float(StudentT(df, 0.0, scale).log_prob(torch.tensor(x)))


sigma = truth["residual_scale"]
per_item = torch.stack([
    torch.zeros(I).index_add(0, item_idx, Normal(truth["analysis_shift"][a], sigma).log_prob(rating))
    for a in range(2)
], dim=1)
grouped = torch.logsumexp(per_item + truth["analysis_prob"].log(), dim=1).sum()
y = torch.tensor(held_out)
contamination = torch.logsumexp(torch.stack([
    math.log(0.95) + Normal(intercept, sigma).log_prob(y),
    math.log(0.05) + StudentT(3.0, intercept, sigma).log_prob(y),
]), dim=0)
hand = (
    parser_weight
    + half_student_t(3.0, 0.5, truth["participant_scale"])
    + half_student_t(3.0, 0.5, truth["item_scale"])
    + half_student_t(4.0, 0.25, sigma)
    + float(Normal(0.0, 1.0).log_prob(truth["participant_raw"]).sum())
    + float(Normal(0.0, 1.0).log_prob(truth["item_raw"]).sum())
    + float(Normal(0.0, 0.5).log_prob(truth["analysis_shift"]).sum())
    + float(Dirichlet(torch.full((2,), concentration)).log_prob(truth["analysis_prob"]).sum())
    + float(Normal(0.0, 1.0).log_prob(torch.tensor(truth["intercept_raw"])))
    + float(Normal(mean_log_rt, sigma).log_prob(log_rt).sum())
    + float(grouped)
    + float(contamination)
)
print(f"reference machine: {scored.log_joint:.6f}   hand-written: {hand:.6f}")
assert abs(scored.log_joint - hand) < 1e-9

# Marginalizing each trial on its own scores a different quantity.
ungrouped = torch.logsumexp(torch.stack([
    Normal(truth["analysis_shift"][a], sigma).log_prob(rating)
    + truth["analysis_prob"][item_idx, a].log()
    for a in range(2)
], dim=1), dim=1).sum()
print(f"grouped minus per-trial marginal: {float(grouped - ungrouped):.2f} nats")
assert abs(float(grouped - ungrouped)) > 1.0
```

The total log densities agree to round-off at this draw. The calculation includes the parser weight, half-Student-t scales, non-centered effects, handler-transformed intercept, grouped analysis marginal, and contamination density. Treating each trial’s analysis as its own latent changes the score by hundreds of nats on these data, distinguishing it from the shared item analysis.

Check target boundaries before choosing a backend:

```bash
qvr check docs/examples/source/bayesian_semantics_case_study/bayesian_semantics_case_study.qvr
qvr check --target pyro docs/examples/source/bayesian_semantics_case_study/bayesian_semantics_case_study.qvr
qvr run docs/examples/source/bayesian_semantics_case_study/bayesian_semantics_case_study.qvr --list
```

The target check reports the search and neural-attachment requirements it
cannot preserve. The module keeps
a complete graph while each deployment selects only a supported entry and
provider set.

## What to vary

First, replace `log_milliseconds` with a handler resuming with
`-0.91 + 0.5 * z` and confirm that the prior moves to the seconds scale while
the model text is unchanged. Second, replace the item-level `logsumexp` with
`mean` and state the different estimand. Third, add a product group over item
and experimental list. The corresponding `via=[item_idx, list_idx]` should
make the shared latent explicit. Finally, connect the autoencoder to the
response model, for instance by predicting each item's analysis probabilities
from the code of its logical form, and check which encoder parameters then
receive gradients from the reading-time likelihood.

## See also

- [QVR language reference](../reference/qvr/index.md)
- [Parsing as an effectful computation](../tutorials/qvr/11-parsing-and-search.md)
- [Structural autoencoders](../tutorials/qvr/12-structural-autoencoders.md)
- [Mixtures and discrete latents](../tutorials/qvr/04-marginalize.md)
- [Transpilation support](../transpile-support.md)
