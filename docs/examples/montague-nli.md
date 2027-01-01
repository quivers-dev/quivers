# Montague NLI

## Overview

Whether a sentence remains true when one of its words is replaced by a
more general or a more specific word depends on where that word occurs.
[MacCartney & Manning (2007, §2)](https://doi.org/10.3115/1654536.1654575)
illustrate this dependence with *every*, which
is downward monotone in its first argument and upward monotone in its
second: *Every fish swims* entails *Every shark swims*, which in turn
entails *Every shark moves*, and neither entailment holds in reverse.
Their NatLog system predicts such entailments without constructing
logical forms. It marks the monotonicity of each span of the premise,
classifies the entailment relation across each edit that turns the
premise into the hypothesis, and composes those relations.

We reproduce the monotonicity pattern for *every* by a different route,
and so we do not reproduce NatLog itself. A grammar in the style of
[Montague (1973)](https://doi.org/10.1007/978-94-010-2506-5_10)
maps each sentence to a logical form, and
a prover derives each entailment by a
[syllogism](https://en.wikipedia.org/wiki/Syllogism) from that logical
form and an explicit premise that states the lexical inclusion. We first
show that both monotonicity properties are instances of one syllogistic
rule, then describe the grammar and the prover, and finally check the
entailments in both directions and fit the weights of the two
deductions.

## QVR source

The manifest declares the dependency on the
[`grammars/ccg`](https://github.com/quivers-dev/grammars) package.

```toml
--8<-- "docs/examples/source/montague_nli/qvr.toml"
```

One module declares the constructors of logical forms, the grammar
`Montague`, the prover `Prover`, and a program that scores a sentence.

```qvr
--8<-- "docs/examples/source/montague_nli/montague_nli.qvr"
```

Both deductions extend `LogicalForm`, and so they share the constructors
`App`, `Lam`, `Var`, `Every`, and `Some`. `LogicalForm` in turn extends
the
[`Binding` signature of `ccg.semantics`](https://github.com/quivers-dev/ccg/blob/main/ccg/semantics.qvr.md#extending-the-chart),
which adds the declaration of `Lam` as a binder to the atoms of a chart
item that pairs a category with a meaning.

<!-- compile: false, because this signature extends two signatures imported by ccg.semantics -->
```qvr
export deduction signature Binding
    extends Semantic, G.Binding
```

## Understanding the model

Write \(\semb{P}\) for the set of individuals of which a predicate \(P\)
holds. Following the relational view of determiners in
[Barwise & Cooper (1981)](https://doi.org/10.1007/BF00350139),
the three constructors that a claim can bear
have the following truth conditions.

\[
\begin{aligned}
\mathtt{Every}(P, Q) &\iff \semb{P} \subseteq \semb{Q} \\
\mathtt{Some}(P, Q) &\iff \semb{P} \cap \semb{Q} \neq \emptyset \\
\mathtt{Nonempty}(P) &\iff \semb{P} \neq \emptyset
\end{aligned}
\]

The prover has three rules, each of which is valid under these truth
conditions.

\[
\frac{\mathtt{Every}(P, Q) \quad \mathtt{Every}(Q, R)}{\mathtt{Every}(P, R)}\ \text{Barbara}
\qquad
\frac{\mathtt{Some}(P, Q) \quad \mathtt{Every}(Q, R)}{\mathtt{Some}(P, R)}\ \text{Darii}
\qquad
\frac{\mathtt{Every}(P, Q) \quad \mathtt{Nonempty}(P)}{\mathtt{Some}(P, Q)}\ \text{subalternation}
\]

Barbara is the transitivity of inclusion, and the two monotonicity
properties of *every* are the two ways of supplying a lexical inclusion
as one of its premises. With the inclusion of sharks in fish as the
first premise, Barbara narrows the restrictor. With the inclusion of
swimmers in movers as the second premise, it widens the scope.

\[
\frac{\mathtt{Every}(\mathit{shark}, \mathit{fish}) \quad \mathtt{Every}(\mathit{fish}, \mathit{swim})}{\mathtt{Every}(\mathit{shark}, \mathit{swim})}
\qquad
\frac{\mathtt{Every}(\mathit{shark}, \mathit{swim}) \quad \mathtt{Every}(\mathit{swim}, \mathit{move})}{\mathtt{Every}(\mathit{shark}, \mathit{move})}
\]

Neither entailment holds in reverse. If some fish is neither a shark nor
a swimmer, then every shark can be a fish and swim while not every fish
swims. And if some shark moves without swimming, then every swimmer and
every shark can move while not every shark swims. The prover derives
neither conclusion, since no rule has premises that match.

Subalternation, i.e. the inference from *every* to *some* in the
[square of opposition](https://en.wikipedia.org/wiki/Square_of_opposition),
is not valid on its own under these truth conditions, since
\(\mathtt{Every}(P, Q)\) is true when \(\semb{P}\) is empty. The third
rule thus requires \(\mathtt{Nonempty}(P)\) as an explicit premise.

Both deductions are weighted in the
[log semiring](../semantics/algebras.md). The log weight of a derivation
is the sum of the log weights of the axioms and rules that it uses, and
the log weight of an item is the log of the sum of the exponentiated
weights of its derivations.

## Walkthrough

### The grammar

An item `span(I, J, X, F)` records a constituent of category `X` and
logical form `F` over the tokens in `[I, J)`. Common nouns and
intransitive verbs denote one-place predicates, written as abstractions
such as `Lam(x, App(dog_p, Var(x)))`. A determiner has category
`Fwd(QNP, N)` and a constant for its meaning, so the forward application
rule of `ccg.semantics` combines *every* with a noun whose meaning is
`P` into an item of category `QNP` with meaning `App(every_q, P)`.

The rules `every_s` and `some_s` match the determiner's constant inside
that meaning and conclude `Every(P, Q)` or `Some(P, Q)`, where `Q` is
the meaning of the verb phrase. The rules `art_n` and `cop_nom` pass the
predicate of a noun through the article and the copula unchanged. *Every
shark is a fish* thus has the logical form `Every(P, Q)` with `Q` the
predicate of *fish*, which is also the restrictor of *Every fish swims*.
In the same way, *swimmer* and *swims* share the constant `swim_p`, so
*Every swimmer moves* states the second lexical inclusion.

### Why the sentence LF is built in normal form

In a Montague-style grammar, a determiner denotes a function of two
predicates, such as \(\lambda P.\,\lambda Q.\,\forall x.\,P(x) \to
Q(x)\) for *every*. Applying such a meaning by the application rules
would leave a chart item whose meaning has the form
`App(App(Lam(...), P), Q)`. The chart does not reduce such a term: a rule's conclusion is the
conclusion pattern with the matched terms substituted, as in
[`instantiate`](../api/stochastic/agenda.md#quivers.stochastic.agenda.instantiate).
The prover's rules, though, match `Every` and `Some` as the outermost
constructors of a claim. The [quantifier scope example](quantifier-scope.md)
resolves this mismatch by quoting a chart item and normalizing its
meaning in a separate computation. Here the sentence rules construct the
normal form directly, so the prover can take the grammar's items as its
axioms.

Matching `Q` across two premises of Barbara requires the two occurrences
to be equal as terms. Since `Lam` is a binder, the chart renames each
bound variable to its level, as the `canonical` field of
[`InferenceRule`](../api/stochastic/agenda.md#quivers.stochastic.agenda.InferenceRule)
describes. Terms that differ only in the names of their bound variables
are thus one term, and the predicate that *fish* contributes is the same
in every sentence that contains it.

### The prover

`Prover` has no lexicon. Its rule `parsed_claim` turns a sentence item
`span(I, J, S, F)` into `Claim(F)`, and the caller supplies those
sentence items, with their weights, as axioms. An existence premise
enters directly as the axiom `Claim(Nonempty(P))`. The rules `barbara`,
`darii`, and `ex_import` are the three rules above, each with a
learnable weight.

### The chart’s log weight

The program `fit_grammar` parses a sentence with `Montague` and adds the
chart's
[`goal_weight`](../api/stochastic/agenda.md#quivers.stochastic.agenda.ChartView.goal_weight)
to the log joint. That weight is the log of the summed weights of the
derivations of a sentence over the full span.

## Try it

Run `qvr lock` and `qvr fetch` in `docs/examples/source/montague_nli` to
fetch the `grammars/ccg` dependency, then run the Python blocks from the
repository root.

### MAP fit on the grammar

[`adam_fit_deduction`](../api/stochastic/deduction/fit.md#quivers.stochastic.deduction.fit.adam_fit_deduction)
maximizes the summed goal weights of a six-sentence corpus under a
Normal prior on each log weight. The block then prints the logical form
of each sentence.

```python
import torch
from quivers.dsl import load
from quivers.stochastic.deduction import adam_fit_deduction

torch.manual_seed(0)
prog = load("docs/examples/source/montague_nli/montague_nli.qvr")
grammar = prog.deductions["Montague"]
prover = prog.deductions["Prover"]

corpus = [
    ["every", "dog", "barks"],
    ["some", "dog", "barks"],
    ["every", "cat", "walks"],
    ["every", "dog", "is", "an", "animal"],
    ["some", "dog", "is", "an", "animal"],
    ["every", "animal", "barks"],
]

# Touch every sentence once so the deduction's lazily allocated
# lexicon- and rule-weight ParameterDicts materialise every weight,
# one per binding of a rule's category variables, the fit will see.
for sentence in corpus:
    grammar(sentence).goal_weight()

history = adam_fit_deduction(
    grammar, corpus, steps=200, lr=5e-2, prior_scale=1.0,
)
print(f"loss: {history[0]:.2f} -> {history[-1]:.2f}")


def sentence_item(sentence):
    """Return the sentence's one full-span chart item and its weight."""
    ((item, weight),) = grammar(sentence).goal_items
    return item, weight


for sentence in corpus:
    item, _ = sentence_item(sentence)
    print(f"LF({' '.join(sentence)}) = {item[4]}")
```

Each sentence has one full-span item, whose logical form has `Every` or
`Some` as its outermost constructor. The loss falls from \(0.00\) to
\(-44.00\). Since a goal weight is not normalized over sentences, this
objective rewards larger weights on every entry and rule that the corpus
uses, and only the prior bounds them.

### Entailment via the prover

The helper `entailment_score` parses the premises and the hypothesis,
passes the premises' goal items and weights to the prover as
`extra_axioms`, and reads the log weight of the hypothesis claim with
[`try_weight`](../api/stochastic/agenda.md#quivers.stochastic.agenda.ChartView.try_weight),
which is \(-\infty\) when the prover derives no such claim. It also
returns the log of the summed weights of all claims in the prover's
chart.

The block first checks the two monotonicity entailments in both
directions, and subalternation with no existence premise, with a witness
for *cat*, and with a witness for *dog*. It then fits the weights of
both deductions on four labeled problems, maximizing the share of the
total claim weight that falls on each entailed hypothesis.

```python
def noun_pred(noun):
    """The one-place predicate a common noun denotes."""
    chart = grammar([noun])
    target = ("span", 0, 1, ("atom", "N"))
    for item, _ in chart.chart.items():
        if isinstance(item, tuple) and item[:4] == target:
            return item[4]
    raise ValueError(f"{noun!r} is not a common noun in the lexicon")


# (premises, nouns-asserted-non-empty, hypothesis, label)
nli = [
    # Barbara. Valid with no existence assumption.
    ([["every", "dog", "is", "an", "animal"], ["every", "animal", "barks"]],
     [], ["every", "dog", "barks"], 1),
    # Darii. The existential premise carries its own witness.
    ([["some", "dog", "is", "an", "animal"], ["every", "animal", "barks"]],
     [], ["some", "dog", "barks"], 1),
    # Subalternation. Valid ONLY given the existence premise, which
    # is why "dog" is listed as non-empty here and nowhere else.
    ([["every", "dog", "barks"]], ["dog"], ["some", "dog", "barks"], 1),
    # Not entailed: nothing in the premises is about cats.
    ([["every", "dog", "is", "an", "animal"], ["every", "animal", "barks"]],
     [], ["every", "cat", "walks"], 0),
]


def entailment_score(premises, nonempty_nouns, hypothesis):
    """Score Claim(hypothesis_lf) against the prover's chart.

    Returns the log-weight at the hypothesis claim together with the
    log-normalizer over every claim in the prover's closure (premises,
    existence premises, and derived claims alike). Their difference is
    the log-probability that a draw from the closure, with probability
    proportional to weight, is the hypothesis. The log-weight is the
    LogProb semiring's zero (-inf) when the prover derives no such
    claim."""
    axioms = [sentence_item(premise) for premise in premises]
    for noun in nonempty_nouns:
        axioms.append((("Claim", ("Nonempty", noun_pred(noun))), torch.zeros(())))
    h_item, _ = sentence_item(hypothesis)
    chart = prover([], extra_axioms=axioms)
    claims = torch.stack(
        [w for item, w in chart.chart.items() if item[0] == "Claim"]
    )
    return chart.try_weight(("Claim", h_item[4])), torch.logsumexp(claims, dim=0)


# Narrow the restrictor, then widen the scope, using explicit inclusions.
monotonicity = [
    ("every shark is a fish", "every fish swims", "every shark swims"),
    ("every swimmer moves", "every shark swims", "every shark moves"),
]
for inclusion, premise, conclusion in monotonicity:
    forward, _ = entailment_score(
        [inclusion.split(), premise.split()], [], conclusion.split()
    )
    reverse, _ = entailment_score(
        [inclusion.split(), conclusion.split()], [], premise.split()
    )
    assert torch.isfinite(forward), (premise, conclusion)
    assert torch.isneginf(reverse), (conclusion, premise)

# Only a witness for the restrictor licenses subalternation.
for witnesses in ([], ["cat"], ["dog"]):
    score, _ = entailment_score(
        [["every", "dog", "barks"]], witnesses, ["some", "dog", "barks"]
    )
    if witnesses == ["dog"]:
        assert torch.isfinite(score)
    else:
        assert torch.isneginf(score)


# Touch every prover chart once so its rule-weight ParameterDicts
# allocate every category-binding weight before the optimizer reads them.
for premises, nonempty, hypothesis, label in nli:
    entailment_score(premises, nonempty, hypothesis)

params = list(grammar.parameters()) + list(prover.parameters())
optim = torch.optim.Adam(params, lr=5e-2)

history, grad_at_start = [], []
for step in range(150):
    optim.zero_grad()
    loss = torch.zeros(())
    for premises, nonempty, hypothesis, label in nli:
        score, log_norm = entailment_score(premises, nonempty, hypothesis)
        if label == 1:
            assert torch.isfinite(score), (
                f"{' '.join(hypothesis)!r} is labelled entailed but the "
                f"prover cannot derive it"
            )
            loss = loss - (score - log_norm)
        else:
            # Every prover rule is valid, so a claim the prover derives
            # is entailed. The converse check is that this pair, which
            # is not entailed, has no derivation. Its share of the
            # closure is then exactly zero for every parameter value,
            # so it contributes no loss and no gradient.
            assert torch.isneginf(score), (
                f"{' '.join(hypothesis)!r} is labelled not entailed but the "
                f"prover derived it"
            )
    loss.backward()
    if step == 0:
        grad_at_start = [
            p for p in params if p.grad is not None and float(p.grad.abs().max()) > 0
        ]
    history.append(float(loss.detach()))
    optim.step()

print(f"NLI loss: {history[0]:.3f} -> {history[-1]:.3f}")
assert torch.isfinite(loss), "loss must be finite"
assert history[-1] < history[0], "the fit must reduce the NLI loss"

# Gradients are read at the first step, before the fit drives them
# toward zero by converging.
print(f"parameters with a non-zero gradient: {len(grad_at_start)} / {len(params)}")
assert grad_at_start, "no parameter received a gradient"

for premises, nonempty, hypothesis, label in nli:
    score, log_norm = entailment_score(premises, nonempty, hypothesis)
    share = float(torch.exp(score - log_norm).detach())
    print(f"share of closure on {' '.join(hypothesis)!r} = {share:.3f}  (label {label})")
```

The prover derives *Every shark swims* and *Every shark moves* from
their premises and derives neither reverse conclusion. It derives *Some
dog barks* from *Every dog barks* only when the existence premise
concerns dogs.

In the fit, the loss falls from \(0.693\) to \(0.029\), and 19 of the 42
parameters have a nonzero gradient at the first step. Those parameters
include lexical weights of the grammar, since a claim inherits the
weight of the sentence item that it was parsed from. After the fit, the
share of the claim weight on the three entailed hypotheses is \(1.000\),
\(1.000\), and \(0.972\). The hypothesis *Every cat walks* has no
derivation from premises about dogs, so its share is zero at every value
of the parameters.

### NUTS posterior

[`nuts_program_from_deduction`](../api/stochastic/deduction.md#quivers.stochastic.deduction.nuts_program_from_deduction)
builds a model with a [`Normal`](../api/continuous/families.md)
[sample site](../guides/inference-foundations.md#trace-and-sample-sites)
for each learnable log weight of the grammar and a `score` step that
adds the corpus score \(\sum_n \log Z(s_n; \mathbf{w})\), where \(Z(s;
\mathbf{w})\) is the exponentiated goal weight of sentence \(s\). The
target density is thus proportional to the prior times \(\prod_n Z(s_n;
\mathbf{w})\). This target is not the posterior of a normalized
generative model, which would also divide each \(Z(s_n; \mathbf{w})\) by
a normalizer that depends on \(\mathbf{w}\).
[`NUTSKernel`](../api/inference/mcmc.md#quivers.inference.mcmc.NUTSKernel)
and [`MCMC`](../api/inference/mcmc.md#quivers.inference.mcmc.MCMC)
sample from it.

```python
from quivers.inference import MCMC, NUTSKernel
from quivers.stochastic.deduction import nuts_program_from_deduction

torch.manual_seed(0)
model, x, observations = nuts_program_from_deduction(
    grammar, corpus, prior_scale=1.0,
)

kernel = NUTSKernel(step_size=0.05, max_tree_depth=4, target_accept=0.8)
mc = MCMC(kernel, num_warmup=30, num_samples=30, num_chains=2)
result = mc.run(model, x, observations)

print("acceptance:", float(result.acceptance_rates.mean()))
print("divergences:", int(result.divergence_counts.sum()))
```

With two chains of 30 warmup steps and 30 draws each, the mean
acceptance rate is \(0.88\) and no transition diverges. A run of this
length shows that the target and its gradient are well defined, though
it is too short to support claims about the posterior.

## Categorical perspective

A weighted deduction evaluates its proofs in a semiring: the product
combines the premises of a rule, and the sum combines alternative
derivations of an item. In the log semiring these are addition and
log-sum-exp. Passing the grammar's goal items to the prover as weighted
axioms composes the two deductions, so that the weight of a claim sums
over pairs of a parse of the premises and a proof from their logical
forms. Since both operations are differentiable, so is the weight of a
hypothesis as a function of the lexical weights.

## Discussion

Given logical forms in which *every* relates two predicates, both of its
monotonicity properties reduce to Barbara, and the directionality that
MacCartney & Manning describe follows from which premise the lexical
inclusion supplies. The grammar and the prover also form one
differentiable computation, so entailment labels can constrain lexical
weights.

This reproduction is limited in three respects. First, a lexical
inclusion must be stated as a premise, such as *Every shark is a fish*,
whereas NatLog obtains lexical entailment relations from edits and
projects them through the monotonicity of their contexts. The program
thus says nothing about the other operators that NatLog marks, such as
negation. Second, the prover is sound but has only three rules, so the
absence of a derivation shows that a hypothesis is not entailed only
relative to those rules. Third, the sentence rules build normal forms
because every determiner here combines with exactly two one-place
predicates. A grammar whose meanings are higher-order terms would need
to normalize them before a prover could match them, as in the
[quantifier scope example](quantifier-scope.md).
