# Montague NLI

## Overview

Assume that sharks are fish and that swimming is a form of moving. Then
*Every fish swims* entails *Every shark swims*, which in turn entails *Every
shark moves*. The two inferences go in different directions with respect
to lexical inclusion because *every* is downward monotone in its
restrictor and upward monotone in its scope.
[MacCartney and Manning (2007), §2, p. 195](https://aclanthology.org/W07-1431/)

We derive this pattern by parsing sentences into logical forms and giving
a syllogistic prover the two lexical inclusions as explicit premises. The
reverse inferences provide controls. The same arrangement lets us fit
weights on the derivations licensed by the grammar and the prover.

## QVR source

```toml
--8<-- "docs/examples/source/montague_nli/qvr.toml"
```

```qvr
--8<-- "docs/examples/source/montague_nli/montague_nli.qvr"
```

The grammar and the prover use the same application and abstraction
constructors by inheriting `Binding`.
[CCG 0.2.0, ccg.semantics, Extending the chart](https://quivers.dev/packages/?package=at%3A%2F%2Fdid%3Aplc%3Af5ikyd5ukm7tugfwrqb5mbpq%2Fdev.quivers.package.package%2Fccg&version=0.2.0&module=ccg.semantics#qvr-doc-extending-the-chart)

<!-- compile: false, because this signature extends two signatures imported by ccg.semantics -->
```qvr
export deduction signature Binding
    extends Semantic, G.Binding
```

## Understanding the model

The logical form `Every(FISH, SWIM)` says that the set of fish is included
in the set of swimmers. If the sharks belong to the first set, they also
belong to the second. To change the scope predicate instead, we pass
`Every(SWIM, MOVE)` to the prover alongside `Every(SHARK, SWIM)`. Both
inferences use transitivity of inclusion, with the lexical premise
occupying a different position.

In the first reverse comparison, there can be a fish outside both the set
of sharks and the set of swimmers, even if all sharks swim. In the second,
a shark can move without swimming, even if all swimmers move. These countermodels show that
the reverse conclusions fail to follow in the usual set interpretation.
The implementation derives the two positive cases within a fragment whose
premises already specify the inclusions.

## Walkthrough

The item `span(I, J, X, F)` has category `X` and logical form `F` over
tokens `[I, J)`. The binder `Lam` marks its first argument as a variable
that binds in the second. The grammar canonicalizes these binders in the
lexicon, so the prover can match the predicate introduced by *dog* across
premises using structural equality.

### Why the sentence LF is built in normal form

The [agenda](../api/stochastic/agenda.md#quivers.stochastic.agenda.instantiate)
substitutes the terms matched by the premises into a rule's conclusion.
When a conclusion introduces a binder over a matched term, the agenda
assigns new levels to bound variables. This identifies terms up to
alpha-equivalence. Applications of abstractions to arguments remain
unreduced.

Consider a determiner denoting `Lam(P, Lam(Q, ...))`. After combining
it with a noun and a verb phrase, the chart would contain a term of the
form `App(App(Lam(...), dog_LF), bark_LF)`. Its outermost constructor
is `App`. The prover's rules match `Every` and `Some`. In the
[quantifier scope example](quantifier-scope.md), we quote a chart item
and normalize its meaning in a separate computation. Here we want the
prover to use the output of the grammar directly.

Both determiners have category `Fwd(QNP, N)`, and the application rule
from `ccg.semantics` combines either determiner with a noun. The
`every_s` and `some_s` rules match the determiner's constant and construct
`Every(P, Q)` or `Some(P, Q)` directly. The restrictor and scope remain
lambda terms.

In *Every shark is a fish*, the article and copula pass the predicate for
*fish* through unchanged. The prover can then match this predicate with the
restrictor in *Every fish swims*. The entries for *swimmer* and *swims*
likewise use the same predicate, so *Every swimmer moves* provides the
second lexical inclusion.

### The prover

The prover's `parsed_claim` rule takes the logical form `phi` from a chart
item supplied as a premise and builds `Claim(phi)`. An existence premise
arrives directly as `Claim(Nonempty(P))`. The three logical forms have these
truth conditions.

$$\mathtt{Every}(P, Q) \;=\; \forall x.\, P(x) \to Q(x), \qquad \mathtt{Some}(P, Q) \;=\; \exists x.\, P(x) \wedge Q(x), \qquad \mathtt{Nonempty}(P) \;=\; \exists x.\, P(x).$$

In `barbara`, every $P$ is $R$ because each $P$ is $Q$ and each $Q$ is
$R$. This rule is valid even if the set of $P$s is empty. In `darii`, the
premise that some $P$ is $Q$ provides a witness that is also $R$.

The `ex_import` rule takes both `Every(P, Q)` and `Nonempty(P)` as
premises to derive `Some(P, Q)`. On the first-order reading, *Every dog
barks* is true even in a model with an empty set of dogs. The second
premise requires that set to be nonempty, which licenses *Some dog
barks*.

### The chart’s log weight

`Term : FinSet 8` declares the deduction's carrier. The chart represents
items as terms with constructors. `fit_grammar` takes the token sequence
`sentence` and returns its inside log weight as a real value.
[`goal_weight`](../api/stochastic/agenda.md#quivers.stochastic.agenda.ChartView.goal_weight)

## Try it

Run `qvr lock` and `qvr fetch` in `docs/examples/source/montague_nli`
with Quivers 0.88 and the `layers` extra installed. Run the Python blocks
from the repository root. The grammar uses log weights, so the chart's
`goal_weight()` gives the log-sum over full-sentence derivations.

### MAP fit on the grammar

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

The sentence logical forms have `Every` or `Some` as their outermost
constructor, so the prover can match them directly.

### Entailment via the prover

Pass the parser's `(item, log_weight)` pairs as `extra_axioms` to the
prover. The resulting `Claim(premise_lf)` uses the same weight, so
differentiating the hypothesis weight can update the lexical parameters.
The third example derives *some dog barks* from *every dog barks*
and the premise `Claim(Nonempty(DOG))`. We check the same inference
without an existence premise and with a witness for *cat* alone. Neither
case licenses the conclusion.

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

The final loop reports the share of total weight assigned to each
hypothesis among the claims in the prover's closure. We optimize this share
for the three training hypotheses that the prover derives. The comparison
with *Every cat walks* checks that an unrelated hypothesis receives zero
weight. A finite log weight certifies derivability under the stated rules.

### NUTS posterior

[`NUTSKernel`](../api/inference/mcmc.md#quivers.inference.mcmc.NUTSKernel) samples the grammar's log-weights. [`nuts_program_from_deduction`](../api/stochastic/deduction.md#quivers.stochastic.deduction.nuts_program_from_deduction) assigns a [`Normal`](../api/continuous/families.md) [sample site](../guides/inference-foundations.md#trace-and-sample-sites) to each learnable parameter and adds the corpus score $\sum_n \log Z(s_n; \mathbf{w})$ to the joint via a `score` step, so the target density is proportional to the prior times $\prod_n Z(s_n; \mathbf{w})$. This target multiplies the prior by unnormalized sentence weights. A normalized generative likelihood would also divide each weight by a normalizer that depends on $\mathbf{w}$.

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

## Categorical perspective

The deductions use addition of log weights to combine premises and
log-sum-exp to combine alternative derivations of a claim.
[LogProb semiring](../semantics/algebras.md)

The Python helper passes each full-span item as an axiom and keeps its
weight. The rule `parsed_claim` yields `Claim(phi)` with that weight, so the
hypothesis weight can depend differentiably on the lexicon's parameters.

## Limitations

The prover handles the stated syllogistic rules. The implementation treats
lexical inclusions as premises, while NatLog predicts entailment from edits
and propagates the polarity of each edit through the sentence. A grammar
that produces higher-order terms can normalize them before passing them to
a prover, as shown in the [quantifier scope example](quantifier-scope.md).
