# Montague NLI

## Overview

The Montague-style grammar derives a logical form for each sentence in the
fragment. The prover applies three syllogistic rules to the weighted premises.
Both deductions extend `LogicalForm`, which declares the constructors and
the lambda binder.

## QVR source

```qvr
--8<-- "docs/examples/source/montague_nli.qvr"
```

## Understanding the model

Start with two sentences: “every dog is an animal” and “every animal barks.”
The grammar builds `Every(DOG, ANIMAL)` and `Every(ANIMAL, BARK)`. The prover
can then derive `Every(DOG, BARK)`. Parsing provides the [logical forms](term-autoencoder.md#understanding-the-model) that
the prover uses as premises.

The grammar's weight follows its logical form into the proof, so a derived
claim can depend differentiably on lexical parameters. Derivability depends
on the provided rules and premises: deriving “some dog barks,” for instance,
requires evidence that dogs exist as well as a universal statement about them.
An absent derivation can reflect a missing premise or rule.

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
renames bound variables to their new levels. This operation identifies
terms that differ only in the names of their bound variables. It leaves
applications of abstractions to arguments unreduced.

Consider a determiner denoting `Lam(P, Lam(Q, ...))`. After combining
it with a noun and a verb phrase, the chart would contain a term of the
form `App(App(Lam(...), dog_LF), bark_LF)`. Its outermost constructor
is `App`. The prover's rules match `Every` and `Some`. In the
[quantifier scope example](quantifier-scope.md), we quote a chart item
and normalize its meaning in a separate computation. Here we want the
prover to use the output of the grammar directly.

The grammar thus builds the sentence logical form in normal form directly, in the [generalized quantifier](https://en.wikipedia.org/wiki/Generalized_quantifier) style of Barwise and Cooper [@barwise1981quantifiers]: a determiner denotes a relation between two sets, written here as the binary constructors `Every(P, Q)` and `Some(P, Q)`. Both determiners have category `Det`. Their lexical constants distinguish their force. The shared `det_np` rule retains that constant in `App(D, P)`, and the `every_s` and `some_s` rules select the appropriate constructor by matching `every_q` or `some_q` inside that logical form. The restrictor and scope remain lambda terms. The binder declaration gives `Lam(x, App(dog_p, Var(x)))` a canonical representation shared by terms that differ only in the bound variable's name. See [@montague1973quantification] for the type-driven compositionality this fragment instantiates.

Two consequences follow, and both are visible in the source. First, `every` and `some` make a semantic contribution through `every_q` and `some_q`. Unlike a category split, this factorization keeps their shared syntax in one rule. Second, the article and the copula are semantically vacuous, so `art_n` and `cop_nom` pass the noun's predicate through unchanged, which is what makes `every dog is an animal` and `every animal barks` come out as `Every(DOG, ANIMAL)` and `Every(ANIMAL, BARK)` over the *same* `ANIMAL` term.

### The prover

The prover represents a sentence with logical form `phi` as `Claim(phi)`. An existence premise has the same outer constructor, as in `Claim(Nonempty(P))`. We interpret the three forms as follows.

$$\mathtt{Every}(P, Q) \;=\; \forall x.\, P(x) \to Q(x), \qquad \mathtt{Some}(P, Q) \;=\; \exists x.\, P(x) \wedge Q(x), \qquad \mathtt{Nonempty}(P) \;=\; \exists x.\, P(x).$$

All three rules are classically valid on that reading. `barbara` (every $P$ is $Q$, every $Q$ is $R$, thus every $P$ is $R$) needs no existence assumption. `darii` (some $P$ is $Q$, every $Q$ is $R$, thus some $P$ is $R$) is valid because the existential premise carries its own witness.

The `ex_import` rule takes both `Every(P, Q)` and `Nonempty(P)` as premises to derive `Some(P, Q)`. On the standard first-order reading, “every dog barks” is true even if there are no dogs, while “some dog barks” requires a dog. The second premise provides this [existential import](https://en.wikipedia.org/wiki/Square_of_opposition#Existential_import). The Python example provides it for `DOG`.

### The fit program, and what `Term` and `LogWeight` each name

`Term : FinSet 8` declares the deduction carrier, but the chart matches constructor-tagged items symbolically. `fit_grammar` returns the real inside log-weight from [`goal_weight`](../api/stochastic/agenda.md#quivers.stochastic.agenda.ChartView.goal_weight), so its codomain is `LogWeight : Real 1`. The caller passes `sentence` as a data parameter containing the token sequence.

## Try it

Every `#[learnable]` lexicon entry and every `#[learnable]` rule exposes a real `nn.Parameter` on the compiled [`DeductionSystem`](../api/stochastic/agenda.md#quivers.stochastic.agenda.DeductionSystem). The system is callable: `ded(sentence)` returns a [`ChartView`](../api/stochastic/agenda.md#quivers.stochastic.agenda.ChartView) whose [`goal_weight`](../api/stochastic/agenda.md#quivers.stochastic.agenda.ChartView.goal_weight) is the differentiable inside log-marginal at the start symbol.

### MAP fit on the grammar

```python
import torch
from quivers.dsl import load
from quivers.stochastic.deduction import adam_fit_deduction

torch.manual_seed(0)
prog = load("docs/examples/source/montague_nli.qvr")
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


def sentence_lf(sentence):
    """Return the sentence's one full-span logical form and its weight."""
    ((item, weight),) = grammar(sentence).goal_items
    return item[4], weight


for sentence in corpus:
    lf, _ = sentence_lf(sentence)
    print(f"LF({' '.join(sentence)}) = {lf}")
```

Every logical form printed there is in normal form: its head is `Every` or `Some`, never an `App` whose function is a `Lam`. That is the property the prover depends on.

### Entailment via the prover

Pass `(item, log_weight)` pairs as `extra_axioms` to the prover. A
`Claim(premise_lf)` uses the weight of the grammar's full-span goal, so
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
    axioms = []
    for premise in premises:
        lf, log_z = sentence_lf(premise)
        axioms.append((("Claim", lf), log_z))
    for noun in nonempty_nouns:
        axioms.append((("Claim", ("Nonempty", noun_pred(noun))), torch.zeros(())))
    h_lf, _ = sentence_lf(hypothesis)
    chart = prover([], extra_axioms=axioms)
    claims = torch.stack(
        [w for item, w in chart.chart.items() if item[0] == "Claim"]
    )
    return chart.try_weight(("Claim", h_lf)), torch.logsumexp(claims, dim=0)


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

The final loop reports, per pair, the hypothesis's share of the prover's closure: the probability that a claim drawn from the closure in proportion to its weight is the hypothesis. That is not a probability of entailment. Entailment here is decided symbolically: the prover's rules are valid, so a finite score means the hypothesis follows from the premises, and the share only says how the learned weights distribute mass over the claims that follow (premises included). The loss raises the hypothesis's share for the three entailed pairs, which is the whole of the training signal. The non-entailed pair stays at `0.000` for every parameter value, because no rule derives its claim. It serves as a soundness check. A contradiction or neutral training signal would need a component that can put weight on a hypothesis the premises do not entail, such as a learned classifier over premise and hypothesis, and a sound prover is not such a component.

### NUTS posterior

[`NUTSKernel`](../api/inference/mcmc.md#quivers.inference.mcmc.NUTSKernel) samples the grammar's log-weights. [`nuts_program_from_deduction`](../api/stochastic/deduction.md#quivers.stochastic.deduction.nuts_program_from_deduction) lifts every learnable parameter into a [`Normal`](../api/continuous/families.md) [sample site](../guides/inference-foundations.md#trace-and-sample-sites) and adds the corpus score $\sum_n \log Z(s_n; \mathbf{w})$ to the joint via a `score` step, so the target density is proportional to the prior times $\prod_n Z(s_n; \mathbf{w})$. This target multiplies the prior by unnormalized sentence weights. A normalized generative likelihood would also divide each weight by a normalizer that depends on $\mathbf{w}$.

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

Each deduction assigns weights to derivable chart items using the [LogProb semiring](../semantics/algebras.md): addition of log weights combines premises, and log-sum-exp combines alternative derivations. The chart is a weighted collection of items. Its symbolic constructors do not by themselves define a dense tensor arrow $\mathrm{Term}\to\mathrm{Term}$.

`compose(D1, D2)` passes `D1`'s goal items to `D2` as axioms. The grammar produces `span(0, n, S, phi)` items, but the prover's rules match `Claim(phi)`, so the helper wraps each logical form in `Claim` and retains its grammar weight. This conversion lets the prover's rules apply and preserves differentiation through the grammar weights: an entailment loss can train the lexicon.

## Limitations

The deduction builds logical forms directly in normal form. A grammar
using higher-order denotations, such as those for the ambiguities in the
[quantifier-scope example](quantifier-scope.md), would also need a
reduction step to expose a readable form. The current runtime leaves
beta reduction to the grammar's rules or categories.
