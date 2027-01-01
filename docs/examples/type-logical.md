# Type-Logical Grammar (Lambek calculus)

## Overview

Every rule of this weighted chart parser is a theorem of the associative
Lambek calculus L [@lambek1958mathematics]. Its categories use the atoms
`S`, `NP`, and `N` with the two slashes and product. An item
`span(I, J, X)` states that the words in `[I, J)` derive `X`.

The chart combines adjacent spans in order. Since its rules are
L-theorems, each chart derivation is L-derivable. The fragment is sound
but incomplete. The example below gives an L-theorem whose proof needs
hypothetical reasoning beyond the chart rules.

The [`grammars/tlg`](https://github.com/quivers-dev/grammars) package, installed with `qvr add grammars/tlg`, declares this
chart fragment together with
[a sequent chart](https://github.com/quivers-dev/tlg/blob/main/tlg/chart.qvr.md) that reasons with
hypotheses and [a checker](https://github.com/quivers-dev/tlg/blob/main/tlg/proof.qvr.md) for explicit
proofs.

## QVR source

The grammar is a package of three modules. Its manifest names it and exposes the root module:

```toml
--8<-- "docs/examples/source/type_logical/qvr.toml"
```

`type_logical.english` adds the fragment's atoms to the categories of L, which [`std.grammar.lambek`](../reference/stdlib/grammar/lambek.qvr.md) builds on the categorial core of [`std.grammar.ccg`](../reference/stdlib/grammar/ccg.qvr.md):

```qvr
--8<-- "docs/examples/source/type_logical/type_logical/english.qvr"
```

`type_logical.words` is a [lexicon module](../reference/qvr/composable-deductions.md#deduction-signatures-and-lexicon-modules) typed against that signature:

```qvr
--8<-- "docs/examples/source/type_logical/type_logical/words.qvr"
```

The root module `type_logical` composes the grammar from the library's rules and scores sentences with it:

```qvr
--8<-- "docs/examples/source/type_logical/type_logical.qvr"
```

## Understanding the model

L is a logic of ordered resources. A sequent `X_1, ..., X_n |- Y` holds when the words typed `X_1` through `X_n`, in that order and each used exactly once, form an expression of type `Y`. L has no structural rules: it cannot reorder premises (exchange), drop one (weakening), or reuse one (contraction). A chart over spans enforces two of those restrictions by construction, since a binary rule combines two adjacent spans and its conclusion covers exactly their union. What the chart cannot enforce by itself is that the *category* bookkeeping respects resources: a rule `Tns(A, B) |- A` would discard the `B` resource while keeping its words in the span, which is weakening in disguise. Every rule here passes a stricter test, namely that its premises entail its conclusion in L.

The lexicon uses this to do linguistic work. `that` has type `(N\N)/(S/NP)`, so a relative clause must be a sentence missing an `NP` at its right edge. "Kim admires" is such a clause: type raising lifts `Kim` to `S/(NP\S)`, and composition with `admires : (NP\S)/NP` yields `S/NP`. "Kim gives Lee" is another, once currying turns `gives : (NP\S)/(NP*NP)` into `((NP\S)/NP)/NP`. A clause with a medial gap such as "Kim admires _ today" has no such analysis, which is correct for L: extraction from a non-peripheral position needs a structural rule that L lacks (the [multimodal example](multimodal-tlg.md) adds a controlled one).

## Walkthrough

The constructors are std.grammar.ccg's, written result first: `Fwd(A, B)` is `A/B`, an `A` that seeks a `B` on its right, and `Bwd(A, B)` is an `A` that seeks a `B` on its left, written `B\A` in Lambek's notation, which the prose and the sequents below keep. `Tns(A, B)` is the product `A*B`. In Lambek's notation the residuation laws read `A*B |- C` iff `A |- C/B` iff `B |- A\C`.

`extends English, L.Lambek[n <= 1]` takes the chart fragment of L from [`std.grammar.lambek`](../reference/stdlib/grammar/lambek.qvr.md), with composition restricted to degree one, and the grammar adds one rule of its own. Each licenses a sequent with a cut-free L derivation:

| Rule | Sequent | Cut-free L derivation |
|---|---|---|
| `forward_application` | `A/B, B \|- A` | `/L` on the axioms `B \|- B` and `A \|- A` |
| `backward_application` | `B, B\A \|- A` | `\L` on the axioms |
| `forward_harmonic_1_Fwd` | `A/B, B/C \|- A/C` | `A/B, B/C, C \|- A` by `/L` twice, then `/R` |
| `backward_harmonic_1_Bwd` | `C\B, B\A \|- C\A` | `C, C\B, B\A \|- A` by `\L` twice, then `\R` |
| `raise_subject` | `NP \|- S/(NP\S)` | `NP, NP\S \|- S` by `\L`, then `/R`. The instance of type raising `A \|- B/(A\B)` at `A = NP`, `B = S` |
| `product_introduction` | `A, B \|- A*B` | `*R` |
| `curry_forward` | `C/(A*B) \|- (C/B)/A` | `A, B \|- A*B` by `*R`, so `C/(A*B), A, B \|- C` by `/L`. Then `/R` twice |
| `curry_backward` | `(A*B)\C \|- B\(A\C)` | `A, B \|- A*B` by `*R`, so `A, B, (A*B)\C \|- C` by `\L`. Then `\R` twice |

Composition and type raising are the standard derived rules of L [@lambek1958mathematics; @moortgat1997categorial]. The order in `curry_forward` matters: the argument adjacent to the functor, `A`, becomes the outer argument, so `C/(A*B)` becomes `(C/B)/A` and not `(C/A)/B`. The converse `(C/B)/A |- C/(A*B)` is also an L-theorem, but adding it as a rule would close a cycle between the two forms, so the library keeps one direction. `curry_backward` is its mirror image; no word of this lexicon seeks a product on its left, so it never fires here.

Pattern variables (single uppercase letters such as `A`, `B`, `I`, `J`) bind at firing time. Type raising is stated at one instance because a rule's conclusion may only mention variables its premises bind: the general schema `A |- B/(A\B)` leaves `B` free, which is why the library leaves raising to the grammar. The `depth=4` option bounds the constructor depth of a rule's conclusion category. Atoms have depth zero, so the curried `((NP\S)/NP)/NP` has depth three. A product of this category with an `NP` has depth four. Forming a further product around that result would exceed the bound. Each use of `product_introduction` joins two adjacent, nonempty spans, so the input length already limits how often it can apply along a branch. No rule closes a cycle, so the chart needs no `#[bounded]` rule and no convergence tolerance.

`fit_grammar` is the probabilistic program over the grammar: it parses the data parameter `sentence` and scores the chart's goal weight, $\log Z(s; \mathbf{w}) = \log \sum_d \exp \langle \mathbf{w}, \phi(d) \rangle$, the log-sum over every derivation $d$ of `S` over the whole input of the learnable log-weights it uses. The grammar is lexicalized: the library's rules carry no weight of their own, so the learned weights are the lexicon's and that of `raise_subject`, the one rule the grammar states. A learnable rule's log-weight is allocated per binding of its category variables ([§2.1](../semantics/grammar.md#21-learnable-rule-weights-learnable)), and `raise_subject` binds none, so it has one weight, shared by every firing.

## Try it

### Check the chart rules against the calculus

The first block types each word, as in the source, and implements an independent decision procedure for L: cut-free backward proof search, which terminates because every sequent rule removes a connective and is complete by Lambek's cut-elimination theorem. It then checks that each chart rule's sequent is an L-theorem and that the two projections a weakening rule would use are not.

```python
import itertools
from functools import lru_cache

import torch
from quivers.dsl import load_deduction, loads

PACKAGE = "docs/examples/source/type_logical"
SOURCE = f"{PACKAGE}/type_logical.qvr"
ded = load_deduction(SOURCE, "Lambek")

atom = lambda name: ("atom", name)
S, NP, N = atom("S"), atom("NP"), atom("N")
over = lambda a, b: ("Fwd", a, b)    # a/b
under = lambda b, a: ("Bwd", a, b)   # b\a, written result first
prod = lambda a, b: ("Tns", a, b)    # a*b

# The lexical type of each word, as the source assigns it; the loop
# confirms that each one is an item of the word's one-word chart.
LEX = {
    "Kim": NP, "Lee": NP, "books": NP,
    "every": over(NP, N), "linguist": N, "book": N,
    "sleeps": under(NP, S), "admires": over(under(NP, S), NP),
    "gives": over(under(NP, S), prod(NP, NP)),
    "that": over(under(N, N), over(S, NP)), "today": under(S, S),
}
for word, category in LEX.items():
    cats = {item[3] for item, _ in ded([word]).chart.items()}
    assert category in cats, word


@lru_cache(maxsize=None)
def lambek_proves(gamma, goal):
    """Decide gamma |- goal in the Lambek calculus L by cut-free
    backward search. Every rule removes one connective, so the search
    terminates, and cut elimination makes it complete."""
    if len(gamma) == 1 and gamma[0] == goal and goal[0] == "atom":
        return True
    if goal[0] == "Fwd" and lambek_proves(gamma + (goal[2],), goal[1]):
        return True                                            # /R
    if goal[0] == "Bwd" and lambek_proves((goal[2],) + gamma, goal[1]):
        return True                                            # \R
    if goal[0] == "Tns" and any(                               # *R
        lambek_proves(gamma[:k], goal[1]) and lambek_proves(gamma[k:], goal[2])
        for k in range(1, len(gamma))
    ):
        return True
    for i, f in enumerate(gamma):
        left, right = gamma[:i], gamma[i + 1:]
        if f[0] == "Tns" and lambek_proves(left + (f[1], f[2]) + right, goal):
            return True                                        # *L
        if f[0] == "Fwd" and any(                              # /L
            lambek_proves(gamma[i + 1:j], f[2])
            and lambek_proves(left + (f[1],) + gamma[j:], goal)
            for j in range(i + 2, len(gamma) + 1)
        ):
            return True
        if f[0] == "Bwd" and any(                              # \L
            lambek_proves(gamma[k:i], f[2])
            and lambek_proves(gamma[:k] + (f[1],) + right, goal)
            for k in range(i)
        ):
            return True
    return False


def types(words):
    return tuple(LEX[w] for w in words)


def parses(sentence):
    return bool(ded(sentence.split()).goal_items)


# Each rule's sequent is an L-theorem.
A, B, C = atom("A"), atom("B"), atom("C")
rule_sequents = {
    "forward_application": ((over(A, B), B), A),
    "backward_application": ((B, under(B, A)), A),
    "forward_harmonic_1_Fwd": ((over(A, B), over(B, C)), over(A, C)),
    "backward_harmonic_1_Bwd": ((under(C, B), under(B, A)), under(C, A)),
    "raise_subject": ((NP,), over(S, under(NP, S))),
    "product_introduction": ((A, B), prod(A, B)),
    "curry_forward": ((over(C, prod(A, B)),), over(over(C, B), A)),
    "curry_backward": ((under(prod(A, B), C),), under(B, under(A, C))),
}
for name, (gamma, goal) in rule_sequents.items():
    assert lambek_proves(gamma, goal), name
# The two projections a "tensor elimination" by weakening would need
# are not L-theorems.
assert not lambek_proves((prod(A, B),), A)
assert not lambek_proves((prod(A, B),), B)
```

### Soundness and the fragment's limits

For each positive sentence, the decision procedure verifies L-derivability
and we check whether the named rule can be dispensed with. For instance,
`Kim sleeps` still parses without backward application because `Kim`
can raise. Each negative
sentence would require a structural rule absent from L, so both procedures
reject it. The soundness check tests every chart item as a theorem over its
span. The decision procedure also accepts `NP |- (S/NP)\S`, which requires
hypothetical reasoning beyond the chart rules.

```python
# When a witness is given, removing the rule must remove that item.
positives = {
    "Kim sleeps": ("backward_application", None),
    "every linguist sleeps": ("forward_application", (0, 2, NP)),
    "Kim sleeps today": ("backward_harmonic_1_Bwd", (1, 3, under(NP, S))),
    "Kim gives Lee books": ("product_introduction", (2, 4, prod(NP, NP))),
    "every linguist that Kim admires sleeps": ("forward_harmonic_1_Fwd", (3, 5, over(S, NP))),
    "every book that Kim gives Lee sleeps": ("curry_forward", (4, 6, over(under(NP, S), NP))),
}
for sentence, (rule, witness) in positives.items():
    words = sentence.split()
    chart = ded(words)
    assert chart.goal_items, sentence
    assert lambek_proves(types(words), S), sentence
    rules = tuple(r for r in ded.rules if r.name != rule)
    assert len(rules) == len(ded.rules) - 1
    reduced = ded.with_(rules=rules)(words)
    if witness is not None:
        item = ("span", *witness)
        assert item in dict(chart.chart.items()), (sentence, rule)
        assert item not in dict(reduced.chart.items()), (sentence, rule)
    else:
        assert reduced.goal_items  # subject raising plus forward application
    print(f"parses   {sentence!r:44} (checked {rule})")

# Non-theorems. A permuted order needs exchange; "Kim sleeps Lee" needs
# weakening (Lee is never consumed); "Kim admires" as a sentence needs
# contraction (Kim as both subject and object).
negatives = ["Lee Kim admires", "admires Kim Lee", "Kim sleeps Lee",
             "Kim admires", "every linguist that admires Kim sleeps"]
for sentence in negatives:
    assert not parses(sentence), sentence
    assert not lambek_proves(types(sentence.split()), S), sentence
    print(f"rejected {sentence!r}")

# Soundness: every item in every chart is an L-theorem over its span.
checked = 0
for sentence in [*positives, *negatives]:
    words = sentence.split()
    for item, _ in ded(words).chart.items():
        _, i, j, category = item
        assert lambek_proves(types(words[i:j]), category), (sentence, item)
        checked += 1
print(f"{checked} chart items, every one an L-theorem over its span")

# Incompleteness: object type raising NP |- (S/NP)\S is an L-theorem,
# but no rule of the fragment derives it.
object_raised = under(over(S, NP), S)
assert lambek_proves((NP,), object_raised)
assert ("span", 0, 1, object_raised) not in dict(ded(["Kim"]).chart.items())
```

### Derivations versus readings

L has spurious ambiguity: distinct proofs of one sequent that a semantics would not distinguish. The goal weight sums over proofs, so a sentence with more proofs carries more mass at equal parameter values. The [Counting semiring](../semantics/grammar.md#3-semirings) makes the proof count visible. "Kim sleeps" has two proofs (`backward_application` directly, or `raise_subject` then `forward_application`) and "Kim gives Lee books" has seven.

```python
# Derivations, not readings: one sentence can have several L proofs.
# Re-scoring the bare deduction in the Counting semiring, with every
# weight left at the semiring's one, counts them.
import re


def unweighted(path):
    """A module's source with every `#[learnable]` annotation removed."""
    return re.sub(r"\s*#\[learnable\]", "", open(path).read())


grammar_only = unweighted(SOURCE).split("#! The grammar's contribution")[0]
counting = loads(
    "import std.semiring\n"
    + grammar_only.replace("deduction Lambek :", "deduction Lambek[W = std.semiring.Counting] :"),
    modules={"type_logical.words": unweighted(f"{PACKAGE}/type_logical/words.qvr")},
    roots=(PACKAGE,),
)
count = counting.deductions["Lambek"]
for sentence, expected in [("Kim sleeps", 2), ("Kim admires Lee", 3), ("Kim gives Lee books", 7)]:
    n = int(count(sentence.split()).goal_weight())
    print(f"{sentence!r}: {n} derivations")
    assert n == expected, (sentence, n)
```

### Recovering a distribution over sentences

The goal weight $Z(s; \mathbf{w})$ is unnormalized. Conditioning on sentence length makes it a distribution: $p(s \mid |s| = n, \mathbf{w}) = Z(s; \mathbf{w}) / \sum_{|s'| = n} Z(s'; \mathbf{w})$, the distribution that [`sample_corpus`](../api/stochastic/deduction/sample.md#quivers.stochastic.deduction.sample.sample_corpus) draws from exactly by enumerating yields. The block draws every learnable log-weight from a Normal(0, 1) prior, samples 2,000 three-word sentences, refits the weights from zero by [MAP](https://en.wikipedia.org/wiki/Maximum_a_posteriori_estimation) (maximum a posteriori) under the same prior, and requires the fitted distribution over the grammatical yields to lie within total-variation distance 0.05 of the generating one. Individual weights are not identified (a sentence's probability depends only on sums of weights along its derivations), so the assertion is on the distribution, which is.

```python
from quivers.stochastic.deduction import sample_corpus

torch.manual_seed(0)
vocabulary = list(LEX)
yields = [
    list(words) for words in itertools.product(vocabulary, repeat=3)
    if ded(list(words)).goal_items
]
print(f"{len(yields)} grammatical yields of length 3")


def log_probs():
    """log p(s) = log Z(s) - log sum_s' Z(s') over the length-3 yields."""
    log_z = torch.stack([ded(words).goal_weight() for words in yields])
    return log_z - torch.logsumexp(log_z, dim=0)


# Ground truth: every learnable weight drawn from its Normal(0, 1) prior.
params = list(ded.parameters())
with torch.no_grad():
    for p in params:
        p.copy_(torch.randn(()))
    true_probs = log_probs().exp()

N_SENTENCES = 2000
corpus = sample_corpus(ded, length=3, n_samples=N_SENTENCES, seed=0)
index = {tuple(words): k for k, words in enumerate(yields)}
counts = torch.bincount(
    torch.tensor([index[tuple(s)] for s in corpus]), minlength=len(yields)
).to(torch.get_default_dtype())

# MAP fit from a neutral start, under the same Normal(0, 1) prior.
with torch.no_grad():
    for p in params:
        p.zero_()
optim = torch.optim.Adam(params, lr=0.1)
for step in range(150):
    optim.zero_grad()
    loss = -(counts * log_probs()).sum() + 0.5 * sum((p ** 2).sum() for p in params)
    loss.backward()
    optim.step()

with torch.no_grad():
    fitted_probs = log_probs().exp()
empirical = counts / counts.sum()
tv = lambda p, q: 0.5 * float((p - q).abs().sum())
uniform = torch.full_like(true_probs, 1.0 / len(yields))
print(f"TV(fitted, true) = {tv(fitted_probs, true_probs):.3f}; "
      f"TV(empirical, true) = {tv(empirical, true_probs):.3f}; "
      f"TV(uniform, true) = {tv(uniform, true_probs):.3f}")
assert tv(fitted_probs, true_probs) < 0.05
```

## Categorical perspective

L is the internal language of a [residuated monoid](https://ncatlab.org/nlab/show/residuated+lattice) or, proof-relevantly, of a [biclosed monoidal category](https://ncatlab.org/nlab/show/closed+monoidal+category): the product `*` is the monoidal tensor and the two slashes are its right adjoints, `- * B -| -/B` and `A * - -| A\-`. Application is the [counit](https://ncatlab.org/nlab/show/adjunction) of these adjunctions, composition is composition of internal homs, and `curry_forward` is one direction of the isomorphism `C/(A*B) ≅ (C/B)/A`. The chart computes, for each span, a finite set of objects reachable from the lexical types by these maps, weighted in the [LogProb semiring](../semantics/algebras.md). Because the category has no symmetry, diagonal, or projections, no chart item can permute, copy, or discard a word.

## Connections to other formalisms

The application rules alone give AB grammar ([custom rules](custom-rules.md)). Adding composition and type raising gives the core of combinatory categorial grammar ([CCG](ccg.md)), whose crossed composition rules are not L-theorems. The [multimodal example](multimodal-tlg.md) extends this fragment with unary modalities whose structural rule licenses the medial extraction that L rejects here, and the [quantifier-scope example](quantifier-scope.md) adds logical forms.
