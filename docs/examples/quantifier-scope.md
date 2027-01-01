# Quantifier Scope

## Overview

*Every man saw a woman* has two readings: a surface reading, on which
each man saw a possibly different woman, and an inverse reading, on
which one woman was seen by every man.
[Barker (2002)](https://doi.org/10.1023/A:1022183511876)
derives both readings from one syntactic
structure, with each quantified noun phrase interpreted in situ. To do
this, he lets an expression denote a function on its own *continuation*,
i.e. on the function that maps the expression's value to the meaning of
the sentence that contains it. A quantified noun phrase is then an
expression whose meaning makes use of its continuation, and the two
readings correspond to the two orders in which a clause can supply
continuations to its subject and its verb phrase.

We reproduce this analysis as a weighted chart grammar. We first state
the continuized meanings and Barker's two clause rules, then show how
five QVR rules and a lexicon derive both readings of his example as
chart items, and finally check those readings against independently
constructed logical forms and against finite models. Since the chart is
weighted, we also estimate a preference between the readings from
simulated truth-value judgments, a step that the paper does not take.

## QVR source

The manifest exposes the root module and declares the dependency on the
[`grammars/ccg`](https://github.com/quivers-dev/grammars) package.

```toml
--8<-- "docs/examples/source/quantifier_scope/qvr.toml"
```

The module `quantifier_scope.continuations` declares the category
`Cont(A)` of a constituent whose meaning takes a continuation for an
`A`, along with the five rules that combine such a constituent with its
neighbor.

```qvr
--8<-- "docs/examples/source/quantifier_scope/quantifier_scope/continuations.qvr"
```

The module `quantifier_scope.words` assigns each word a category and a
constant for its meaning.

```qvr
--8<-- "docs/examples/source/quantifier_scope/quantifier_scope/words.qvr"
```

The root module takes its two application rules from the
[`Application` signature of `ccg.semantics`](https://github.com/quivers-dev/ccg/blob/main/ccg/semantics.qvr.md#extending-the-chart),
in which the meaning of a functor applies to the meaning of its argument
on either side. Forward application, for instance, combines *every* with
*man*.

<!-- compile: false, because this rule is part of the Application signature in ccg.semantics -->
```qvr
    rule forward_application : span(I, K, Fwd(X, Y), F), span(K, J, Y, A) |- span(I, J, X, App(F, A))
```

The deduction `QScope` combines application with the continuation rules
and the lexicon, and `reading` normalizes the meaning of a chart item.

```qvr
--8<-- "docs/examples/source/quantifier_scope/quantifier_scope.qvr"
```

## Understanding the model

Let \(e\) be the type of individuals and \(t\) the type of truth values.
A continuation for an expression of type \(\alpha\) has type \(\alpha
\to t\), and the continuized meaning of that expression has type

\[
\mathrm{Cont}(\alpha) = (\alpha \to t) \to t.
\]

At \(\alpha = e\), this is the type of a
[generalized quantifier](https://en.wikipedia.org/wiki/Generalized_quantifier).
Applied to a lexical noun, the determiner meanings in Barker's (16)
yield the following noun phrase meanings.

\[
\semb{\textit{every man}} = \lambda k.\, \forall x.\, \mathbf{man}(x) \to k(x)
\qquad
\semb{\textit{a woman}} = \lambda k.\, \exists y.\, \mathbf{woman}(y) \wedge k(y)
\]

Write \(H\) for the meaning of the subject, \(G\) for that of the
object, and \(F\) for that of the verb, which takes its object before
its subject, as in Barker's \(\mathbf{saw}\,y\,x\). The verb phrase
passes its object a continuation that applies the verb.

\[
V = \lambda k.\, G(\lambda y.\, k(F\,y))
\]

Barker's (18) then gives two continuized meanings for the rule that
forms a sentence from a subject and a verb phrase.

\[
\text{(18a)} \quad \lambda p.\, V(\lambda P.\, H(\lambda x.\, p(P\,x)))
\qquad
\text{(18b)} \quad \lambda p.\, H(\lambda x.\, V(\lambda P.\, p(P\,x)))
\]

In Barker's terms, (18a) gives the verb phrase priority over the
subject, and (18b) gives the subject priority over the verb phrase.
Applying each meaning to the trivial continuation \(\lambda z.\,z\) and
reducing yields the two readings of the sentence.

| Rule | Reading | Reduced meaning | Truth condition |
| --- | --- | --- | --- |
| (18b) | surface | \(H(\lambda x.\, G(\lambda y.\, F\,y\,x))\) | \(\forall x.\, \mathbf{man}(x) \to \exists y.\, \mathbf{woman}(y) \wedge \mathbf{saw}\,y\,x\) |
| (18a) | inverse | \(G(\lambda y.\, H(\lambda x.\, F\,y\,x))\) | \(\exists y.\, \mathbf{woman}(y) \wedge \forall x.\, \mathbf{man}(x) \to \mathbf{saw}\,y\,x\) |

The inverse reading is the one that Barker gives in his (17c), since
the grammar that he states first contains (18a) alone. Adding (18b)
yields the ambiguity.

## Walkthrough

Barker continuizes every expression, so that a name or a verb with
direct meaning \(c\) denotes \(\lambda k.\,k(c)\). The QVR fragment
instead leaves the meanings of names, nouns, and verbs in direct style
and continuizes only the quantified noun phrases. It thus has one rule
for each way in which a continuized constituent can combine with its
neighbor, and the meaning of each rule is what Barker's rules reduce to
when the direct constituent is lifted.

| Rule | Premises | Meaning of the conclusion |
| --- | --- | --- |
| `map_obj` | a verb \(F\) and a continuized object \(G\) | \(\lambda k.\, G(\lambda y.\, k(F\,y))\) |
| `lower_s` | a continuized subject \(G\) and a direct verb phrase \(F\) | \(G(F)\) |
| `lower_o` | a direct subject \(X\) and a continuized verb phrase \(V\) | \(V(\lambda g.\, g\,X)\), after reduction |
| `surface` | a continuized subject \(H\) and a continuized verb phrase \(V\) | (18b) applied to \(\lambda z.\,z\) |
| `inverse` | a continuized subject \(H\) and a continuized verb phrase \(V\) | (18a) applied to \(\lambda z.\,z\) |

The rules write these meanings unreduced. `Lam` is a binder, declared by
the `Binding` signature that `Continuations` extends, and `Var` marks an
occurrence of the variable that a `Lam` binds. The three rules that
conclude a sentence apply its meaning to the identity continuation, so a
sentence has a direct meaning.

The fragment has no rule that lifts a direct meaning \(c\) to \(\lambda
k.\,k(c)\). With such a rule, a sentence with one quantifier would have
further derivations, through `surface` and `inverse`, of the reading
that `lower_s` or `lower_o` already derives.

In the lexicon, a determiner has category `Fwd(Cont(NP), N)`. Forward
application to a noun thus yields an item of category `Cont(NP)` whose
meaning is, for instance, `App(every_q, man_p)`. The grammar leaves the
constants `every_q` and `some_q` uninterpreted: a logical form applies
each to a restrictor and then to a scope, and the finite models below
supply their quantificational force. The words *a* and *some* share the
constant `some_q`.

Both slash constructors take the result before the argument. `Fwd(A, B)`
is thus \(A/B\), and `Bwd(A, B)` is \(A\backslash B\) in the notation of
the [CCG example](ccg.md), which Lambek's notation writes
\(B\backslash A\). The bound `depth=4` on the constructor depth of
categories is enough for the categories that this lexicon derives.

`QScope` evaluates the rules over the
[log semiring](../semantics/algebras.md), with a learnable log weight on
each lexical entry and rule. The weight of a goal item is thus the sum
of the log weights in its derivation, and the chart's goal weight is the
log of the sum of the exponentiated weights of its goal items. A
sentence with two quantifiers has two goal items, one concluded by
`surface` and one by `inverse`, which differ in their meanings.

The clause `deriving (Quote[M.Sign via scope_quote])` lets `reading`
[quote a chart item](../reference/qvr/composable-deductions.md#reification-along-an-extension)
as a `Sign` of `ccg.semantics`, where `scope_quote` supplies the clauses
for this fragment's categories and constants. The function
[`normal_meaning`](https://github.com/quivers-dev/ccg/blob/main/ccg/semantics.qvr.md#interpreting-a-quotation)
then reduces the quoted meaning to a normal form in which bound
variables are
[de Bruijn indices](https://en.wikipedia.org/wiki/De_Bruijn_index).

The program `fit_scope` calls `QScope.run(sentence)`, a
[generated computation](../reference/qvr/generated-computations.md) that
returns the goal log weight of the sentence, and adds that weight to the
log joint.

## Try it

### Check the logical forms of the readings

Run `qvr lock` and `qvr fetch` in `docs/examples/source/quantifier_scope`
to fetch the `grammars/ccg` dependency, then run the Python blocks from the
repository root.

The first block parses seven sentences: three with two quantifiers,
including Barker's, and four with at most one.
[`Program.chart_item`](../api/program.md#quivers.program.Program.chart_item)
reads each goal item as a value that `reading` accepts, and
[`host_result`](../api/structural/runtime.md#quivers.structural.runtime.host_result)
returns the normal form as a term. We compare each normal form with a
term that we construct independently. A bound variable records its sort
and its index among the binders of that sort. Here every binder has sort
`Term`, and index zero refers to the innermost binder.

```python
import itertools
import math
from pathlib import Path

import torch
from quivers.dsl import load
from quivers.structural.runtime import host_result
from quivers.structural import Term

PACKAGE = Path("docs/examples/source/quantifier_scope")
SOURCE = PACKAGE / "quantifier_scope.qvr"
program = load(SOURCE)
ded = program.deductions["QScope"]

const = lambda name: ("Const", name, ("Unknown", name))
app = lambda f, a: ("App", f, a)
lam = lambda body: ("Lam", body)
TERM_SORT = "Term"
var = lambda index: ("BoundVar", TERM_SORT, index)


def local_names(term):
    """A structural term with the standard library prefix removed."""
    return (
        term.op.removeprefix("std.syntax.lambda:"),
        *(local_names(arg) if isinstance(arg, Term) else arg for arg in term.args),
    )


def normal_reading(item):
    value = program.chart_item("QScope", item)
    result = program.run("reading", value).value
    (term,) = result.fields
    return local_names(host_result(program.qiec, program, term))


every_linguist = app(const("every_q"), const("linguist_p"))
some_model = app(const("some_q"), const("model_p"))
admires = lambda obj, subj: app(app(const("admire_p"), obj), subj)
saw = lambda obj, subj: app(app(const("saw_p"), obj), subj)

# forall x. linguist(x) -> exists y. model(y) & admire(x, y)
SURFACE = app(every_linguist, lam(app(some_model, lam(admires(var(0), var(1))))))
# exists y. model(y) & forall x. linguist(x) -> admire(x, y)
INVERSE = app(some_model, lam(app(every_linguist, lam(admires(var(1), var(0))))))
every_man = app(const("every_q"), const("man_p"))
a_woman = app(const("some_q"), const("woman_p"))
BARKER_SURFACE = app(every_man, lam(app(a_woman, lam(saw(var(0), var(1))))))
BARKER_INVERSE = app(a_woman, lam(app(every_man, lam(saw(var(1), var(0))))))

CASES = {
    "every man saw a woman": [BARKER_SURFACE, BARKER_INVERSE],
    "every linguist admires some model": [SURFACE, INVERSE],
    "some model admires every linguist": [
        app(some_model, lam(app(every_linguist, lam(admires(var(0), var(1)))))),
        app(every_linguist, lam(app(some_model, lam(admires(var(1), var(0)))))),
    ],
    "every linguist sleeps": [app(every_linguist, const("sleep_p"))],
    "every linguist admires Lee": [
        app(every_linguist, app(const("admire_p"), const("lee"))),
    ],
    "Kim admires some model": [app(some_model, lam(admires(var(0), const("kim"))))],
    "Kim admires Lee": [admires(const("lee"), const("kim"))],
}

def no_redex(term):
    if term[0] == "App":
        return term[1][0] != "Lam" and no_redex(term[1]) and no_redex(term[2])
    if term[0] == "Lam":
        return no_redex(term[1])
    return True


def closed(term, depth=0):
    if term[0] == "BoundVar":
        return term[1] == TERM_SORT and 0 <= term[2] < depth
    if term[0] == "Lam":
        return closed(term[1], depth + 1)
    if term[0] == "App":
        return closed(term[1], depth) and closed(term[2], depth)
    return True


for sentence, expected in CASES.items():
    tokens = sentence.split()
    chart = ded(tokens)
    found = [normal_reading(item) for item, _ in chart.goal_items]
    assert len(found) == len(expected) and set(found) == set(expected), sentence
    assert all(math.isclose(float(w.detach()), 0.0, abs_tol=1e-7)
               for _, w in chart.goal_items), sentence
    goal = float(chart.goal_weight().detach())
    assert math.isclose(goal, math.log(len(expected)), abs_tol=1e-7), sentence
    run = program.run("fit_scope", data={"sentence": tokens})
    assert math.isclose(float(run.log_joint), goal, abs_tol=1e-7), sentence
    assert all(no_redex(term) and closed(term) for term in found)
```

Each sentence with two quantifiers has exactly the two expected
readings, and each of the other four has one. Every reading is closed
and contains no application of an abstraction. Under unit weights each
goal item has log weight zero, so the goal weight is the log of the
number of readings, and the log joint of `fit_scope` equals it.

The second block interprets the logical forms in finite models, with
`every_q` and `some_q` as the universal and existential quantifiers over
a restrictor. We evaluate Barker's sentence in a model in which two men
each saw a different woman, and the linguist sentence under all sixteen
admiration relations between two linguists and two models.

```python
def denote(term, model, env=()):
    """Interpret a logical form in a finite model."""
    tag = term[0]
    if tag == "Const":
        return model[term[1]]
    if tag == "BoundVar":
        return env[term[2]]
    if tag == "Lam":
        return lambda individual: denote(term[1], model, (individual, *env))
    return denote(term[1], model, env)(denote(term[2], model, env))


def make_model(subjects, objects, relation,
               predicates=("linguist_p", "model_p", "admire_p")):
    subject_p, object_p, relation_p = predicates
    domain = subjects | objects | {"kim", "lee"}
    return {
        "every_q": lambda p: lambda q: all(q(d) for d in domain if p(d)),
        "some_q": lambda p: lambda q: any(q(d) for d in domain if p(d)),
        subject_p: lambda d: d in subjects,
        object_p: lambda d: d in objects,
        "sleep_p": lambda d: False,
        relation_p: lambda obj: lambda subj: (subj, obj) in relation,
        "kim": "kim", "lee": "lee",
    }


barker_model = make_model(
    {"m1", "m2"}, {"w1", "w2"}, {("m1", "w1"), ("m2", "w2")},
    predicates=("man_p", "woman_p", "saw_p"),
)
assert denote(BARKER_SURFACE, barker_model)
assert not denote(BARKER_INVERSE, barker_model)

# Check all admiration relations between two linguists and two models.
L, M = {"l1", "l2"}, {"m1", "m2"}
pairs = list(itertools.product(sorted(L), sorted(M)))
separating = 0
for bits in itertools.product([False, True], repeat=len(pairs)):
    model = make_model(L, M, {p for p, b in zip(pairs, bits) if b})
    surface, inverse = denote(SURFACE, model), denote(INVERSE, model)
    assert surface or not inverse
    separating += surface and not inverse
assert separating > 0
print(f"inverse entails surface; {separating} of {2 ** len(pairs)} models separate them")
```

In the model for Barker's sentence, the surface reading is true and the
inverse reading is false. Across the sixteen relations, the inverse
reading entails the surface reading, and two relations make the surface
reading true and the inverse reading false.

### A judgment model over readings

Barker's grammar determines which readings a sentence has. Because the
chart is weighted, the same derivations also define a distribution over
those readings. Let \(w_r\) be the log weight of the goal item that
bears reading \(r\) of a sentence \(s\).

\[
p(r \mid s) = \frac{\exp(w_r)}{\sum_{r'} \exp(w_{r'})}
\]

Suppose that a participant hears \(s\) in a scenario \(c\), resolves its
scope to a reading \(r\) drawn from this distribution, and reports
whether the sentence is true, erring with probability \(\epsilon\). With
\(\phi_r\) the logical form of \(r\), the judgment \(y\) is then
distributed as follows.

\[
P(y = 1 \mid r, c) =
\begin{cases}
1 - \epsilon & \text{if } \phi_r \text{ is true in } c \\
\epsilon & \text{otherwise}
\end{cases}
\]

We simulate 800 judgments of *Every linguist admires some model* with
\(\epsilon = 0.1\). In scenario A each of three linguists admires a
different model, so only the surface reading is true. In scenario B all
three admire the same model, so both readings are true. The block sets
the log weight of the `surface` rule so that \(p(\text{surface} \mid s)
= 0.7\), then draws a scenario, a reading, and a judgment for each
trial.

```python
# Scenario A: each linguist admires a different model, so only the
# surface reading is true. Scenario B: everyone admires m1, so both are.
SCENARIOS = {
    "A": make_model({"l1", "l2", "l3"}, {"m1", "m2", "m3"},
                    {("l1", "m1"), ("l2", "m2"), ("l3", "m3")}),
    "B": make_model({"l1", "l2", "l3"}, {"m1", "m2", "m3"},
                    {("l1", "m1"), ("l2", "m1"), ("l3", "m1")}),
}
SENTENCE = "every linguist admires some model".split()
EPSILON = 0.1            # judgment noise: p(report the wrong truth value)
TRUE_PREFERENCE = 0.7    # p(surface reading)

terms = [normal_reading(item) for item, _ in ded(SENTENCE).goal_items]
truth = torch.tensor([[float(denote(term, SCENARIOS[s])) for term in terms]
                      for s in ("A", "B")])                  # (scenario, reading)
surface_index = terms.index(SURFACE)


def reading_log_probs():
    """log p(reading | sentence): each reading's chart weight, normalized
    over the sentence's readings by the chart's own goal weight."""
    chart = ded(SENTENCE)
    return torch.stack([w for _, w in chart.goal_items]) - chart.goal_weight()


# The chart has instantiated the surface rule in several sentences.
# Assign its instances the same log weight for the simulation.
surface_log_odds = torch.logit(torch.tensor(TRUE_PREFERENCE)).item()
with torch.no_grad():
    for name, weight in ded.named_parameters():
        if name.startswith("_rule_module.rule_") and "surface." in name:
            weight.fill_(surface_log_odds)
        else:
            weight.zero_()
true_probs = reading_log_probs().exp().detach()
assert abs(float(true_probs[surface_index]) - TRUE_PREFERENCE) < 1e-6

# Simulate: each trial draws a scenario, a reading from the chart's
# distribution, and a judgment from that reading's truth value.
torch.manual_seed(0)
N_TRIALS = 800
scenario = torch.randint(0, 2, (N_TRIALS,))
reading = torch.multinomial(true_probs, N_TRIALS, replacement=True)
p_true = torch.where(truth[scenario, reading] > 0, 1 - EPSILON, EPSILON)
judgment = torch.bernoulli(p_true)
```

The fit starts from zero weights and maximizes the marginal likelihood
of the judgments, summing over the readings in the chart.

\[
\sum_n \log \sum_r p(r \mid s)\, P(y_n \mid r, c_n)
\]

Both readings have the same truth value in scenario B, so those trials
contribute a constant, and the maximum likelihood estimate has a closed
form in the mean judgment \(\bar{y}_A\) of scenario A, namely
\((\bar{y}_A - \epsilon) / (1 - 2\epsilon)\).

```python
# Fit: the likelihood of a judgment marginalizes the reading through
# the chart, p(y | s, scenario) = sum_r p(r | s) p(y | r, scenario).
with torch.no_grad():
    for p in ded.parameters():
        p.zero_()
judge = torch.where(truth > 0, 1 - EPSILON, EPSILON)          # p(y = 1 | scenario, r)
p_y_given_r = torch.where(judgment[:, None] > 0, judge[scenario], 1 - judge[scenario])
optim = torch.optim.Adam(list(ded.parameters()), lr=0.05)
for step in range(400):
    optim.zero_grad()
    log_marginal = torch.logsumexp(reading_log_probs() + p_y_given_r.log(), dim=1)
    (-log_marginal.sum()).backward()
    optim.step()
fitted = float(reading_log_probs().exp()[surface_index].detach())

# Only scenario A separates the readings; its closed-form maximum
# likelihood estimate is (mean judgment - EPSILON) / (1 - 2 EPSILON).
in_a = scenario == 0
closed_form = (float(judgment[in_a].mean()) - EPSILON) / (1 - 2 * EPSILON)
print(f"p(surface): true {TRUE_PREFERENCE}, fitted {fitted:.3f}, closed form {closed_form:.3f}")
assert abs(fitted - closed_form) < 0.01
assert abs(fitted - TRUE_PREFERENCE) < 0.1
```

The fitted preference for the surface reading is \(0.775\), which
matches the closed-form estimate to three decimal places. With about
400 trials in scenario A, the standard error of that estimate is about
\(0.03\), so for this seed the fit lies about two and a half standard
errors above the generating value of \(0.7\).

## Categorical perspective

`Cont` is the
[continuation monad](https://ncatlab.org/nlab/show/continuation+monad)
with result type \(t\). Its unit is the lifting \(c \mapsto \lambda
k.\,k(c)\), and `map_obj` is its action on a function. The monad is not
[commutative](https://ncatlab.org/nlab/show/commutative+monad): applying
a computation of a function to a computation of an argument depends on
which computation runs first. The rules `surface` and `inverse` are
these two orders of application, each followed by evaluation at the
identity continuation.

## Discussion

Barker's two continuized clause rules become two chart rules, and the
readings that his grammar assigns to *Every man saw a woman* become two
goal items whose normal forms match (17c) and its surface counterpart.
Since each rule carries a weight, the preference between the readings is
a parameter that judgment data can constrain. The judgments here are
simulated, though, so the fit shows only that the preference is
identifiable from scenarios that separate the readings.

The fragment is narrower than the paper's grammar in three respects.
First, it continuizes quantified noun phrases in the subject and object
positions of a transitive clause, whereas Barker's schema (his §5)
continuizes an arbitrary grammar. Second, its determiners are
uninterpreted constants, whereas Barker states their truth conditions in
terms of continuations. Third, it does not cover the scope islands and
generalized coordination that Barker analyzes in his §3 and §4.

The directional categories relate this fragment to the
[type-logical example](type-logical.md). The
[`grammars/tlg`](https://github.com/quivers-dev/tlg/blob/main/tlg.qvr.md#application-and-composition)
package takes its application rules from the signatures of the
[`grammars/categorial`](https://github.com/quivers-dev/categorial/blob/main/categorial.qvr.md#building-a-deduction)
package, which likewise distinguish the side on which a functor finds
its argument. The logical forms that `reading` returns could also serve
as premises for a prover of the kind in
[Montague NLI](montague-nli.md), which instead builds its logical forms
in normal form within the chart.
