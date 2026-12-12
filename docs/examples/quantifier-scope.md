# Quantifier Scope

## Overview

Can *Every man saw a woman* be true if each man saw a different woman? This
scenario can make the surface reading true ($\forall\exists$). The inverse
reading ($\exists\forall$) requires a woman whom all the men saw. Barker
derives the inverse reading in (17c) and obtains the surface reading by
giving the subject's continuation computation priority over the verb
phrase's in (18b). [Barker (2002), §§2.3–2.4](https://cb125.github.io/Papers/barker-continuations.pdf)

The chart derives both readings from a shared lexicon. We check the logical
forms and evaluate them in a scenario where they differ in truth value. We
then use the same construction with *Every linguist admires some model* to
estimate a reading preference from simulated truth-value judgments.

## QVR source

The manifest exposes the root module and declares the CCG package dependency.

```toml
--8<-- "docs/examples/source/quantifier_scope/qvr.toml"
```

The continuations module defines the category `Cont(NP)` and the rules
that combine two quantified arguments.

```qvr
--8<-- "docs/examples/source/quantifier_scope/quantifier_scope/continuations.qvr"
```

The lexicon module states the categories and meanings of the words.

```qvr
--8<-- "docs/examples/source/quantifier_scope/quantifier_scope/words.qvr"
```

The root module inherits application and quotation from `ccg.semantics`.
For instance, forward application combines *every* with *man* and builds
`App(every_q, man_p)` as the meaning of the quantified noun phrase.
[CCG 0.2.0, ccg.semantics, Extending the chart](https://quivers.dev/packages/?package=at%3A%2F%2Fdid%3Aplc%3Af5ikyd5ukm7tugfwrqb5mbpq%2Fdev.quivers.package.package%2Fccg&version=0.2.0&module=ccg.semantics#qvr-doc-extending-the-chart)

<!-- compile: false, because this rule is part of the Application signature in ccg.semantics -->
```qvr
    rule forward_application : span(I, K, Fwd(X, Y), F), span(K, J, Y, A) |- span(I, J, X, App(F, A))
```

```qvr
--8<-- "docs/examples/source/quantifier_scope/quantifier_scope.qvr"
```

## Understanding the model

A generalized quantifier denotes a function from properties to truth
values, of type $(e \to t) \to t$. In continuation terms, the property is
what the rest of the sentence would do with an individual. With
$\mathrm{Cont}(A) = (A \to t) \to t$, the determiner maps a noun of type
$e \to t$ to a computation of type $\mathrm{Cont}(e)$. Proper names denote
individuals, and verbs have their usual predicate types. Quantified noun
phrases introduce continuations.

With a single quantifier we can pass the rest of the clause directly to its
computation. For instance, *Every linguist sleeps* denotes
$\mathsf{every}(\mathsf{linguist})(\mathsf{sleep})$. With two quantifiers we
can give either computation priority. When the subject comes first, the
choice of object can depend on the individual bound by the subject. In the
reverse order, a single object serves as the witness across the subjects.

| Reading of *Every man saw a woman* | Truth condition |
| --- | --- |
| Subject first | $\forall x\,[\mathsf{man}(x) \to \exists y\,(\mathsf{woman}(y) \wedge \mathsf{saw}(x,y))]$ |
| Object first | $\exists y\,[\mathsf{woman}(y) \wedge \forall x\,(\mathsf{man}(x) \to \mathsf{saw}(x,y))]$ |

## Walkthrough

Forward application combines a determiner with a noun to produce
`Cont(NP)`. The remaining rules determine when that computation can take
another constituent as its continuation.

| Rule | Operation |
|---|---|
| `map_obj` | Map the verb meaning $F$ over an object computation $G$, giving $\lambda k.\,G(\lambda y.\,k(F(y)))$. |
| `lower_s` | Pass a pure verb phrase meaning $F$ to a quantified subject $G$, giving $G(F)$. |
| `lower_o` | Apply the verb phrase computation to a pure subject meaning and lower the result. |
| `surface` | Sequence the subject computation before the verb phrase computation and lower the result. |
| `inverse` | Sequence the verb phrase computation before the subject computation and lower the result. |

Write the subject computation as $H$ and the verb phrase computation as
$\lambda k.\,G(\lambda y.\,k(F(y)))$. Lowering with the identity
continuation gives $H(\lambda x.\,G(\lambda y.\,F(y)(x)))$ in the surface
rule and $G(\lambda y.\,H(\lambda x.\,F(y)(x)))$ in the inverse rule.
To recover those normal forms, `reading` quotes the chart items and
reduces the application of each abstraction to its argument.

An explicit rule for the applicative unit would add a second derivation of
the reading that `lower_s` already derives, since
$\mathrm{pure}\,f \circledast x = \mathrm{map}\,f\,x$. The test below uses
unit weights, so a goal item with log weight zero has one derivation. The
`depth=4` bound accommodates the categories of this lexicon.

Both slash constructors take the result before the argument. In Lambek
notation, `Fwd(A, B)` is $A/B$ and `Bwd(A, B)` is $B\backslash A$. The
latter is written $A\backslash B$ in CCG. [CCG example](ccg.md)

The constants `every_q` and `some_q` take a restrictor and a scope, and
`admire_p` takes its object before its subject. `Lam` binds variables in
a rule conclusion, which quotation represents using de Bruijn indices.

`fit_scope` calls `QScope.run(sentence)`. The call infers the token
extent from `sentence` and returns the chart's goal log weight, the
log-sum over both readings for a doubly quantified sentence. The judgment
model below uses the individual readings and their weights from the agenda.

## Try it

### Check the logical forms of the readings

Run `qvr lock` and `qvr fetch` in `docs/examples/source/quantifier_scope`
with Quivers 0.88 and the `layers` extra installed. Run the Python blocks
from the repository root.

The first block normalizes each full-sentence reading and compares it to an
independently constructed term. The three doubly quantified sentences each
have two readings, and the other four have one apiece. In the closed terms,
de Bruijn index zero refers to the innermost binder.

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
var = lambda index: ("BoundVar", index)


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
        return 0 <= term[1] < depth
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

The second block evaluates the readings in finite models. The test for
Barker's sentence gives each man a different woman
whom he saw. We also check all sixteen admiration relations between two
linguists and two models. Some make the surface reading true and the inverse
reading false, though the inverse reading entails the surface reading.

```python
def denote(term, model, env=()):
    """Interpret a logical form in a finite model."""
    tag = term[0]
    if tag == "Const":
        return model[term[1]]
    if tag == "BoundVar":
        return env[term[1]]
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

### A judgment model over readings

A listener hears the sentence in a scenario, resolves its scope, and
reports whether the sentence is true. The report is wrong with probability
$\epsilon$. The probability of reading $r$ is
$p(r \mid s) = \alpha[\mathrm{S}, \phi_r] / \sum_{r'} \alpha[\mathrm{S}, \phi_{r'}]$,
the weight of its chart item divided by the sum over readings.

In scenario A, each linguist admires a different model, and only the
surface reading is true. Both readings are true in scenario B, where
all the linguists admire the same model. We set the chart's weights to
give the surface reading probability $0.7$ and simulate $800$ trials.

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

The fit starts from zero weights and maximizes
$\sum_n \log \sum_r p(r \mid s)\, p(y_n \mid r, \text{scenario}_n)$,
summing over the readings in the chart. Since both readings have the
same truth value in scenario B, those trials contribute a constant to
the likelihood. The fitted preference matches the closed-form estimate
based on scenario A and lies within $0.1$ of the generating preference.
With $400$ trials in scenario A, the standard error is about $0.03$.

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

## Categorical perspective

The continuation monad is noncommutative, so evaluating its computations in
different orders can yield different results. The two clause rules apply
the function computation to the argument computation in the two orders,
then run the result with the identity continuation. A LogProb chart sums the
weights of both derivations. Dividing the weight of each reading by this sum
gives the conditional distribution used in the fit.

## Connections

Both this fragment and the type-logical grammar distinguish which side
of a functor its argument occurs on. The type-logical package inherits its
application rules from the shared categorial signatures.
[Categorial categories and rule signatures](https://quivers.dev/packages/?package=at%3A%2F%2Fdid%3Aplc%3Af5ikyd5ukm7tugfwrqb5mbpq%2Fdev.quivers.package.package%2Fcategorial&version=0.2.0&module=categorial#qvr-doc-what-do-two-categorial-grammars-share)
[Type-logical application and composition](https://quivers.dev/packages/?package=at%3A%2F%2Fdid%3Aplc%3Af5ikyd5ukm7tugfwrqb5mbpq%2Fdev.quivers.package.package%2Ftlg&version=0.2.0&module=tlg#qvr-doc-application-and-composition)
[Type-logical gallery example](type-logical.md)

A prover can use logical forms like these given rules for their quantifiers
and relations. [Montague NLI](montague-nli.md)
