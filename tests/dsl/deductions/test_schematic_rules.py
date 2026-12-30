"""Rules whose conclusions use variables no premise binds.

Such a variable is schematic: the rule stands for its instances at every
term of the variable's sort, and certificate search represents those
instances by items with metavariables, which later unification fixes. These
tests check the verdicts and certificates of that search, the instance the
certificate records for a metavariable the goal leaves open, the occurs
check and variance, the limits, and every static refusal, each with its
diagnostic.
"""

from __future__ import annotations

import didactic.api as dx
import pytest

from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl import loads
from quivers.qiec._schematic_search import Unifier
from quivers.qiec.foreign import DeductionWitness
from quivers.qiec.rules import Ground, RulePresentation
from quivers.qiec.types import IndexSum, IndexVariable
from quivers.testing.runner import check_module
from tests._qvr_outcomes import qvr_outcomes

SOURCE = """import std.semiring

object Domain : FinSet 1

# The left rule for a universal quantifier, reduced to its shape: the
# instance is a term the premise does not determine, and the axiom fixes it.
deduction G[W = std.semiring.Boolean] : Domain -> Domain [start=done]
    atoms need, done, all, goal, c, d
    constructor pred : Item -> Item
    rule specialize : need(all, goal) |- need(pred(T), goal)
    rule axiom : need(pred(c), goal) |- done(all, goal)

interpret instance : G -> G.Item
    rule specialize = specialized
    rule axiom = passed
    axiom fact = given

define specialized(t : G.Item, premise : G.Item) : G.Item !{} =
    return t

define passed(premise : G.Item) : G.Item !{} =
    return premise

define given(item : G.Item) : G.Item !{} =
    return item

define facts() : G.WeightedItems !{} =
    return G.weighted_cons(G.need(G.all, G.goal), true, G.weighted_nil)

define verdict(result : G.WitnessResult) : String !{} =
    case result
        G.WitnessResult.Proved(_) =>
            return "proved"
        G.WitnessResult.Refuted =>
            return "refuted"
        G.WitnessResult.Incomplete(_) =>
            return "incomplete"
        _ =>
            return "invalid"

define search(facts : G.WeightedItems, goal : G.Item) : String !{} =
    let result <- G.Certificate.search(facts, goal, 100, 10000, G.SearchOrder.Earliest)
    verdict(result)

define replayed() : String !{} =
    let fs <- facts()
    let result <- G.Certificate.search(fs, G.done(G.all, G.goal), 100, 10000, G.SearchOrder.Earliest)
    case result
        G.WitnessResult.Proved(proof) =>
            let checked <- G.Certificate.check(fs, G.done(G.all, G.goal), proof)
            case checked
                G.WitnessResult.Valid =>
                    return "valid"
                _ =>
                    return "invalid"
        _ =>
            return "unproved"

define chosen() : G.Item !{} =
    let fs <- facts()
    let result <- G.Certificate.search(fs, G.done(G.all, G.goal), 100, 10000, G.SearchOrder.Earliest)
    case result
        G.WitnessResult.Proved(proof) =>
            instance(proof)
        _ =>
            return G.d

define stepped() : String !{} =
    let premise = G.need(G.all, G.goal)
    let result <- G.Certificate.check_step(G.need(G.pred(G.d), G.goal), "specialize", [premise])
    case result
        G.WitnessResult.Valid =>
            return "valid"
        _ =>
            return "invalid"

test "a rule may choose an instance" =
    let fs = facts()
    let found = search(fs, G.done(G.all, G.goal))
    expect found == "proved"

test "the certificate of a chosen instance replays" =
    let found = replayed()
    expect found == "valid"

test "the certificate records the instance unification chose" =
    let found = chosen()
    let shown = G.show(found)
    expect shown == "c"

test "one step of a schematic rule replays at any instance" =
    let found = stepped()
    expect found == "valid"

test "a goal no instance reaches is refuted" =
    let fs = facts()
    let found = search(fs, G.done(G.goal, G.all))
    expect found == "refuted"

test "without the fact nothing is derived" =
    let found = search(G.weighted_nil, G.done(G.all, G.goal))
    expect found == "refuted"

# The occurs check: no term is f of itself, so `same` never applies, and
# variance keeps the closure finite.
deduction H[W = std.semiring.Boolean] : Domain -> Domain [start=bad]
    atoms start, bad, hole, ok
    constructor eq : Item, Item -> Item
    constructor f : Item -> Item
    constructor any : Item -> Item
    rule loop : start |- eq(T, f(T))
    rule same : eq(X, X) |- bad
    rule fresh : start |- any(T)
    rule again : any(X) |- any(Y)
    rule pick : any(hole) |- ok

define h_facts() : H.WeightedItems !{} =
    return H.weighted_cons(H.start, true, H.weighted_nil)

define h_search(goal : H.Item, items : Int, work : Int) : String !{} =
    let fs <- h_facts()
    let result <- H.Certificate.search(fs, goal, items, work, H.SearchOrder.Earliest)
    case result
        H.WitnessResult.Proved(_) =>
            return "proved"
        H.WitnessResult.Refuted =>
            return "refuted"
        H.WitnessResult.Incomplete(_) =>
            return "incomplete"
        _ =>
            return "invalid"

test "the occurs check refutes a cyclic instance" =
    let found = h_search(H.bad, 100, 10000)
    expect found == "refuted"

test "an open item has every instance" =
    let found = h_search(H.any(H.f(H.hole)), 100, 10000)
    expect found == "proved"

test "an instance that unification fixes is proved" =
    let found = h_search(H.ok, 100, 10000)
    expect found == "proved"

# An infinite closure up to variance: `grow` makes ever deeper open items.
deduction K[W = std.semiring.Boolean] : Domain -> Domain [start=never]
    atoms start, never
    constructor s : Item -> Item
    constructor any : Item -> Item
    constructor at : Item -> Item
    rule fresh : start |- any(T)
    rule grow : any(X) |- any(s(X))
    rule zero : start |- at(start)
    rule next : at(X) |- at(s(X))

# `at` of twenty steps needs its nineteen predecessors and `start`.
define far(n : Int) : K.Item !{} =
    if n <= 0 then
        return K.start
    else
        let below <- far(n - 1)
        return K.s(below)

define k_search(goal : K.Item, items : Int, work : Int) : String !{} =
    let fs = K.weighted_cons(K.start, true, K.weighted_nil)
    let result <- K.Certificate.search(fs, goal, items, work, K.SearchOrder.Earliest)
    case result
        K.WitnessResult.Proved(_) =>
            return "proved"
        K.WitnessResult.Refuted =>
            return "refuted"
        K.WitnessResult.Incomplete(_) =>
            return "incomplete"
        _ =>
            return "other"

test "a limit refutes no goal that more items prove" =
    let steps = far(20)
    let few = k_search(K.at(steps), 20, 100000)
    let more = k_search(K.at(steps), 200, 100000)
    expect few == "incomplete"
    expect more == "proved"

# No rule concludes `never`. The model needs work of its own to show it.
test "a limit on an infinite closure refutes a goal no rule concludes" =
    let few = k_search(K.never, 20, 100000)
    let short = k_search(K.never, 100000, 200)
    expect few == "refuted"
    expect short == "incomplete"
"""

TITLES = (
    "a rule may choose an instance",
    "the certificate of a chosen instance replays",
    "the certificate records the instance unification chose",
    "one step of a schematic rule replays at any instance",
    "a goal no instance reaches is refuted",
    "without the fact nothing is derived",
    "the occurs check refutes a cyclic instance",
    "an open item has every instance",
    "an instance that unification fixes is proved",
    "a limit refutes no goal that more items prove",
    "a limit on an infinite closure refutes a goal no rule concludes",
)


def _outcomes(source: str) -> dict[str, str]:
    """Each test's outcome in a source, by title."""
    flat = interpret_source(source, loader=MappingLoader({}))
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    checked = check_module(expansion.module, "main.qvr")
    return qvr_outcomes(checked, expansion.module.tests)


def test_schematic_rules_are_searched_by_unification():
    assert _outcomes(SOURCE) == dict.fromkeys(TITLES, "passed")


def test_dropping_the_occurs_check_is_caught(monkeypatch: pytest.MonkeyPatch):
    """Mutation caught: a unifier that binds ``T`` to ``f(T)``.

    The refutation of ``bad`` rests on ``same`` never applying to
    ``eq(T, f(T))``. Without the occurs check the cyclic binding is made,
    and the test no longer passes.
    """

    def never(self: Unifier, number: int, term: Ground) -> bool:
        return False

    monkeypatch.setattr(Unifier, "occurs", never)
    outcomes = _outcomes(SOURCE)
    assert outcomes["the occurs check refutes a cyclic instance"] != "passed"


BASE = """import std.semiring

object Domain : FinSet 1

{declarations}
deduction D[W = std.semiring.{semiring}] : Domain -> Domain [start=done{options}]
    atoms need, done, a, b
{body}
"""


def _source(
    body: str,
    *,
    semiring: str = "Boolean",
    options: str = "",
    declarations: str = "",
    program: str = "",
) -> str:
    return (
        BASE.format(
            body=body, semiring=semiring, options=options, declarations=declarations
        )
        + program
    )


@pytest.mark.parametrize(
    ("source", "message"),
    (
        (
            _source(
                "    rule loose : need(a) |- need(T)\n",
                semiring="Counting",
            ),
            "rule 'loose' concludes with 'T', which no premise binds; a schematic "
            "rule stands for infinitely many ground instances, so only the "
            "Boolean semiring gives it a meaning",
        ),
        (
            _source("    rule loose : need(a) |- need(T)\n", options=", depth=3"),
            "rule 'loose' concludes with 'T', which no premise binds; the depth "
            "bound is checked when an item is concluded, and instantiating a "
            "schematic variable later deepens it",
        ),
        (
            _source(
                "    constructor count : Nat -> Item\n"
                "    rule loose : need(a) |- count(N)\n"
            ),
            "the conclusion of 'loose' uses the number 'N', which no premise "
            "binds; a schematic variable must be a term",
        ),
        (
            _source(
                "    rule loose : need(a) |- need(T)\n"
                "    rule guarded : need(X), need(Y) |- done when X != Y\n",
            ),
            "the side condition of 'guarded' reads 'X', which a premise may "
            "bind to a term a schematic rule left open",
        ),
        (
            _source(
                "    rule loose : need(a) |- need(T)\n",
                program=(
                    "\ndefine charted(facts : D.WeightedItems) : D.WeightedItems !{} =\n"
                    "    D.closure(facts)\n"
                ),
            ),
            "deduction 'D' cannot provide 'D.closure': rule 'loose' concludes "
            "with 'T', which no premise binds; a chart holds ground items",
        ),
        (
            _source(
                "    constructor wrap : Stream -> Item\n"
                "    rule loose : need(a) |- wrap(T)\n",
                declarations=(
                    "family Stream : Type\n"
                    "    constructor Next : Int, Stream -> Stream\n\n"
                ),
            ),
            "rule 'loose' concludes with 'T', which no premise binds, at Stream, "
            "which has no closed term",
        ),
    ),
    ids=(
        "weighted",
        "depth",
        "number",
        "guard",
        "chart",
        "uninhabited",
    ),
)
def test_a_schematic_rule_outside_what_search_decides_is_refused(
    source: str, message: str
):
    with pytest.raises(QiecDiagnosticError) as raised:
        _outcomes(source)
    assert message in " ".join(str(raised.value).split())


ARITHMETIC = _source(
    "    constructor num : Nat -> Item\n"
    "    constructor box : Item -> Item\n"
    "    constructor at : Nat -> Item\n"
    "    rule loose : need(a) |- box(T)\n"
    "    rule next : box(num(N)) |- at(N)\n",
    program=(
        "\ndefine query() : D.WitnessResult !{} =\n"
        "    D.Certificate.search(D.weighted_nil, D.done, 10, 100, D.SearchOrder.Earliest)\n"
    ),
)


def test_arithmetic_on_an_open_variable_is_refused():
    """The kernel refuses ``N + 1`` where ``N`` may be a metavariable.

    ``loose`` leaves the argument of ``box`` open, so ``next`` may bind
    ``N`` to a metavariable, and a sum on it cannot be evaluated. The same
    presentation without the sum is accepted.

    Mutation caught: a groundness analysis that ignores index sums.
    """
    module = loads(ARITHMETIC).qiec
    assert module is not None
    presentation = next(
        handler.foreign.presentation
        for handler in module.handlers
        if isinstance(handler.foreign, DeductionWitness)
    )
    assert isinstance(presentation, RulePresentation)
    rule = next(rule for rule in presentation.rules if rule.name == "next")
    (argument,) = rule.conclusion.arguments
    assert isinstance(argument, IndexVariable)
    summed = rule.with_(
        conclusion=rule.conclusion.with_(
            arguments=(IndexSum(terms=(argument,), constant=1),)
        )
    )
    with pytest.raises(dx.ValidationError) as raised:
        presentation.with_(
            rules=tuple(
                summed if item.name == "next" else item for item in presentation.rules
            )
        )
    assert (
        "rule 'next' does arithmetic on 'N', which may be a term a schematic "
        "rule left open; arithmetic is decided on numbers only"
    ) in str(raised.value)


def laws(theory: str) -> str:
    """A deduction whose open hypothesis the use rule reads in the other order.

    Parameters
    ----------
    theory : str
        ``NL`` or ``NLP``, the theory the view reads.

    Returns
    -------
    str
        The program: under ``NLP`` exchange lets ``use`` find the open
        hypothesis on the right; under ``NL`` nothing does.
    """
    return f"""import std.semiring

theory NL
    sorts Structure
    operations
        fork : Structure, Structure -> Structure

theory NLP
    include NL
    equations
        exchange : fork(x, y) = fork(y, x)

family Formula : Type
    constructor Atom : Int -> Formula
    constructor Arrow : Formula, Formula -> Formula

deduction signature Base
    atoms plain, start, done
    constructor fork : Item, Item, Item -> Item
    constructor hyp : Formula -> Item
    constructor need : Item, Formula -> Item

view plain_view : {theory} -> Base
    Structure => Item
    fork(x, y) => fork(plain, x, y)

object Domain : FinSet 1

deduction D[W = std.semiring.Boolean] : Domain -> Domain [start=done]
    extends Base, plain_view
    rule loose : start |- need(fork(plain, hyp(A), hyp(Atom(1))), Atom(2))
    rule use : need(fork(plain, hyp(Atom(1)), hyp(Arrow(Atom(1), C))), C) |- done

define found() : String !{{}} =
    let facts = D.weighted_cons(D.start, true, D.weighted_nil)
    let result <- D.Certificate.search(facts, D.done, 100, 10000, D.SearchOrder.Earliest)
    case result
        D.WitnessResult.Proved(proof) =>
            let checked <- D.Certificate.check(facts, D.done, proof)
            case checked
                D.WitnessResult.Valid =>
                    return "valid"
                _ =>
                    return "invalid"
        D.WitnessResult.Refuted =>
            return "refuted"
        _ =>
            return "other"

test "a schematic formula is unified under the laws" =
    let shown = found()
    expect shown == "{"valid" if theory == "NLP" else "refuted"}"
"""


@pytest.mark.parametrize("theory", ("NL", "NLP"))
def test_a_stratified_schematic_rule_is_searched_modulo_the_laws(theory: str):
    """Exchange, and only exchange, lets ``use`` unify with the open item.

    The open hypothesis is written first and read second, so the closure
    proves ``done`` exactly when the laws are taken into account; the
    certificate it returns replays, conversions included.
    """
    assert _outcomes(laws(theory)) == {
        "a schematic formula is unified under the laws": "passed"
    }


def test_a_schematic_item_under_the_laws_is_refused():
    changed = laws("NLP").replace(
        "    rule use :",
        "    rule spill : start |- need(Y, Atom(2))\n    rule use :",
    )
    with pytest.raises(QiecDiagnosticError) as raised:
        _outcomes(changed)
    assert (
        "rule 'spill' concludes with 'Y', which no premise binds, at D.Item, "
        "which the structural laws of 'plain_view' rewrite or contain"
    ) in " ".join(str(raised.value).split())


def two_open(theory: str) -> str:
    """The deduction of `laws` with two schematic formulas in one context.

    Parameters
    ----------
    theory : str
        ``NL`` or ``NLP``.

    Returns
    -------
    str
        The program: ``loose`` leaves ``A`` and ``B`` open in a fork that
        ``use`` reads in the other order, so the unifiers of the two open
        hypotheses against the swapped fork are needed.
    """
    return (
        laws(theory)
        .replace(
            "rule loose : start |- need(fork(plain, hyp(A), hyp(Atom(1))), Atom(2))",
            "rule loose : start |- need(fork(plain, hyp(A), hyp(Arrow(B, Atom(2)))), "
            "Atom(2))",
        )
        .replace(
            "rule use : need(fork(plain, hyp(Atom(1)), hyp(Arrow(Atom(1), C))), C) "
            "|- done",
            "rule use : need(fork(plain, hyp(Arrow(Atom(1), C)), hyp(Atom(1))), C) "
            "|- done",
        )
    )


@pytest.mark.parametrize("theory", ("NL", "NLP"))
def test_two_schematic_items_in_one_context_unify_modulo_the_laws(theory: str):
    """Under exchange the fork's two open hypotheses meet ``use`` swapped,
    ``A`` taking ``Atom(1)`` and ``B`` taking ``Atom(1)`` too, and the
    certificate replays; in the written order ``Arrow(B, Atom(2))`` meets
    ``Atom(1)``, so without exchange nothing proves ``done``.

    Mutation caught: a unification modulo the laws that tries only the
    written order of a class's members refutes under ``NLP``.
    """
    source = two_open(theory)
    assert "hyp(Arrow(B, Atom(2)))" in source
    assert "hyp(Arrow(Atom(1), C)), hyp(Atom(1))" in source
    assert _outcomes(source) == {
        "a schematic formula is unified under the laws": "passed"
    }
