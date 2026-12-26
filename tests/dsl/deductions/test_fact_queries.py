"""The goals and closure of a chart deduction settled over weighted facts."""

import pytest

from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.testing.runner import TestResult, check_module, run_test
from tests._qvr_outcomes import qvr_outcomes

STEPS = """import std.semiring

object Domain : FinSet 1

deduction G[W = std.semiring.Boolean] : Domain -> Domain [start=done]
    atoms need, done, a, b, c
    rule left : need(a) |- need(b)
    rule right : need(a) |- need(c)
    rule finish : need(b) |- done(a)

define holds(rows : G.WeightedItems, wanted : G.Item) : Bool !{} =
    case rows
        G.weighted_nil =>
            return false
        G.weighted_cons(item, weight, tail) =>
            let same = item == wanted
            if same then
                return weight
            else
                holds(tail, wanted)

define size(rows : G.WeightedItems) : Int !{} =
    case rows
        G.weighted_nil =>
            return 0
        G.weighted_cons(_, _, tail) =>
            let rest <- size(tail)
            return rest + 1

define request() : G.WeightedItems !{} =
    return G.weighted_cons(G.need(G.a), true, G.weighted_nil)

define goals() : G.WeightedItems !{} =
    let facts <- request()
    G.goals(facts)

define closure() : G.WeightedItems !{} =
    let facts <- request()
    G.closure(facts)

define closed_size() : Int !{} =
    let rows <- closure()
    size(rows)

define goal_size() : Int !{} =
    let rows <- goals()
    size(rows)

define in_closure(wanted : G.Item) : Bool !{} =
    let rows <- closure()
    holds(rows, wanted)

define in_goals(wanted : G.Item) : Bool !{} =
    let rows <- goals()
    holds(rows, wanted)

define empty_size() : Int !{} =
    let rows <- G.closure(G.weighted_nil)
    size(rows)

test "the goals of a request are its derived start items" =
    expect in_goals(G.done(G.a))
    expect goal_size() == 1

test "the closure lists every derived item once" =
    expect in_closure(G.need(G.a))
    expect in_closure(G.need(G.b))
    expect in_closure(G.need(G.c))
    expect in_closure(G.done(G.a))
    expect closed_size() == 4

test "an underived item is not listed" =
    expect not in_closure(G.done(G.b))
    expect not in_goals(G.need(G.b))

test "no facts derive nothing" =
    expect empty_size() == 0
"""

COSTS = """import std.semiring

object Domain : FinSet 1

deduction G[W = std.semiring.Tropical] : Domain -> Domain [start=done]
    atoms at, done, a, b, c
    rule direct : at(a) |- at(c)
    rule via : at(b) |- at(c)
    rule finish : at(c) |- done(c)

define cost(rows : G.WeightedItems, wanted : G.Item) : Real !{} =
    case rows
        G.weighted_nil =>
            return 1000.0
        G.weighted_cons(item, weight, tail) =>
            let same = item == wanted
            if same then
                return weight
            else
                cost(tail, wanted)

define reach() : Real !{} =
    let facts = G.weighted_cons(G.at(G.a), 5.0, G.weighted_cons(G.at(G.b), 2.0, G.weighted_nil))
    let rows <- G.closure(facts)
    cost(rows, G.done(G.c))

test "the closure carries the cheapest derivation's weight" [numbers=float64] =
    expect reach() == 2.0 within 0.0
"""

LEXICAL = """import std.semiring

object Token : FinSet 2

deduction G[Weight = std.semiring.Boolean] : Token -> Token [start=accepted]
    atoms span, S, permit, accepted, word
    rule finish : span(I, J, S), permit(I) |- accepted(I, J)
    lexicon
        "word" : S = word

define size(rows : G.WeightedItems) : Int !{} =
    case rows
        G.weighted_nil =>
            return 0
        G.weighted_cons(_, _, tail) =>
            let rest <- size(tail)
            return rest + 1

define listed(tokens : String[Fin 1]) : Int !{} =
    let facts = G.weighted_cons(G.permit(0), true, G.weighted_nil)
    let rows <- G.closure(tokens, facts)
    size(rows)

define goal_count(tokens : String[Fin 1]) : Int !{} =
    let facts = G.weighted_cons(G.permit(0), true, G.weighted_nil)
    let rows <- G.goals(tokens, facts)
    size(rows)

test "a lexical closure lists the sentence's spans, the facts and the goals" =
    expect listed(["word"]) == 3
    expect goal_count(["word"]) == 1
"""


def _outcomes(source: str) -> dict[str, str]:
    """Each test's outcome in a source, by title."""
    flat = interpret_source(source, loader=MappingLoader({}))
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    checked = check_module(expansion.module, "main.qvr")
    return qvr_outcomes(checked, expansion.module.tests)


@pytest.mark.parametrize(
    ("source", "count"), ((STEPS, 4), (COSTS, 1), (LEXICAL, 1)), ids=str
)
def test_fact_queries(source: str, count: int):
    outcomes = _outcomes(source)
    assert outcomes == dict.fromkeys(outcomes, "passed")
    assert len(outcomes) == count


EXACT_ZERO = (
    COSTS.split("define reach()")[0]
    + """define raised() : Real !{} =
    let none <- G.W.zero()
    G.W.plus(none, 2.0)

test "the zero meets a rational" =
    expect raised() == 2.0 exactly
"""
)


def _single_result(source: str) -> TestResult:
    """Run a source's one test.

    Parameters
    ----------
    source
        A module that declares one test.

    Returns
    -------
    TestResult
        What the test's run reports.
    """
    flat = interpret_source(source, loader=MappingLoader({}))
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    checked = check_module(expansion.module, "main.qvr")
    (test,) = expansion.module.tests
    return run_test(checked, test)


def test_the_tropical_zero_is_the_identity_for_minimum_in_an_exact_run():
    assert _single_result(EXACT_ZERO).status == "passed"


def test_an_exact_closure_never_adds_the_zero():
    """The chart adds only the weights of derivations, so an exact run
    settles a tropical closure at the rational least cost."""
    exact = COSTS.replace(
        " [numbers=float64] =\n    expect reach() == 2.0 within 0.0",
        " =\n    expect reach() == 2.0 exactly",
    )
    assert exact != COSTS
    assert _single_result(exact).status == "passed"


def test_a_deduction_without_a_lexicon_reads_no_sentence():
    source = STEPS.replace("    G.goals(facts)\n", '    G.goals(["a"], facts)\n')
    with pytest.raises(QiecDiagnosticError) as error:
        _outcomes(source)
    assert "call to 'G.goals' passes 2 argument(s); the declaration takes 1" in str(
        error.value
    )


def test_an_expectation_cannot_subtract_the_tropical_zero_from_itself():
    text = EXACT_ZERO.replace("G.W.plus(none, 2.0)", "return none").replace(
        "raised() == 2.0", "raised() - raised() == 0.0"
    )
    result = _single_result(text)
    assert result.status == "error"
    assert "equal infinities" in result.message
