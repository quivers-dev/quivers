"""Rules without premises whose conclusion computes a value.

Such a rule has one instance, whose binding holds what its conclusion
computes. The calculus below concludes its first item from a computation and
the rest from that item, and each expected answer is worked out by hand:

- ``double(3)`` is 6, so `start` concludes ``n(6)`` and no other ``n``;
- `never` would conclude ``n(10)``, but ``double(1)`` is not 3;
- `next` adds one, so ``m(7)`` follows and no other ``m``;
- where `again` states ``n(5 + 1)`` as well, ``n(6)`` has two derivations of
  weight one, so its sum over derivations is 2 and so is that of ``m(7)``.

The search, the search under a budget, the closure under a schematic rule,
the packed forest and the two-pass plan each start from these rules.
"""

from __future__ import annotations

import math

import pytest
import torch

from quivers.core.algebras import LOG_PROB, MAX_PLUS, OrderPreservingSemiring
from quivers.dsl import loads
from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import interpret_source
from quivers.qiec.contracts import (
    AbsoluteLogError,
    AccuracyContract,
    Acyclic,
    Best,
    Exact,
    InterpretationId,
    JudgmentPattern,
    NoRetention,
    Numerics,
    QuerySpec,
    RequestedEvidence,
    Target,
    Weight,
)
from quivers.qiec.rules import Item, RulePresentation
from quivers.stochastic.forest import build_forest
from quivers.stochastic.planning import Plan, plan
from quivers.testing.runner import check_module
from tests._qvr_outcomes import qvr_outcomes

HEADER = """import std.semiring

object Domain : FinSet 1

define double(n : Int) : Int !{} =
    return n + n
"""

CALCULUS = """
deduction D[W = std.semiring.Boolean] : Domain -> Domain
    constructor n : Int -> Item
    constructor m : Int -> Item
    constructor pair : Int, Int -> Item
    rule start : |- n(double(3))
    rule never : |- n(double(5)) when double(1) == 3
    rule next : n(I) |- m(I + 1)
"""

#: What a search of the calculus says of a goal, with a found certificate checked.
VERDICT = """
define verdict(goal : D.Item) : String !{{}} =
    let found <- D.Certificate.search(D.weighted_nil, goal, 20, 2000{budget}, D.SearchOrder.Earliest)
    case found
        D.WitnessResult.Proved(proof) =>
            let checked <- D.Certificate.check(D.weighted_nil, goal, proof{budget})
            case checked
                D.WitnessResult.Valid =>
                    return "proved"
                _ =>
                    return "proved by an invalid certificate"
        D.WitnessResult.Refuted =>
            return "refuted"
        D.WitnessResult.Incomplete(reason) =>
            return reason
        _ =>
            return "refused"
"""

ANSWERS = """
test "answers" =
    expect verdict(D.n(6)) == "proved"
    expect verdict(D.m(7)) == "proved"
    expect verdict(D.n(3)) == "refuted"
    expect verdict(D.n(10)) == "refuted"
    expect verdict(D.m(6)) == "refuted"
"""

BUDGETED = CALCULUS.replace("m(I + 1)", "m(I + 1) #[uses = steps]")
#: No premise binds the first argument of `anything`, so no other rule computes.
SCHEMATIC = (
    CALCULUS.replace("m(I + 1)", "m(I)") + "    rule anything : |- pair(I, double(2))\n"
)

LIKE = torch.zeros((), dtype=torch.float64)


def _outcomes(text: str) -> dict[str, str]:
    """Each QVR test's outcome in a source, by title."""
    flat = interpret_source(text)
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    checked = check_module(expansion.module, "main.qvr")
    return qvr_outcomes(checked, expansion.module.tests)


@pytest.mark.parametrize(
    ("calculus", "budget"),
    [(CALCULUS, ""), (BUDGETED, ", 1")],
    ids=["search", "budgeted"],
)
def test_the_search_concludes_the_computed_item(calculus: str, budget: str) -> None:
    """It proves what follows from the computed item and refutes the rest."""
    source = HEADER + calculus + VERDICT.format(budget=budget) + ANSWERS
    assert _outcomes(source) == {"answers": "passed"}


def test_a_budget_still_bounds_what_follows() -> None:
    """At budget zero the computed item stands and the step from it is cut."""
    source = HEADER + BUDGETED + VERDICT.format(budget=", 0")
    source += (
        '\ntest "zero" =\n'
        '    expect verdict(D.n(6)) == "proved"\n'
        '    expect verdict(D.m(7)) != "proved"\n'
        '    expect verdict(D.m(7)) != "refuted"\n'
    )
    assert _outcomes(source) == {"zero": "passed"}


def test_a_schematic_rule_computes_beside_a_free_variable() -> None:
    """``pair(I, double(2))`` holds at every first argument, and only with 4."""
    source = HEADER + SCHEMATIC + VERDICT.format(budget="")
    source += (
        '\ntest "pair" =\n'
        '    expect verdict(D.m(6)) == "proved"\n'
        '    expect verdict(D.m(3)) == "refuted"\n'
        '    expect verdict(D.pair(9, 4)) == "proved"\n'
        '    expect verdict(D.pair(9, 2)) == "refuted"\n'
    )
    assert _outcomes(source) == {"pair": "passed"}


@pytest.fixture(scope="module")
def presentation() -> RulePresentation:
    """The rules of the weighted calculus, two of which conclude one item."""
    source = HEADER + CALCULUS.replace("Boolean", "LogProb").replace(
        "    rule next", "    rule again : |- n(5 + 1)\n    rule next"
    )
    found = loads(source).deductions["D"].presentation
    assert found is not None
    return found


def _item(presentation: RulePresentation, name: str, value: int) -> Item:
    """An item of the calculus."""
    family = presentation.rules[0].conclusion.family
    return Item(family=family, arguments=((name, value),))


def test_the_forest_holds_an_edge_for_each_rule(
    presentation: RulePresentation,
) -> None:
    """The two rules conclude one item, each at the value it computed."""
    forest = build_forest(presentation, [])
    first, second = _item(presentation, "n", 6), _item(presentation, "m", 7)
    assert set(forest.edges) == {first, second}
    names = {rule.id: rule.name for rule in presentation.rules}
    held = {
        names[edge.constructor]: [value for _, value in edge.binding]
        for edge in forest.edges[first]
    }
    assert held == {"start": [6], "again": [6]}
    assert [edge.premises for edge in forest.edges[second]] == [(first,)]


def _plan(
    presentation: RulePresentation,
    algebra: OrderPreservingSemiring,
    retention: NoRetention | RequestedEvidence,
    observable: Weight | Best,
) -> Plan:
    """The exact two-pass plan of the calculus for an observable."""
    return plan(
        QuerySpec(
            presentation=presentation.id,
            interpretation=InterpretationId.derive(presentation.id, "weight"),
            observable=observable,
            retention=retention,
        ),
        presentation,
        algebra,
        Acyclic(),
        AccuracyContract(
            numerics=Numerics(dtype="float64"),
            target=Target(quantity="inside mass", metric=AbsoluteLogError()),
            guarantee=Exact(),
        ),
        retention,
    )


def test_the_plan_sums_over_the_rules(presentation: RulePresentation) -> None:
    """Both items weigh two derivations of weight one."""
    evaluation = _plan(presentation, LOG_PROB, NoRetention(), Weight()).run(
        [], {}, like=LIKE
    )
    both = {_item(presentation, "n", 6), _item(presentation, "m", 7)}
    assert set(evaluation.values) == both
    for item in both:
        assert float(evaluation.values[item]) == pytest.approx(math.log(2), abs=1e-12)


def test_the_plan_keeps_the_computed_value_as_evidence(
    presentation: RulePresentation,
) -> None:
    """The evidence of an item is an edge for each rule, at the computed value."""
    first = _item(presentation, "n", 6)
    retention = RequestedEvidence(patterns=(JudgmentPattern(family=first.family),))
    evaluation = _plan(presentation, LOG_PROB, retention, Weight()).run(
        [], {}, like=LIKE
    )
    assert evaluation.evidence is not None
    names = {rule.id: rule.name for rule in presentation.rules}
    held = {
        names[edge.constructor]: [value for _, value in edge.binding]
        for edge in evaluation.evidence[first]
    }
    assert held == {"start": [6], "again": [6]}


def test_the_plan_rebuilds_a_derivation(presentation: RulePresentation) -> None:
    """A best derivation of ``m(7)`` applies `next` to a rule's own ``n(6)``."""
    chosen = _plan(presentation, MAX_PLUS, NoRetention(), Best())
    evaluation = chosen.run([], {}, like=LIKE)
    derivation = chosen.best_derivation(
        [], evaluation, _item(presentation, "m", 7), {}, like=LIKE
    )
    ids = {rule.name: rule.id for rule in presentation.rules}
    assert derivation.constructor == ids["next"]
    (premise,) = derivation.premises
    assert premise.constructor == ids["start"]
    assert premise.item == _item(presentation, "n", 6)
