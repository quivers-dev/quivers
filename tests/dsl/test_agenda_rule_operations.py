"""The agenda runs rule guards and computed rule weights.

A guard is a predicate on a rule's bound variables, evaluated when the rule
fires: a firing whose guard is false adds no hyperedge. A computed weight is
a function of the bindings whose log weight multiplies the firing's
conclusion weight. Both run on the agenda as on the reference machine, and a
rule specialized to a lazily instantiated entry or a chart lexical rule reads
its source rule's guard and weight on its own bindings and the variables the
specialization fixed.

The reference machine reports a run's goal weight and nothing else of its
chart, so the tests check each run three ways: its goal weight against the
reference machine's; its whole chart (items, weights, hyperedges, axiom occurrences
and goal items) against an oracle that takes the chart of the same grammar
without the guard and the weight, drops the hyperedges the guard refuses,
multiplies in the weight, and recomputes the inside weights of what remains;
and its gradient against the oracle's. Dropping the guard check from the
agenda makes the chart comparison fail.
"""

from __future__ import annotations

import functools
import math
from collections import Counter
from collections.abc import Callable, Mapping

import pytest
import torch

from quivers._values import HeldValue
from quivers.dsl import loads
from quivers.dsl.compiler._deduction_presentation import DeductionPresentation
from quivers.program import Program
from quivers.qiec.program_runtime import run_deduction
from quivers.qiec.rules import Rule
from quivers.stochastic.agenda import Bindings, ChartView, DeductionSystem, Item
from tests.dsl._semiring_sources import with_semiring

GRAMMAR = """object Word : FinSet 12

deduction Coord : Word -> Word [semiring=SEMIRING, start=S, depth=4]
    atoms S, NP, span, Fwd, Bwd, Lift, john, mary, sleeps, snores, and_c
    categories Arg = NP
    categories Conj = S, Bwd(Conj, Arg)
    lexical rule raise : span(I, J, NP, x) |- span(I, J, Fwd(S, Bwd(S, NP)), Lift(x)) #[mode=RULE]
    rule fwd : span(I, K, Fwd(X, Y), F), span(K, J, Y, G) |- span(I, J, X, F)OPERATIONS
    rule bwd : span(I, K, Y, G), span(K, J, Bwd(X, Y), F) |- span(I, J, X, F)
    lexicon
        "john" : NP = john #[learnable]
        "mary" : NP = mary
        "sleeps" : Bwd(S, NP) = sleeps
        "snores" : Bwd(S, NP) = snores
        "and" : ∀ X in Conj. Fwd(Bwd(X, X), X) = and_c #[learnable, instantiate=MODE]

define no_vp_coordination(i : Int, k : Int, x : Coord.Item, y : Coord.Item, f : Coord.Item, j : Int, g : Coord.Item) : Bool !{} =
    case x motive => Bool
        Coord.Bwd(result, argument) =>
            case argument motive => Bool
                Coord.Bwd(inner, outer) =>
                    return false
                _ =>
                    return true
        _ =>
            return true

define mass(i : Int, k : Int, x : Coord.Item, y : Coord.Item, f : Coord.Item, j : Int, g : Coord.Item) : LogWeight !{} =
    case x motive => LogWeight
        Coord.S =>
            if j - i == 2 then
                return weight(log(0.5))
            else
                return weight(log(0.75))
        _ =>
            return weight(log(0.25))
"""
"""Coordination beside type raising: "and" instantiated bounded or lazily,
raising compiled or applied in the chart, and ``fwd`` guarded against
verb-phrase coordination and weighted by the category and width it builds."""

GUARD = " #[guard=no_vp_coordination]"
BOTH = " #[guard=no_vp_coordination, weight=mass]"

SENTENCES = (
    "john sleeps and mary snores",
    "john sleeps and snores",
    "mary snores and john sleeps and mary snores",
    "and and",
)

REFERENCE = frozenset(SENTENCES) - {"mary snores and john sleeps and mary snores"}
"""The sentences whose goal weights the reference machine, which enumerates
derivations, also gives in test time."""

PLANS = [
    ("bounded", "compile"),
    ("lazy", "compile"),
    ("bounded", "chart"),
    ("lazy", "chart"),
]

type Edge = tuple[str, tuple[Item, ...], Item]


def _program(semiring: str, operations: str, mode: str, rule: str) -> Program:
    """The grammar under a semiring with the given operations on ``fwd``.

    Parameters
    ----------
    semiring : str
        The semiring.
    operations : str
        The options ``fwd`` takes, or empty.
    mode : str
        ``bounded`` or ``lazy``, for "and".
    rule : str
        ``compile`` or ``chart``, for raising.

    Returns
    -------
    Program
        The compiled program.
    """
    source = (
        GRAMMAR.replace("OPERATIONS", operations)
        .replace("MODE", mode)
        .replace("RULE", rule)
    )
    return loads(with_semiring(source, semiring))


@functools.cache
def _compiled(semiring: str, operations: str, mode: str, rule: str) -> Program:
    """The grammar compiled once per configuration, for the tests that only read it.

    Parameters
    ----------
    semiring : str
        The semiring.
    operations : str
        The options ``fwd`` takes, or empty.
    mode : str
        ``bounded`` or ``lazy``, for "and".
    rule : str
        ``compile`` or ``chart``, for raising.

    Returns
    -------
    Program
        The compiled program.
    """
    return _program(semiring, operations, mode, rule)


def _system(program: Program) -> DeductionSystem:
    """The program's coordination deduction.

    Parameters
    ----------
    program : Program
        The program.

    Returns
    -------
    DeductionSystem
        The deduction.
    """
    system = getattr(program, "deductions")["Coord"]
    assert isinstance(system, DeductionSystem)
    return system


def _chart(program: Program, sentence: str) -> ChartView:
    """A run of the deduction.

    Parameters
    ----------
    program : Program
        The program.
    sentence : str
        The sentence.

    Returns
    -------
    ChartView
        The chart.
    """
    chart = _system(program)(sentence.split())
    assert isinstance(chart, ChartView)
    return chart


def _edges(chart: ChartView) -> Counter[Edge]:
    """A chart's hyperedges, with multiplicity.

    Parameters
    ----------
    chart : ChartView
        The chart.

    Returns
    -------
    Counter[Edge]
        Each rule application: its rule, premises and conclusion.
    """
    return Counter(
        (rule, tuple(premises), item)
        for item, _ in chart.chart.items()
        for _, rule, premises in chart.derivations(item)
    )


def _category(item: Item) -> HeldValue:
    """A span item's category.

    Parameters
    ----------
    item : Item
        A chart item ``("span", i, j, category, form)``.

    Returns
    -------
    HeldValue
        The category.
    """
    assert isinstance(item, tuple) and item[0] == "span"
    return item[3]


def _guard(edge: Edge) -> bool:
    """``no_vp_coordination`` read off a hyperedge.

    Parameters
    ----------
    edge : Edge
        A hyperedge.

    Returns
    -------
    bool
        False for a ``fwd`` firing that builds ``Bwd(_, Bwd(_, _))``.
    """
    rule, _, conclusion = edge
    category = _category(conclusion)
    return not (
        rule == "fwd"
        and isinstance(category, tuple)
        and category[0] == "Bwd"
        and isinstance(category[2], tuple)
        and category[2][0] == "Bwd"
    )


def _mass(edge: Edge) -> float:
    """``mass`` read off a hyperedge, as a log weight.

    Parameters
    ----------
    edge : Edge
        A hyperedge.

    Returns
    -------
    float
        The computed log weight of a ``fwd`` firing, zero for another rule.
    """
    rule, _, conclusion = edge
    if rule != "fwd":
        return 0.0
    assert isinstance(conclusion, tuple)
    if _category(conclusion) == ("atom", "S"):
        return math.log(0.5) if conclusion[2] - conclusion[1] == 2 else math.log(0.75)
    return math.log(0.25)


class _Algebra:
    """The semiring operations the oracle recomputes weights in.

    Parameters
    ----------
    name : str
        ``LogProb``, ``Viterbi`` or ``Counting``.
    """

    def __init__(self, name: str) -> None:
        self.name = name

    def plus(self, values: list[torch.Tensor]) -> torch.Tensor:
        """The sum of several weights.

        Parameters
        ----------
        values : list[torch.Tensor]
            The weights, at least one.

        Returns
        -------
        torch.Tensor
            Their sum in the semiring.
        """
        stacked = torch.stack([value.to(torch.float64) for value in values])
        if self.name == "LogProb":
            return stacked.logsumexp(0)
        if self.name == "Viterbi":
            return stacked.max(0).values
        return stacked.sum(0)

    def times(self, values: list[torch.Tensor], log_factor: float) -> torch.Tensor:
        """The product of several weights and a computed log weight.

        Parameters
        ----------
        values : list[torch.Tensor]
            The weights.
        log_factor : float
            A log weight, zero outside the log semirings.

        Returns
        -------
        torch.Tensor
            Their product in the semiring.
        """
        if self.name == "Counting":
            assert log_factor == 0.0
            total = torch.ones((), dtype=torch.float64)
            for value in values:
                total = total * value.to(torch.float64)
            return total
        total = torch.full((), log_factor, dtype=torch.float64)
        for value in values:
            total = total + value.to(torch.float64)
        return total


def _oracle(
    free: ChartView,
    algebra: _Algebra,
    keep: Callable[[Edge], bool],
    factor: Callable[[Edge], float],
) -> tuple[dict[Item, torch.Tensor], Counter[Edge]]:
    """The chart a guard and a weight make of a chart with neither.

    Parameters
    ----------
    free : ChartView
        The chart of the grammar without the guard and the weight.
    algebra : _Algebra
        The semiring.
    keep : Callable[[Edge], bool]
        The guard.
    factor : Callable[[Edge], float]
        The computed log weight.

    Returns
    -------
    tuple[dict[Item, torch.Tensor], Counter[Edge]]
        Each item the guarded chart derives with its inside weight, and its
        hyperedges.
    """
    edges = _edges(free)
    derived = {conclusion for _, _, conclusion in edges}
    axioms = {
        item: weight for item, weight in free.chart.items() if item not in derived
    }
    assert set(free._result.axiom_occurrences) == set(axioms)
    kept = Counter({edge: count for edge, count in edges.items() if keep(edge)})
    reached = set(axioms)
    grown = True
    while grown:
        grown = False
        for _, premises, conclusion in kept:
            if conclusion not in reached and all(p in reached for p in premises):
                reached.add(conclusion)
                grown = True
    live = Counter(
        {
            edge: count
            for edge, count in kept.items()
            if all(p in reached for p in edge[1])
        }
    )
    weights: dict[Item, torch.Tensor] = {}

    def inside(item: Item) -> torch.Tensor:
        if item in weights:
            return weights[item]
        if item in axioms:
            weights[item] = axioms[item].to(torch.float64)
            return weights[item]
        terms = [
            algebra.times([inside(p) for p in premises], factor(edge))
            for edge, count in live.items()
            for _ in range(count)
            for _, premises, conclusion in (edge,)
            if conclusion == item
        ]
        weights[item] = algebra.plus(terms)
        return weights[item]

    for item in reached:
        inside(item)
    return weights, live


def _goal(sentence: str, items: dict[Item, torch.Tensor]) -> list[Item]:
    """The goal items among a chart's items.

    Parameters
    ----------
    sentence : str
        The sentence.
    items : dict[Item, torch.Tensor]
        The items.

    Returns
    -------
    list[Item]
        The items spanning the sentence at the start category, by rendering.
    """
    width = len(sentence.split())
    return sorted(
        (
            item
            for item in items
            if isinstance(item, tuple) and item[1:4] == (0, width, ("atom", "S"))
        ),
        key=repr,
    )


def _check(
    program: Program,
    free: Program,
    semiring: str,
    keep: Callable[[Edge], bool],
    factor: Callable[[Edge], float],
) -> None:
    """Check every sentence's chart against the oracle and the reference machine.

    Parameters
    ----------
    program : Program
        The grammar with the operations.
    free : Program
        The grammar without them.
    semiring : str
        The semiring both run in.
    keep : Callable[[Edge], bool]
        The guard.
    factor : Callable[[Edge], float]
        The computed log weight.
    """
    algebra = _Algebra(semiring)
    for sentence in SENTENCES:
        chart = _chart(program, sentence)
        weights, edges = _oracle(_chart(free, sentence), algebra, keep, factor)
        found = {item: weight.detach() for item, weight in chart.chart.items()}
        assert found.keys() == weights.keys(), sentence
        for item, weight in weights.items():
            assert float(found[item]) == pytest.approx(
                float(weight.detach()), abs=1e-6
            ), (sentence, item)
        assert _edges(chart) == edges, sentence
        assert set(chart._result.axiom_occurrences) == set(
            _chart(free, sentence)._result.axiom_occurrences
        ), sentence
        goals = sorted((item for item, _ in chart.goal_items), key=repr)
        assert goals == _goal(sentence, weights), sentence
        assert not any("__" in repr(item) for item in found), sentence
        if sentence not in REFERENCE:
            continue
        module = program.qiec
        assert module is not None
        expected = run_deduction(module, "Coord", tokens=sentence.split()).weight
        assert isinstance(expected, (int, float, torch.Tensor))
        assert float(chart.goal_weight().detach()) == pytest.approx(
            float(expected), abs=1e-6
        ), sentence


@pytest.mark.parametrize(("mode", "rule"), PLANS)
@pytest.mark.parametrize("semiring", ["LogProb", "Viterbi", "Counting"])
def test_a_guard_drops_the_firings_it_refuses(
    semiring: str, mode: str, rule: str
) -> None:
    _check(
        _compiled(semiring, GUARD, mode, rule),
        _compiled(semiring, "", mode, rule),
        semiring,
        _guard,
        lambda _edge: 0.0,
    )


@pytest.mark.parametrize(("mode", "rule"), PLANS)
def test_a_computed_weight_multiplies_each_firing(mode: str, rule: str) -> None:
    _check(
        _compiled("LogProb", BOTH, mode, rule),
        _compiled("LogProb", "", mode, rule),
        "LogProb",
        _guard,
        _mass,
    )


def test_the_guard_decides_the_coordination_sentences() -> None:
    program = _compiled("Counting", GUARD, "lazy", "chart")
    free = _compiled("Counting", "", "lazy", "chart")
    assert float(_chart(free, "john sleeps and snores").goal_weight()) > 0
    assert float(_chart(program, "john sleeps and snores").goal_weight()) == 0
    assert float(_chart(program, "john sleeps and mary snores").goal_weight()) > 0


@pytest.mark.parametrize(("mode", "rule"), PLANS)
def test_gradients_flow_through_a_computed_weight(mode: str, rule: str) -> None:
    program = _program("LogProb", BOTH, mode, rule)
    free = _program("LogProb", "", mode, rule)
    algebra = _Algebra("LogProb")
    system, free_system = _system(program), _system(free)
    named = dict(system.named_parameters())
    free_named = dict(free_system.named_parameters())
    with torch.no_grad():
        for offset, (name, parameter) in enumerate(sorted(named.items())):
            value = 0.3 * (offset + 1) * (-1) ** offset
            parameter.fill_(value)
            free_named[name].fill_(value)
    found = torch.zeros((), dtype=torch.float64)
    expected = torch.zeros((), dtype=torch.float64)
    for sentence in SENTENCES[:3]:
        chart = _chart(program, sentence)
        weights, _ = _oracle(_chart(free, sentence), algebra, _guard, _mass)
        goals = [weights[item] for item in _goal(sentence, weights)]
        if not goals:
            continue
        found = found + chart.goal_weight().to(torch.float64)
        expected = expected + algebra.plus(goals)
    torch.testing.assert_close(found, expected)
    learned = sorted(name for name, p in named.items() if p.requires_grad)
    assert learned
    gradients = torch.autograd.grad(found, [named[name] for name in learned])
    oracle = torch.autograd.grad(expected, [free_named[name] for name in learned])
    assert any(float(g.abs().sum()) > 0 for g in gradients)
    for name, actual, reference in zip(learned, gradients, oracle, strict=True):
        # The parameters are float32, so the engine's gradient is exact to
        # float32 precision; the oracle's float64 sum is compared at that dtype.
        torch.testing.assert_close(
            actual,
            reference.to(actual.dtype),
            msg=lambda detail, name=name: f"{name}: {detail}",
        )


def test_dropping_the_guard_check_fails_the_chart_comparison(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def ignore(
        presented: DeductionPresentation,
        rule: Rule,
        fixed: Mapping[str, HeldValue],
    ) -> Callable[[Bindings], bool]:
        """A guard that holds of every firing, whatever the rule's guard says.

        Parameters
        ----------
        presented : DeductionPresentation
            The presentation holding the rule.
        rule : Rule
            The guarded rule.
        fixed : Mapping[str, HeldValue]
            The variables a specialization fixed.

        Returns
        -------
        Callable[[Bindings], bool]
            The guard that always holds.
        """
        return lambda _bindings: True

    monkeypatch.setattr("quivers.dsl.compiler.deductions.rule_guard", ignore)
    with pytest.raises(AssertionError):
        _check(
            _program("Counting", GUARD, "lazy", "chart"),
            _compiled("Counting", "", "lazy", "chart"),
            "Counting",
            _guard,
            lambda _edge: 0.0,
        )
