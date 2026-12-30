"""The listings of a lexical deduction that a search would run.

A search derives what the start item rests on, and `closure` and `goals`
list what the chart holds, so a program that names one has the chart run
the deduction. The values of its entry are the same either way: each case
is run by the search and by the chart, and its goal's row is compared with
both.
"""

from __future__ import annotations

import math

import pytest
import torch

from quivers.dsl import loads
from quivers.dsl.deduction_elaboration import _System
from quivers.dsl.modules import interpret_file, interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_lowering import _Elaborator, lower_qvr_to_qiec
from quivers.qiec import QiecModule
from quivers.qiec.elimination import first_order_module
from quivers.qiec.entries import HostValue, invoke_entry
from quivers.qiec.foreign import DeductionChart
from quivers.qiec.program_runtime import DeductionRun, run_deduction
from tests.dsl._semiring_sources import with_semiring
from tests.dsl.test_deduction_elaboration import _EXAMPLES, AMBIGUOUS

HEADER = """import std.semiring

object Token : FinSet 2

deduction G[W = std.semiring.{semiring}] : Token -> Token [start={start}]
"""

QUERIES = """
define total(rows : G.WeightedItems) : Int !{} =
    case rows
        G.weighted_nil =>
            return 0
        G.weighted_cons(_, _, tail) =>
            let rest <- total(tail)
            return rest + 1

define weight(rows : G.WeightedItems, wanted : G.Item, absent : CARRIER) : CARRIER !{} =
    case rows
        G.weighted_nil =>
            return absent
        G.weighted_cons(item, w, tail) =>
            if item == wanted then
                return w
            else
                weight(tail, wanted, absent)

define closed[n : Nat](tokens : String[Fin n], facts : G.WeightedItems) : Int !{} =
    let rows <- G.closure[n](tokens, facts)
    total(rows)

define reached[n : Nat](tokens : String[Fin n], facts : G.WeightedItems) : Int !{} =
    let rows <- G.goals[n](tokens, facts)
    total(rows)

define held[n : Nat](tokens : String[Fin n], facts : G.WeightedItems, wanted : G.Item, absent : CARRIER) : CARRIER !{} =
    let rows <- G.closure[n](tokens, facts)
    weight(rows, wanted, absent)
"""

SEQUENCE = """    atoms span, S, x
    rule join : span(I, K, S), span(K, J, S) |- span(I, J, S){options}
    lexicon
        "x" : S = x{options}
"""

GROWING = """    atoms span, S, x
    constructor F : Item -> Item
    rule grow : span(I, J, X) |- span(I, J, F(X))
    lexicon
        "x" : S = x
"""

NIL: HostValue = {"weighted_nil": ()}


def _source(semiring: str, body: str, start: str = "S", options: str = "") -> str:
    """A module with one deduction."""
    return HEADER.format(semiring=semiring, start=start + options) + body


def _module(source: str, *members: str) -> QiecModule:
    """A module lowered with members asked for from outside it."""
    return lower_qvr_to_qiec(
        interpret_source(source).module, file_path="main.qvr", members=members
    )


def _queried(source: str, carrier: str) -> tuple[QiecModule, QiecModule]:
    """The checked and the lowered module of a source with the queries."""
    checked = loads(source + QUERIES.replace("CARRIER", carrier)).qiec
    assert checked is not None
    lowered = first_order_module(checked)
    assert isinstance(lowered, QiecModule)
    return checked, lowered


def _words(count: int) -> HostValue:
    """The sentence of one word repeated."""
    return tuple("x" for _ in range(count))


def _weight(run: DeductionRun) -> float:
    """The goal's weight, with true as one and false as zero."""
    weight = run.weight
    assert isinstance(weight, torch.Tensor | float | int)
    return float(weight)


def _span(start: int, end: int, category: str) -> HostValue:
    """The item ``span(start, end, category)``."""
    return {"span": (start, end, {category: ()})}


def test_a_lexicon_alone_lists_its_word():
    """No rule: the closure is the word's one span, which is no goal of two words."""
    source = _source(
        "Boolean", '    atoms span, S, x\n    lexicon\n        "x" : S = x\n'
    )
    for module in _queried(source, "Bool"):
        assert invoke_entry(module, "closed", (_words(1), NIL)).value == 1
        assert invoke_entry(module, "reached", (_words(1), NIL)).value == 1
        assert invoke_entry(module, "closed", (_words(2), NIL)).value == 2
        assert invoke_entry(module, "reached", (_words(2), NIL)).value == 0


def test_a_closure_holds_every_span_with_its_count():
    """Four words have ten spans, and a span of n words Catalan(n - 1) trees."""
    source = _source("Counting", SEQUENCE.format(options=""))
    words = _words(4)
    for module in _queried(source, "Int"):
        assert invoke_entry(module, "closed", (words, NIL)).value == 10
        assert invoke_entry(module, "reached", (words, NIL)).value == 1
        for end, trees in ((1, 1), (2, 1), (3, 2), (4, 5)):
            wanted = _span(0, end, "S")
            held = invoke_entry(module, "held", (words, NIL, wanted, 0))
            assert held.value == trees


def test_a_fact_joins_the_lexicon():
    """A second weight 2 on the first word makes three ways to have it,
    and three times two trees over it with the second word and itself."""
    source = _source("Counting", SEQUENCE.format(options=""))
    facts: HostValue = {"weighted_cons": (_span(0, 1, "S"), 2, NIL)}
    for module in _queried(source, "Int"):
        given = (_words(2), facts, _span(0, 1, "S"), 0)
        assert invoke_entry(module, "held", given).value == 3
        given = (_words(2), facts, _span(0, 2, "S"), 0)
        assert invoke_entry(module, "held", given).value == 3
        assert _weight(run_deduction(module, "G", tokens=["x", "x"])) == 1


def test_a_cycle_of_boolean_items_is_listed_once():
    """Each of two items derives the other."""
    body = """    atoms span, S, B, x
    rule up : span(I, J, S) |- span(I, J, B)
    rule down : span(I, J, B) |- span(I, J, S)
    lexicon
        "x" : S = x
"""
    for module in _queried(_source("Boolean", body), "Bool"):
        assert invoke_entry(module, "closed", (_words(1), NIL)).value == 2


# The learned log weights of `SEQUENCE`: -0.5 a word and -0.25 a join, so a
# tree of three words weighs -2.0, and its two trees are tied.
LEARNED = {"G.lex.0": -0.5, "G.rule.join:": -0.25}


@pytest.mark.parametrize(
    ("semiring", "expected"),
    [("Viterbi", -2.0), ("LogProb", -2.0 + math.log(2.0))],
)
def test_tied_derivations_weigh_the_same_on_both_routes(semiring: str, expected: float):
    """The best tree weighs -2 and the two together log 2 more."""
    source = _source(semiring, SEQUENCE.format(options=" #[learnable]"))
    for members in ((), ("G.closure",), ("G.goals",), ("G.goals", "G.closure")):
        run = run_deduction(
            _module(source, *members),
            "G",
            tokens=["x", "x", "x"],
            parameters=LEARNED,
        )
        assert _weight(run) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize(
    ("semiring", "expected"),
    [("Boolean", True), ("Counting", 5), ("Tropical", 0.0), ("Viterbi", 0.0)],
)
def test_the_entry_has_one_value_on_both_routes(semiring: str, expected: float):
    """Four words have five trees, all of the weight one."""
    source = _source(semiring, SEQUENCE.format(options=""))
    for members in ((), ("G.closure",), ("G.goals",)):
        run = run_deduction(_module(source, *members), "G", tokens=["x"] * 4)
        assert _weight(run) == expected


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_a_depth_does_not_part_the_routes(depth: int):
    """`depth` bounds the items' terms, here atoms, and not the trees."""
    source = _source(
        "Counting", SEQUENCE.format(options=""), options=f", depth={depth}"
    )
    for members in ((), ("G.closure",)):
        run = run_deduction(_module(source, *members), "G", tokens=["x"] * 4)
        assert _weight(run) == 5


@pytest.mark.parametrize(
    ("semiring", "expected"),
    [("LogProb", math.log(2.0)), ("Viterbi", 0.0), ("Counting", 2), ("Boolean", True)],
)
def test_an_ambiguous_attachment_has_one_value_on_both_routes(
    semiring: str, expected: float
):
    """The phrase attaches to the verb phrase or to the noun phrase."""
    source = with_semiring(AMBIGUOUS, semiring)
    for members in ((), ("Attach.closure",), ("Attach.goals",)):
        run = run_deduction(
            _module(source, *members),
            "Attach",
            tokens=["I", "saw", "man", "with", "telescope"],
        )
        assert _weight(run) == pytest.approx(float(expected), abs=1e-12)


def test_an_item_with_two_yields_has_one_count_on_both_routes():
    """`pair` holds two spans, and `close` joins them where they meet."""
    body = """    atoms span, pair, done, S, x
    rule start : span(I, J, S), span(K, L, S) |- pair(I, J, K, L)
    rule close : pair(I, K, K, J) |- done(I, J)
    lexicon
        "x" : S = x
"""
    source = _source("Counting", body, start="done")
    for members in ((), ("G.closure",)):
        run = run_deduction(_module(source, *members), "G", tokens=["x", "x"])
        assert _weight(run) == 1


def test_a_schema_parser_has_one_value_on_both_routes():
    """A parser over category schemas reads the same weights by its chart."""
    path = _EXAMPLES / "schema_chart_parser.qvr"
    weights = []
    for members in ((), ("lp_parser.closure",)):
        module = lower_qvr_to_qiec(
            interpret_file(path).module,
            module_name="schema_chart_parser",
            file_path=str(path),
            members=members,
        )
        names = {item.name for item in module.computations}
        assert ("lp_parser.closure" in names) == bool(members)
        lexicon = {
            f"lp_parser.lex.{index}": -0.125 * (index % 7) for index in range(400)
        }
        run = run_deduction(
            module,
            "lp_parser",
            tokens=("dog", "sleeps"),
            parameters=lexicon,
            fuel=3_000_000,
        )
        weights.append(_weight(run))
    assert weights[0] == pytest.approx(weights[1], abs=1e-12)
    assert math.isfinite(weights[0])


@pytest.mark.parametrize(
    ("members", "named"),
    [
        ((), None),
        (("G.goals",), "the program names G.goals, "),
        (("G.closure",), "the program names G.closure, "),
        (("G.goals", "G.closure"), "the program names G.goals and G.closure, "),
    ],
)
def test_the_demand_is_the_recorded_reason_and_one_route_runs(
    monkeypatch: pytest.MonkeyPatch, members: tuple[str, ...], named: str | None
):
    """The deduction records why no search runs it, and has no search then."""
    systems: list[_System] = []
    original = _Elaborator._declare_deduction_instances

    def observed(self: _Elaborator, system: _System) -> None:
        systems.append(system)
        original(self, system)

    monkeypatch.setattr(_Elaborator, "_declare_deduction_instances", observed)
    module = _module(_source("Counting", SEQUENCE.format(options="")), *members)
    (system,) = systems
    reason = system.unsearchable_cell[0]
    names = {item.name for item in module.computations}
    charted = any(isinstance(item.foreign, DeductionChart) for item in module.handlers)
    if named is None:
        assert reason is None
        assert "G.$axiom" in names and not charted
    else:
        assert reason is not None and reason.startswith(named)
        assert "G.$axiom" not in names and charted


@pytest.mark.parametrize("query", ["goals", "closure"])
def test_a_listing_of_infinitely_many_items_is_refused(query: str):
    """`grow` derives S, F(S), F(F(S)) and so on over the one word."""
    source = _source("Boolean", GROWING)
    assert _weight(run_deduction(_module(source), "G", tokens=["x", "x"])) == 0.0
    with pytest.raises(QiecDiagnosticError) as refusal:
        _module(source, f"G.{query}")
    assert refusal.value.line == 8
    assert f"cannot provide 'G.{query}'" in str(refusal.value)
    assert "rule 'grow'" in str(refusal.value)


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("start=S", "start=S, depth=4"),
        (
            "span(I, J, X) |- span(I, J, F(X))",
            "span(I, J, F(X)) |- span(I, J, F(F(X)))",
        ),
        ("span(I, J, X) |- span(I, J, F(X))", "span(I, J, S) |- span(I, J, F(S))"),
    ],
    ids=["a depth bounds the items", "no word starts the rule", "the rule fires once"],
)
def test_a_finite_closure_is_not_refused(before: str, after: str):
    """The chart settles, with the search's answer for the word."""
    source = _source("Boolean", GROWING).replace(before, after)
    for members in ((), ("G.closure",)):
        run = run_deduction(_module(source, *members), "G", tokens=["x"])
        assert _weight(run) == 1.0
