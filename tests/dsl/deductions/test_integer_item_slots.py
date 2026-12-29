"""An item slot written ``Int`` holds an integer, one written ``Nat`` a position.

An integer is data compared by equality: it may be negative, a rule carries
it from a syntax term or a premise to a conclusion, a guard computes with it,
and no offset is written on it. A position is a natural number an offset
matches. Both evaluators read a slot alike, and a rule that matches one kind
with the other is refused where it is written.
"""

from __future__ import annotations

import pytest
import torch

from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.compiler.deductions import CompileError
from quivers.qiec.kinds import INT_SORT, NAT
from quivers.testing.runner import check_module
from quivers.dsl import parse
from quivers.dsl.ast_nodes import DeductionDecl
from quivers.dsl.compiler._deduction_presentation import deduction_presentation
from quivers.dsl.deduction_composition import compose_deductions
from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import interpret_source
from tests._qvr_outcomes import qvr_outcomes

HEADER = """import std.semiring

object Domain : FinSet 1

"""

TERMS = (
    HEADER
    + """syntax Shapes
    sorts
        Shape : object
        Name : data
        Count : data [type=Int]
    constructors
        Atom : Name, Count -> Shape
        Pair : Shape, Shape -> Shape

deduction Sorted[W = std.semiring.Boolean] : Domain -> Domain
    constructor measure : Shapes.Shape -> Item
    constructor sorted : Shapes.Shape, Int -> Item
    constructor below : Int -> Item
    rule atom : measure(Atom(P, N)) |- sorted(Atom(P, N), N)
    rule small : sorted(S, N) |- below(N) when N < 0
    rule minus : measure(Pair(Atom("a", 3), T)) |- sorted(T, 3)

define searched(shape : Shapes.Shape, goal : Sorted.Item) : Int !{} =
    let facts = Sorted.weighted_cons(Sorted.measure(shape), true, Sorted.weighted_nil)
    let found <- Sorted.Certificate.search(facts, goal, 1000, 100000, Sorted.SearchOrder.Earliest)
    case found
        Sorted.WitnessResult.Proved(_) =>
            return 1
        Sorted.WitnessResult.Refuted =>
            return 0
        _ =>
            return 2

define atom(n : Int, m : Int) : Int !{} =
    let shape = Atom("a", n)
    let found <- searched(shape, Sorted.sorted(shape, m))
    return found

define negative(n : Int) : Int !{} =
    let found <- searched(Atom("a", n), Sorted.below(n))
    return found

test "a slot holds a positive or a negative integer" =
    expect atom(n=2, m=2) == 1
    expect atom(n=-1, m=-1) == 1
    expect atom(n=0, m=0) == 1

test "integers of opposite sign are different" =
    expect atom(n=-1, m=1) == 0
    expect atom(n=1, m=-1) == 0

test "a guard computes with a slot's integer" =
    expect negative(n=-2) == 1
    expect negative(n=2) == 0

test "a rule writes an integer literal in a slot and in a term" =
    expect searched(Pair(Atom("a", 3), Atom("b", 0)), Sorted.sorted(Atom("b", 0), 3)) == 1
    expect searched(Pair(Atom("a", 4), Atom("b", 0)), Sorted.sorted(Atom("b", 0), 3)) == 0
"""
)


def _outcomes(source: str) -> dict[str, str]:
    """Each test's outcome, by title."""
    expansion = expand_meta(
        interpret_source(source, label="law.qvr").module,
        module_name="law",
        file_path="law.qvr",
    )
    checked = check_module(expansion.module, "law.qvr")
    return qvr_outcomes(checked, expansion.module.tests)


def test_a_term_s_integer_reaches_an_item_slot() -> None:
    outcomes = _outcomes(TERMS)
    assert len(outcomes) >= 4
    assert set(outcomes.values()) == {"passed"}


LEXICAL = """import std.semiring

object Word : FinSet 4

deduction G[W = std.semiring.Boolean] : Word -> Word [start=S, depth=3]
    atoms S, w
    constructor tag : Nat, Int -> Item
    constructor kind : Int, Item -> Item
    rule mark : span(I, J, S) |- tag(J, 7)
    rule wrap : tag(J, K) |- kind(K, S)
    rule next : tag(J, K), span(I, J, S) |- tag(J + 1, K)
    lexicon
        "Kim" : S = w
"""


def test_both_evaluators_read_a_position_and_an_integer_side_by_side() -> None:
    program = loads(LEXICAL)
    assert program.qiec is not None
    chart = program.deductions["G"](("Kim",)).chart
    held = {key for key, _ in chart.items() if key[0] in ("tag", "kind")}
    assert ("tag", 1, 7) in held
    assert ("tag", 2, 7) in held
    assert ("kind", 7, ("atom", "S")) in held


def _refusal(source: str) -> str:
    """The message of the refusal elaborating a source raises."""
    with pytest.raises((QiecDiagnosticError, CompileError)) as caught:
        loads(source)
    return str(caught.value)


def _rules(constructors: str, *rules: str) -> str:
    """A deduction of the given constructors and rules."""
    lines = [f"    constructor {line}" for line in constructors.split("; ")]
    lines += [f"    rule r{index} : {rule}" for index, rule in enumerate(rules)]
    return (
        HEADER
        + "deduction D[W = std.semiring.Boolean] : Domain -> Domain\n"
        + "\n".join(lines)
        + "\n"
    )


def test_an_offset_in_an_integer_slot_is_refused_with_the_position_spelling() -> None:
    message = _refusal(_rules("at : Int -> Item", "at(N + 1) |- at(N)"))
    assert "`N + 1` is written in slot 1 of 'at', which holds an integer" in message
    assert "slot written `Nat`" in message


@pytest.mark.parametrize(
    "rule", ["at(N) |- held(N)", "held(N) |- at(N)", "at(N + 1), held(N) |- at(N)"]
)
def test_a_position_and_an_integer_are_never_matched(rule: str) -> None:
    message = _refusal(_rules("at : Nat -> Item; held : Int -> Item", rule))
    assert "an integer" in message and "a position or an item" in message
    assert "a rule matches neither with the other" in message


@pytest.mark.parametrize("written", ['"a"', "held(1)"])
def test_an_integer_slot_holds_no_other_value(written: str) -> None:
    message = _refusal(_rules("held : Int -> Item", f"held({written}) |- held(1)"))
    assert "integer" in message


def test_a_syntax_s_integer_is_no_position() -> None:
    message = _refusal(
        TERMS.replace("sorted : Shapes.Shape, Int", "sorted : Shapes.Shape, Nat")
    )
    assert "an integer" in message


def test_the_two_slots_are_of_two_index_sorts() -> None:
    source = _rules(
        "at : Nat, Int -> Item; in_term : Int, Item -> Item",
        "at(N, M) |- at(N + 1, M)",
        "in_term(M, X) |- in_term(-1, X)",
    ).replace("in_term(-1, X)", "in_term(1, X)")
    (statement,) = [
        item
        for item in compose_deductions(parse(source)).statements
        if isinstance(item, DeductionDecl)
    ]
    presentation = deduction_presentation(statement)
    (form,) = [
        item for item in presentation.presentation.judgments if item.name == "at"
    ]
    assert [binder.sort for binder in form.indices] == [NAT, INT_SORT]


def test_the_agenda_engine_carries_and_compares_negative_integers() -> None:
    source = _rules(
        "at : Nat, Int -> Item; same : Int -> Item; low : Int -> Item",
        "at(N, M), at(N + 1, M) |- same(M)",
        "at(N, M) |- low(M) when M < 0",
    )
    system = loads(source).deductions["D"]
    facts = [("at", 0, -4), ("at", 1, -4), ("at", 2, 4), ("at", 3, 5)]
    chart = system.run([], extra_axioms=[(f, torch.tensor(1.0)) for f in facts]).chart
    derived = {key for key, weight in chart.items() if float(weight) > 0}
    assert derived - set(facts) == {("same", -4), ("low", -4)}
