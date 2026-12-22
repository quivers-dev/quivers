"""Deduction items whose slots hold strings.

A `String` slot, and a `String` field of a data type a slot holds, is a
term of the deduction's checked index language at the text sort: two
strings are one item exactly when they are equal, a rule may match a
string literal, and every engine (certificate search and replay, the
closure of a chart, the weighted chart) reads and writes them. These tests
check each engine, the rendering of an item holding a string, a variable
bound to a string and compared across premises, and that `Real` stays
refused with its reason.
"""

import pytest
import torch

from quivers.dsl import loads, parse
from quivers.dsl.emit import module_to_source
from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.entries import invoke_entry
from quivers.qiec.rules import text_ground
from quivers.stochastic.agenda import DeductionSystem
from quivers.testing.runner import check_module, run_test

SOURCE = """import std.semiring

object Domain : FinSet 1

family Formula : Type deriving (Eq, Show)
    constructor Atom : String -> Formula
    constructor Imp : Formula * Formula -> Formula

deduction D[W = std.semiring.Boolean] : Domain -> Domain [start=done]
    atoms need, done, nil
    constructor hyp : Formula -> Item
    constructor named : String * Formula -> Item
    constructor pair : String * String -> Item
    rule identity : need(hyp(A), A) |- done(hyp(A), A)
    rule imp_right : need(G, Imp(A, B)) |- need(named("x", A), B)
    rule assumed : need(named(N, A), A) |- done(named(N, A), A)
    rule imp_close : need(G, Imp(A, B)), done(named("x", A), B) |- done(G, Imp(A, B))
    rule truth : need(G, Atom("true")) |- done(G, Atom("true"))

define outcome(context : D.Item, goal : Formula) : Int !{} =
    let facts = D.weighted_cons(D.need(context, goal), true, D.weighted_nil)
    let result <- D.Certificate.search(facts, D.done(context, goal), 100, 1000)
    case result
        D.WitnessResult.Proved(proof) =>
            let checked <- D.Certificate.check(facts, D.done(context, goal), proof)
            case checked
                D.WitnessResult.Valid =>
                    return 1
                _ =>
                    return 3
        D.WitnessResult.Refuted =>
            return 0
        _ =>
            return 2

define holds(rows : D.WeightedItems, wanted : D.Item) : Bool !{} =
    case rows
        D.weighted_nil =>
            return false
        D.weighted_cons(item, weight, tail) =>
            let same <- D.eq(item, wanted)
            if same then
                return weight
            else
                holds(tail, wanted)

define closed(context : D.Item, goal : Formula, wanted : D.Item) : Bool !{} =
    let facts = D.weighted_cons(D.need(context, goal), true, D.weighted_nil)
    let rows <- D.closure(facts)
    holds(rows, wanted)

test "a hypothesis proves the formula it names" =
    let p = Atom("p")
    expect outcome(D.hyp(p), p) == 1

test "strings are compared by value" =
    expect outcome(D.hyp(Atom("p")), Atom("q")) == 0

test "a rule matches a string literal" =
    expect outcome(D.nil, Atom("true")) == 1
    expect outcome(D.nil, Atom("false")) == 0

test "implication introduction names its hypothesis" =
    expect outcome(D.nil, Imp(Atom("p"), Atom("p"))) == 1
    expect outcome(D.nil, Imp(Atom("p"), Atom("q"))) == 0

test "the closure holds string items" =
    let p = Atom("p")
    expect closed(D.nil, Imp(p, p), D.need(D.named("x", p), p))
    expect closed(D.nil, Imp(p, p), D.done(D.nil, Imp(p, p)))
    expect not closed(D.nil, Imp(p, p), D.need(D.named("y", p), p))

test "strings a bare rendering would confuse are distinct items" =
    expect not D.eq(D.pair("a','b", "c"), D.pair("a", "b','c"))
    expect D.eq(D.pair("a','b", "c"), D.pair("a','b", "c"))

export define rendered() : String !{} =
    D.show(D.named("x", Atom("p")))
"""

WEIGHTED = """import std.semiring

object Domain : FinSet 1

deduction C[W = std.semiring.Counting] : Domain -> Domain [start=done]
    atoms done
    constructor word : String -> Item
    constructor pair : String * String -> Item
    rule join : word(X), word(Y) |- pair(X, Y)
    rule same : pair(X, X) |- done

define weight() : Int !{} =
    let facts = C.weighted_cons(C.word("a"), 2, C.weighted_cons(C.word("a"), 3, C.weighted_cons(C.word("b"), 7, C.weighted_nil)))
    let rows <- C.goals(facts)
    case rows
        C.weighted_cons(_, w, _) =>
            return w
        C.weighted_nil =>
            return 0

test "equal strings join, in every semiring" =
    expect weight() == 74
"""


def _outcomes(source: str) -> dict[str, str]:
    """Each test's outcome in a source, by title."""
    flat = interpret_source(source, loader=MappingLoader({}))
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    checked = check_module(expansion.module, "main.qvr")
    return {
        test.name: run_test(checked, test).status for test in expansion.module.tests
    }


def test_string_slots_in_certificates_and_closures():
    outcomes = _outcomes(SOURCE)
    assert outcomes == dict.fromkeys(outcomes, "passed")
    assert len(outcomes) == 6


def test_an_item_renders_its_strings_quoted():
    """The rendering decides item equality, so it quotes each string."""
    module = loads(SOURCE).qiec
    assert module is not None
    value = invoke_entry(module, "rendered", ()).value
    assert value == 'named("x",Formula::Atom("p"))'


def test_string_slots_in_a_weighted_chart():
    """Facts ``a`` (2) and ``a`` (3) are one item of weight 5, so ``pair(a, a)``
    weighs 25, ``pair(b, b)`` weighs 49, and ``done`` sums them to 74; the
    pairs of unequal strings derive nothing.

    Mutation caught: strings compared by identity, or the literal dropped.
    """
    assert _outcomes(WEIGHTED) == {"equal strings join, in every semiring": "passed"}


def test_the_agenda_engine_agrees_on_the_weighted_chart():
    """The agenda engine reads a string as `text_ground` writes it and sums
    the same derivations as the elaborated chart, to 74.
    """
    system = loads(WEIGHTED).deductions["C"]
    assert isinstance(system, DeductionSystem)
    axioms = [
        (("word", text_ground(word)), torch.tensor(weight))
        for word, weight in (("a", 2.0), ("a", 3.0), ("b", 7.0))
    ]
    result = system.run([], extra_axioms=axioms)
    assert [(item, float(weight)) for item, weight in result.goal_items] == [
        (("atom", "done"), 74.0)
    ]


@pytest.mark.parametrize(
    ("before", "after", "message"),
    [
        (
            'rule truth : need(G, Atom("true"))',
            'rule truth : need(G, Imp("true", G))',
            "the string \"true\" is written where a value of Formula is expected",
        ),
        (
            'rule imp_right : need(G, Imp(A, B)) |- need(named("x", A), B)',
            "rule imp_right : need(G, Imp(A, B)) |- need(named(nil, A), B)",
            "'nil' is written where a string is expected",
        ),
        (
            "rule assumed : need(named(N, A), A) |- done(named(N, A), A)",
            "rule assumed : need(named(N, A), N) |- done(named(N, A), A)",
            "variable 'N' holds both a string and a value of Formula",
        ),
    ],
)
def test_a_string_slot_holds_strings_only(before: str, after: str, message: str):
    assert before in SOURCE
    with pytest.raises(QiecDiagnosticError) as raised:
        _outcomes(SOURCE.replace(before, after))
    assert message in str(raised.value)


def test_a_real_slot_stays_refused():
    changed = SOURCE.replace(
        "constructor named : String * Formula -> Item",
        "constructor named : Real * Formula -> Item",
    )
    with pytest.raises(QiecDiagnosticError) as raised:
        _outcomes(changed)
    assert "its equality is not reflexive" in str(raised.value)


def test_a_string_in_a_rule_prints_back_as_written():
    syntax = parse(SOURCE)
    emitted = module_to_source(syntax)
    assert 'need(named("x", A), B)' in emitted
    assert module_to_source(parse(emitted)) == emitted
