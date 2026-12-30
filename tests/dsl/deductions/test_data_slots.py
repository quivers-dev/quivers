"""Deduction items whose slots hold values of declared families."""

import pytest

from quivers.dsl import parse
from quivers.dsl.ast_nodes import DeductionDecl
from quivers.dsl.deduction_composition import CompositionError, compose_deductions
from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.testing.runner import check_module
from tests._qvr_outcomes import qvr_outcomes


FORMULAS = """import std.semiring

object Domain : FinSet 1

family Formula : Type deriving (Eq, Show)
    constructor Atom : Int -> Formula
    constructor Bot : Formula
    constructor Imp : Formula, Formula -> Formula
"""

SEQUENTS = (
    FORMULAS
    + """
deduction D[W = std.semiring.Boolean] : Domain -> Domain [start=done] deriving (Eq)
    atoms need, done, nil
    constructor hyp : Formula -> Item
    constructor cons : Formula, Item -> Item
    rule identity : need(hyp(A), A) |- done(hyp(A), A)
    rule axiom : need(cons(A, G), A) |- done(cons(A, G), A)
    rule imp_right : need(G, Imp(A, B)) |- need(cons(A, G), B)
    rule imp_close : need(G, Imp(A, B)), done(cons(A, G), B) |- done(G, Imp(A, B))
    rule explode : need(cons(Bot, G), C) |- done(cons(Bot, G), C)

define outcome(context : D.Item, goal : Formula) : Int !{} =
    let facts = D.weighted_cons(D.need(context, goal), true, D.weighted_nil)
    let result <- D.Certificate.search(facts, D.done(context, goal), 100, 1000, D.SearchOrder.Earliest)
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

test "an item can carry a formula of the logic" =
    let a = Atom(0)
    expect outcome(D.hyp(a), a) == 1

test "identity holds at a compound formula" =
    let f = Imp(Atom(0), Atom(1))
    expect outcome(D.hyp(f), f) == 1

test "a hypothesis proves only itself" =
    expect outcome(D.hyp(Atom(0)), Atom(1)) == 0

test "implication introduction" =
    expect outcome(D.nil, Imp(Atom(0), Atom(0))) == 1

test "ex falso" =
    expect outcome(D.nil, Imp(Bot, Atom(4))) == 1

test "an unprovable implication is refuted" =
    expect outcome(D.nil, Imp(Atom(0), Atom(1))) == 0

test "equal formulas built apart are one item" =
    expect D.hyp(Imp(Atom(0), Bot)) == D.hyp(Imp(Atom(0), Bot))
"""
)

FUNCTOR = """import std.semiring

object Domain : FinSet 1

signature Formulas
    family Formula : Type

module Rules(F : Formulas)
    export deduction D[W = std.semiring.Boolean] : Domain -> Domain [start=done]
        atoms need, done
        constructor hyp : F.Formula -> Item
        rule identity : need(hyp(A), A) |- done(hyp(A), A)

module Props
    export family Formula : Type deriving (Eq, Show)
        constructor Atom : Int -> Formula
        constructor Not : Formula -> Formula

module P = Rules(Props)

define proved(f : Props.Formula) : Bool !{} =
    let facts = P.D.weighted_cons(P.D.need(P.D.hyp(f), f), true, P.D.weighted_nil)
    let result <- P.D.Certificate.search(facts, P.D.done(P.D.hyp(f), f), 10, 100, P.D.SearchOrder.Earliest)
    case result
        P.D.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false

test "a functor's sequent rules run over the argument's formulas" =
    expect proved(Props.Not(Props.Atom(2)))
"""


def _outcomes(source: str, loader: MappingLoader | None = None) -> dict[str, str]:
    """Each test's outcome in a source, by title."""
    flat = interpret_source(source, loader=loader or MappingLoader({}))
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    checked = check_module(expansion.module, "main.qvr")
    return qvr_outcomes(checked, expansion.module.tests)


def _refusal(source: str) -> str:
    """The message a source is refused with, at composition or elaboration."""
    try:
        _outcomes(source)
    except (CompositionError, QiecDiagnosticError) as error:
        return str(error)
    raise AssertionError("the source was accepted")


def test_sequent_rules_over_a_declared_formula_family():
    outcomes = _outcomes(SEQUENTS)
    assert outcomes == dict.fromkeys(outcomes, "passed")
    assert len(outcomes) == 7


def test_a_functor_states_its_rules_over_the_argument_formulas():
    outcomes = _outcomes(FUNCTOR)
    assert outcomes == {
        "a functor's sequent rules run over the argument's formulas": "passed"
    }


def test_data_slots_are_typed_in_the_composed_declaration():
    module = compose_deductions(parse(SEQUENTS))
    (deduction,) = (
        statement
        for statement in module.statements
        if isinstance(statement, DeductionDecl)
    )
    slots = {(slot.symbol, slot.slot): slot.key for slot in deduction.data_slots}
    assert slots == {
        ("hyp", 0): "Formula",
        ("cons", 0): "Formula",
        ("need", 1): "Formula",
        ("done", 1): "Formula",
    }


REFUSALS = {
    "real": (
        "constructor hyp : Formula -> Item",
        "constructor hyp : Real -> Item",
        "Real",
    ),
    "undeclared": (
        "constructor hyp : Formula -> Item",
        "constructor hyp : Shape -> Item",
        "Shape",
    ),
    "two kinds": (
        "rule identity : need(hyp(A), A) |- done(hyp(A), A)",
        "rule identity : need(hyp(A), A), need(A, A) |- done(hyp(A), A)",
        "'A'",
    ),
    "atom in a data slot": (
        "rule explode : need(cons(Bot, G), C) |- done(cons(Bot, G), C)",
        "rule explode : need(cons(nil, G), C) |- done(cons(Bot, G), C)",
        "'nil'",
    ),
    "unknown constructor": (
        "rule explode : need(cons(Bot, G), C) |- done(cons(Bot, G), C)",
        "rule explode : need(cons(Neg(Bot), G), C) |- done(cons(Bot, G), C)",
        "'Neg'",
    ),
    "arity": (
        "rule explode : need(cons(Bot, G), C) |- done(cons(Bot, G), C)",
        "rule explode : need(cons(Imp(Bot), G), C) |- done(cons(Bot, G), C)",
        "'Imp' takes 2 arguments and is applied to 1",
    ),
}


@pytest.mark.parametrize("name", sorted(REFUSALS))
def test_ill_typed_data_slots_are_refused(name):
    old, new, culprit = REFUSALS[name]
    assert old in SEQUENTS
    message = _refusal(SEQUENTS.replace(old, new))
    assert culprit in message
