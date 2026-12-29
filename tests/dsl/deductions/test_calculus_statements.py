"""Five statements a sequent-calculus package makes of its own formulas.

Each source states one thing a package over a logic's formulas needs from a
deduction: an item that holds a formula, the rules stated once in a functor
over a formula signature, the derived items of a nonlexical deduction, a
certificate read rule by rule, and a rule that concludes a variable no
premise binds. Each test runs the statement as a package writes it.
"""

import pytest

from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.testing.runner import check_module
from tests._qvr_outcomes import qvr_outcomes

FORMULA_FIELD = """import std.semiring

object Domain : FinSet 1

family Formula : Type deriving (Eq, Show)
    constructor Atom : Int -> Formula
    constructor Over : Formula, Formula -> Formula

deduction D[W = std.semiring.Boolean] : Domain -> Domain [start=done]
    atoms need, done
    constructor hyp : Formula -> Item
    rule identity : need(hyp(A), A) |- done(hyp(A), A)

define proved() : Bool !{} =
    let a = Atom(0)
    let x = D.hyp(a)
    let facts = D.weighted_cons(D.need(x, a), true, D.weighted_nil)
    let result <- D.Certificate.search(facts, D.done(x, a), 10, 100, D.SearchOrder.Earliest)
    case result
        D.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false

test "an item can carry a formula of the logic" =
    expect proved()
"""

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

module P = Rules(Props)

define proved() : Bool !{} =
    let f = Props.Atom(1)
    let facts = P.D.weighted_cons(P.D.need(P.D.hyp(f), f), true, P.D.weighted_nil)
    let result <- P.D.Certificate.search(facts, P.D.done(P.D.hyp(f), f), 10, 100, P.D.SearchOrder.Earliest)
    case result
        P.D.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false

test "a functor states the rules once for every formula language" =
    expect proved()
"""

DERIVED = """import std.semiring

object Domain : FinSet 1

deduction G[W = std.semiring.Boolean] : Domain -> Domain [start=done]
    atoms need, done, a, b
    rule left : need(a) |- need(b)
    rule finish : need(b) |- done(a)

define derived() : Bool !{} =
    let facts = G.weighted_cons(G.need(G.a), true, G.weighted_nil)
    let rows <- G.goals(facts)
    case rows
        G.weighted_nil =>
            return false
        G.weighted_cons(_, weight, _) =>
            return weight

test "the derived items of a request can be listed" =
    expect derived()
"""

INTERPRETED = """import std.semiring

object Domain : FinSet 1

deduction G[W = std.semiring.Boolean] : Domain -> Domain [start=done]
    atoms need, done, a
    rule identity : need(a) |- done(a)

interpret meaning : G -> Int
    rule identity = one
    axiom fact = leaf

define one(child : Int) : Int !{} =
    return 1

define leaf(item : G.Item) : Int !{} =
    return 0

define read() : Int !{} =
    let facts = G.weighted_cons(G.need(G.a), true, G.weighted_nil)
    let result <- G.Certificate.search(facts, G.done(G.a), 10, 100, G.SearchOrder.Earliest)
    case result
        G.WitnessResult.Proved(proof) =>
            meaning(proof)
        _ =>
            return 0

test "a certificate can be interpreted rule by rule" =
    expect read() == 1
"""

FRESH = """import std.semiring

object Domain : FinSet 1

deduction G[W = std.semiring.Boolean] : Domain -> Domain [start=done]
    atoms need, done, all, goal, c
    constructor pred : Item -> Item
    rule specialize : need(all, goal) |- need(pred(T), goal)
    rule axiom : need(pred(c), goal) |- done(all, goal)

define proved() : Bool !{} =
    let facts = G.weighted_cons(G.need(G.all, G.goal), true, G.weighted_nil)
    let result <- G.Certificate.search(facts, G.done(G.all, G.goal), 10, 100, G.SearchOrder.Earliest)
    case result
        G.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false

test "a rule may choose an instance" =
    expect proved()
"""


@pytest.mark.parametrize(
    "source", [FORMULA_FIELD, FUNCTOR, DERIVED, INTERPRETED, FRESH]
)
def test_the_statement_runs(source: str) -> None:
    flat = interpret_source(source, loader=MappingLoader({}))
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    checked = check_module(expansion.module, "main.qvr")
    outcomes = qvr_outcomes(checked, expansion.module.tests)
    assert outcomes and set(outcomes.values()) == {"passed"}
