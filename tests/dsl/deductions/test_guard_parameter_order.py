"""A guard's parameters follow the order of its rule's telescope.

The kernel passes a guard the rule's matched variables in telescope order,
each bound where it first occurs, reading the premises and then the
conclusion. A variable bound under an integer offset (``K + 1``) is bound
there, before the variables of later slots, so the guard reads it first.
"""

import pytest

from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.testing.runner import check_module
from tests._qvr_outcomes import qvr_outcomes

SOURCE = """import std.semiring

object Domain : FinSet 1

syntax Shapes
    sorts
        Shape : object
        Name : data
    constructors
        Leaf : Name -> Shape
        Pair : Shape, Shape -> Shape

deduction Counted[W = std.semiring.Boolean] : Domain -> Domain
    constructor ins : Nat, Shapes.Shape -> Item
    constructor done : Nat -> Item
    rule step : {premise} |- ins(K, X) when K >= 1
    rule stop : ins(K, Leaf(N)) |- done(K)

define reaches(k : Int) : Bool !{{}} =
    let shape = Pair(Pair(Leaf("a"), Leaf("b")), Leaf("c"))
    let facts = Counted.weighted_cons(Counted.ins(k, shape), true, Counted.weighted_nil)
    let found <- Counted.Certificate.search(facts, Counted.done({goal}), 1000, 100000, Counted.SearchOrder.Earliest)
    case found
        Counted.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false

test "the guard admits the steps it licenses" =
    expect reaches(k=3)

test "the guard refuses a step it does not license" =
    expect not reaches(k={refused})
"""

PREMISES = {
    # Two steps take 3 to 1; from 2 the second step would read K = 0.
    "offset-before-a-term": ("ins(K + 1, Pair(X, Y))", "k - 2", 2),
    # The steps keep K; from 0 the guard refuses the first.
    "plain": ("ins(K, Pair(X, Y))", "k", 0),
}


@pytest.mark.parametrize(
    ("premise", "goal", "refused"), PREMISES.values(), ids=list(PREMISES)
)
def test_a_guard_reads_each_variable_where_the_rule_binds_it(
    premise: str, goal: str, refused: int
):
    source = SOURCE.format(premise=premise, goal=goal, refused=refused)
    flat = interpret_source(source, loader=MappingLoader({}))
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    checked = check_module(expansion.module, "main.qvr")
    assert set(qvr_outcomes(checked, expansion.module.tests).values()) == {"passed"}
