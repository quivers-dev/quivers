"""Item slots that hold a value of a parameterized family at a type.

A constructor of ``Shape[Fm]`` takes the family's type argument as a
static argument at run time, so a value of ``Shape[Formula]`` carries
``Formula``. The certificate search reads facts and writes items through
the deduction's term layout, and must accept such a value exactly when its
type arguments are the slot's.
"""

from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.testing.runner import check_module, run_test

SOURCE = """import std.semiring

object Domain : FinSet 1

family Direction : Type deriving (Eq, Show)
    constructor Leftward : Direction
    constructor Rightward : Direction

family Formula : Type deriving (Eq, Show)
    constructor Atom : String -> Formula
    constructor Slash : Direction, Formula, Formula -> Formula

family Shape[Fm : Type] : Type deriving (Eq, Show)
    constructor Atomic : Shape[Fm]
    constructor Residual : Direction, Fm, Fm -> Shape[Fm]

define view(a : Formula) : Shape[Formula] !{} =
    case a
        Atom(_) =>
            return Atomic
        Slash(d, x, y) =>
            return Residual(d, x, y)

deduction D[W = std.semiring.Boolean] : Domain -> Domain
    atoms need, sub, done, pair
    constructor hyp : Formula -> Item
    constructor shape : Formula, Shape[Formula] -> Item
    rule demand : need(G, C) |- sub(G)
    rule left_part : sub(pair(X, Y)) |- sub(X)
    rule right_part : sub(pair(X, Y)) |- sub(Y)
    rule axiom : sub(hyp(A)) |- done(hyp(A), A)
    rule over_elim : done(X, F), shape(F, Residual(Rightward, A, B)), done(Y, B), sub(pair(X, Y)) |- done(pair(X, Y), A)
    rule over_argument : done(X, F), shape(F, Residual(Rightward, A, B)), sub(pair(X, Y)) |- need(Y, B)

define shapes(a : Formula, rest : D.WeightedItems) : D.WeightedItems !{} =
    let s <- view(a)
    let here = D.weighted_cons(D.shape(a, s), true, rest)
    case a
        Slash(_, x, y) =>
            let left <- shapes(x, here)
            shapes(y, left)
        _ =>
            return here

define code(g : D.Item, x : Formula, y : Formula, c : Formula) : Int !{} =
    let start = D.weighted_cons(D.need(g, c), true, D.weighted_nil)
    let one <- shapes(x, start)
    let facts <- shapes(y, one)
    let r <- D.Certificate.search(facts, D.done(g, c), 2000, 200000, D.SearchOrder.Earliest)
    case r
        D.WitnessResult.Proved(_) =>
            return 1
        D.WitnessResult.Refuted =>
            return 2
        D.WitnessResult.Incomplete(_) =>
            return 3
        _ =>
            return 4

test "shape facts drive application" =
    let a = Atom("a")
    let b = Atom("b")
    let over = Slash(Rightward, a, b)
    expect code(D.pair(D.hyp(over), D.hyp(b)), over, b, a) == 1
    expect code(D.pair(D.hyp(b), D.hyp(over)), over, b, a) == 2
"""


def test_a_fact_holding_a_family_instance_is_read_at_its_type():
    """Mutation caught: a reader that refuses every value carrying static
    arguments answers ``Invalid_query`` for each query with a shape fact."""
    flat = interpret_source(SOURCE, loader=MappingLoader({}))
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    checked = check_module(expansion.module, "main.qvr")
    (test,) = expansion.module.tests
    result = run_test(checked, test)
    assert result.status == "passed", result
