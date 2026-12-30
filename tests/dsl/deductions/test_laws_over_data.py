"""Certificate search under structural laws over items that hold data.

A variable of a premise is bound to the canonical member of its value's
class, and the certificate records the steps from each premise item to the
instance the rule matched. These tests run the Lambek calculus L, whose
slashes carry a direction and a mode as data, and the checking of linear
proof terms, whose premises instantiate a scope at terms an earlier premise
binds, both under the laws of a theory taken through a view, and require
search to prove what the calculus derives and refute what it does not.
"""

from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.testing.runner import check_module, run_test
from tests._qvr_outcomes import outcome

THEORIES = """
theory NL
    sorts Structure
    operations
        fork : Structure, Structure -> Structure

theory L
    include NL
    equations
        associate : fork(fork(x, y), z) = fork(x, fork(y, z))

theory NLP
    include NL
    equations
        exchange : fork(x, y) = fork(y, x)
"""

LAMBEK = (
    """import std.semiring

object Domain : FinSet 1

family Mode : Type deriving (Eq, Show)
    constructor Plain : Mode
    constructor Named : String -> Mode

family Direction : Type deriving (Eq, Show)
    constructor Leftward : Direction
    constructor Rightward : Direction

family Formula : Type deriving (Eq, Show)
    constructor Atom : String -> Formula
    constructor Slash : Direction, Mode, Formula, Formula -> Formula
"""
    + THEORIES
    + """
deduction signature Lambek
    atoms need, sub, done, plain
    constructor hyp : Formula -> Item
    constructor node : Item, Item, Item -> Item
    rule demand : need(G, C) |- sub(G)
    rule left_part : sub(node(plain, X, Y)) |- sub(X)
    rule right_part : sub(node(plain, X, Y)) |- sub(Y)
    rule axiom : sub(hyp(A)) |- done(hyp(A), A)
    rule over_elim : done(X, Slash(Rightward, Plain, A, B)), done(Y, B), sub(node(plain, X, Y)) |- done(node(plain, X, Y), A)
    rule over_argument : done(X, Slash(Rightward, Plain, A, B)), sub(node(plain, X, Y)) |- need(Y, B)
    rule over_open : need(G, Slash(Rightward, Plain, A, B)) |- need(node(plain, G, hyp(B)), A)
    rule over_intro : need(G, Slash(Rightward, Plain, A, B)), done(node(plain, G, hyp(B)), A) |- done(G, Slash(Rightward, Plain, A, B))

view l_plain : L -> Lambek
    Structure => Item
    fork(x, y) => node(plain, x, y)

deduction DL[W = std.semiring.Boolean] : Domain -> Domain
    extends Lambek, l_plain

define proves(g : DL.Item, c : Formula) : Int !{} =
    let facts = DL.weighted_cons(DL.need(g, c), true, DL.weighted_nil)
    let r <- DL.Certificate.search(facts, DL.done(g, c), 10000, 1000000, DL.SearchOrder.Earliest)
    case r
        DL.WitnessResult.Proved(_) =>
            return 1
        DL.WitnessResult.Refuted =>
            return 2
        _ =>
            return 3

test "composition holds in L and its converse does not" =
    let a = Atom("a")
    let b = Atom("b")
    let c = Atom("c")
    let g = DL.node(DL.plain, DL.hyp(Slash(Rightward, Plain, a, b)), DL.hyp(Slash(Rightward, Plain, b, c)))
    expect proves(g, Slash(Rightward, Plain, a, c)) == 1
    expect proves(g, Slash(Rightward, Plain, c, a)) == 2
"""
)

LINEAR = (
    """import std.semiring

object Domain : FinSet 1

syntax Linear
    sorts
        Formula : object
        Proof : object
        Name : data
    constructors
        Atom : Name -> Formula
        Tensor : Formula, Formula -> Formula
        Lolli : Formula, Formula -> Formula
        Assumed : Formula -> Proof
        Pair : Proof, Proof -> Proof
        Abstract : (a : Formula), (h : Proof : a).Proof -> Proof
"""
    + THEORIES
    + """
deduction signature Uses
    atoms plain, fork, nothing
    constructor goal : Linear.Proof, Linear.Formula -> Item
    constructor term : Linear.Proof -> Item
    constructor hyp : Linear.Formula -> Item
    constructor has : Linear.Proof, Linear.Formula, Item -> Item
    rule assumption : term(Assumed(A)) |- has(Assumed(A), A, hyp(A))
    rule pair_open_left : goal(Pair(P, Q), Tensor(A, B)) |- goal(P, A)
    rule pair_open_right : goal(Pair(P, Q), Tensor(A, B)) |- goal(Q, B)
    rule pair : goal(Pair(P, Q), Tensor(A, B)), has(P, A, S), has(Q, B, T) |- has(Pair(P, Q), Tensor(A, B), fork(plain, S, T))
    rule abstract_open : goal(Abstract(A, h. P[h]), Lolli(A, B)) |- goal(P[Assumed(A)], B)
    rule abstract_last : goal(Abstract(A, h. P[h]), Lolli(A, B)), has(P[Assumed(A)], B, hyp(A)) |- has(Abstract(A, h. P[h]), Lolli(A, B), nothing)
    rule abstract : goal(Abstract(A, h. P[h]), Lolli(A, B)), has(P[Assumed(A)], B, fork(plain, S, hyp(A))) |- has(Abstract(A, h. P[h]), Lolli(A, B), S)
    rule by_term : goal(P, A) |- term(P)

view lp : NLP -> Uses
    Structure => Item
    fork(x, y) => fork(plain, x, y)

deduction MILL[W = std.semiring.Boolean] : Domain -> Domain
    extends Uses, lp

define closed(p : Linear.Proof, a : Linear.Formula) : Int !{} =
    let facts = MILL.weighted_cons(MILL.goal(p, a), true, MILL.weighted_nil)
    let r <- MILL.Certificate.search(facts, MILL.has(p, a, MILL.nothing), 2000, 200000, MILL.SearchOrder.Earliest)
    case r
        MILL.WitnessResult.Proved(_) =>
            return 1
        MILL.WitnessResult.Refuted =>
            return 2
        _ =>
            return 3

test "each discharged hypothesis is used exactly once" =
    let a = Atom("a")
    let b = Atom("b")
    let v0 = Linear.Proof.var(0)
    let v1 = Linear.Proof.var(1)
    expect closed(Abstract(a, v0), Lolli(a, a)) == 1
    expect closed(Abstract(a, Abstract(b, v1)), Lolli(a, Lolli(b, a))) == 2
    expect closed(Abstract(a, Pair(v0, v0)), Lolli(a, Tensor(a, a))) == 2
    expect closed(Abstract(a, Abstract(b, Pair(v0, v1))), Lolli(a, Lolli(b, Tensor(b, a)))) == 1
"""
)


def _outcomes(source: str) -> dict[str, str]:
    """Each test's outcome in a source, by title.

    Parameters
    ----------
    source : str
        The module.

    Returns
    -------
    dict[str, str]
        Each test's status, with its failure message when it has one.
    """
    flat = interpret_source(source, loader=MappingLoader({}))
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    checked = check_module(expansion.module, "main.qvr")
    outcomes: dict[str, str] = {}
    for test in expansion.module.tests:
        result = run_test(checked, test)
        outcomes[test.name] = outcome(result)
    return outcomes


def test_a_bound_structure_converts_to_the_member_it_is_bound_to():
    """Mutation caught: a conversion that brings a variable's value to the
    canonical member of its labelled form, which under associativity can
    be another member than the unlabelled canonical one the variable is
    bound to, so that the certificate is refused as malformed."""
    assert _outcomes(LAMBEK) == {
        "composition holds in L and its converse does not": "passed"
    }


def test_a_premise_instantiation_is_checked_against_the_whole_binding():
    """The conversion of a premise ``has(P[Assumed(A)], ...)`` is found
    with the variables the other premises bind, so the instantiation is
    computed, not matched as a pattern it is not."""
    assert _outcomes(LINEAR) == {
        "each discharged hypothesis is used exactly once": "passed"
    }
