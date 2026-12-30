"""Deduction items whose slots hold the terms of a syntax.

A slot may name the object sort ``Sig.S`` of a term syntax: elaboration
declares the sort as a closed family with one constructor per syntax
constructor into it, and a slot reads that family as it reads a declared
one. These tests run a calculus over the formulas of a syntax that another
module exports, as a package would, through certificate search, the
closure of a chart, and the weighted chart; check that an item renders its
term; and pin the refusal of a syntax that states equations by its
diagnostic. Slots over a syntax with binders are tested in
``test_binder_slots``.
"""

import pytest

from quivers.dsl import loads
from quivers.dsl.compiler._prelude import CompileError
from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, ModuleError, interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.entries import invoke_entry
from quivers.testing.runner import check_module
from tests._qvr_outcomes import qvr_outcomes

LOGIC = """export syntax Propositional
    sorts
        Formula : object
        Name : data
    constructors
        Top : Formula
        Atom : Name -> Formula
        Conj : Formula, Formula -> Formula
        Imp : Formula, Formula -> Formula
"""

SOURCE = """import std.semiring
import logic as P

object Domain : FinSet 1

deduction G[W = std.semiring.Boolean] : Domain -> Domain [start=done]
    atoms need, done
    constructor hyp : P.Propositional.Formula -> Item
    rule conj_left : need(P.Conj(A, B)) |- need(A)
    rule conj_right : need(P.Conj(A, B)) |- need(B)
    rule conj_intro : need(P.Conj(A, B)), done(A), done(B) |- done(P.Conj(A, B))
    rule imp_goal : need(P.Imp(A, B)) |- need(B)
    rule imp_intro : need(P.Imp(A, B)), hyp(A), done(B) |- done(P.Imp(A, B))
    rule top : need(P.Top) |- done(P.Top)
    rule assumption : need(A), hyp(A) |- done(A)

deduction W[W = std.semiring.Counting] : Domain -> Domain [start=done]
    atoms done
    constructor seen : P.Propositional.Formula -> Item
    rule left : seen(P.Conj(A, B)) |- done
    rule twice : seen(A), seen(A) |- done

define searched(goal : P.Propositional.Formula, h : P.Propositional.Formula) : Bool !{} =
    let facts = G.weighted_cons(G.need(goal), true, G.weighted_cons(G.hyp(h), true, G.weighted_nil))
    let result <- G.Certificate.search(facts, G.done(goal), 50, 10000, G.SearchOrder.Earliest)
    case result
        G.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false

define holds(rows : G.WeightedItems, wanted : G.Item) : Bool !{} =
    case rows
        G.weighted_nil =>
            return false
        G.weighted_cons(item, weight, tail) =>
            let same = item == wanted
            if same then
                return weight
            else
                holds(tail, wanted)

define closed(goal : P.Propositional.Formula, h : P.Propositional.Formula) : Bool !{} =
    let facts = G.weighted_cons(G.need(goal), true, G.weighted_cons(G.hyp(h), true, G.weighted_nil))
    let rows <- G.closure(facts)
    holds(rows, G.done(goal))

# The two Conj(p, q) facts are one item of weight 5: left gives 5, and
# twice gives 5 * 5 + 7 * 7.
define weight() : Int !{} =
    let pq = P.Conj(P.Atom("p"), P.Atom("q"))
    let facts = W.weighted_cons(W.seen(pq), 2, W.weighted_cons(W.seen(pq), 3, W.weighted_cons(W.seen(P.Atom("q")), 7, W.weighted_nil)))
    let rows <- W.goals(facts)
    case rows
        W.weighted_cons(_, w, _) =>
            return w
        W.weighted_nil =>
            return 0

export define rendered() : String !{} =
    G.show(G.hyp(P.Conj(P.Atom("p"), P.Top)))

define p() : P.Propositional.Formula !{} =
    return P.Atom("p")

define q() : P.Propositional.Formula !{} =
    return P.Atom("q")

test "search proves what the hypothesis supports" =
    expect searched(P.Conj(p(), P.Top), p())
    expect searched(P.Imp(p(), P.Conj(p(), P.Top)), p())
    expect not searched(P.Imp(q(), q()), p())
    expect not searched(P.Conj(p(), q()), p())

test "the closure agrees with search" =
    expect closed(P.Conj(p(), P.Top), p())
    expect closed(P.Imp(p(), P.Conj(p(), P.Top)), p())
    expect not closed(P.Imp(q(), q()), p())
    expect not closed(P.Conj(p(), q()), p())

test "terms are one item when built alike" =
    expect weight() == 79
"""


def _outcomes(source: str, logic: str = LOGIC) -> dict[str, str]:
    """Each test's outcome in a source, by title.

    Parameters
    ----------
    source : str
        The main module.
    logic : str
        The module ``logic``, which exports the syntax.

    Returns
    -------
    dict[str, str]
        Each test's status.
    """
    flat = interpret_source(source, loader=MappingLoader({"logic": logic}))
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    checked = check_module(expansion.module, "main.qvr")
    return qvr_outcomes(checked, expansion.module.tests)


def test_a_calculus_over_an_imported_syntax():
    assert _outcomes(SOURCE) == dict.fromkeys(
        (
            "search proves what the hypothesis supports",
            "the closure agrees with search",
            "terms are one item when built alike",
        ),
        "passed",
    )


def test_an_item_renders_its_term():
    """A label names a constructor by its declaring module, so two modules'
    constructors of one spelling are different symbols."""
    module = loads(SOURCE, modules={"logic": LOGIC}).qiec
    assert module is not None
    label = "logic:Propositional.Formula::logic:"
    assert invoke_entry(module, "rendered", ()).value == (
        f'hyp({label}Conj({label}Atom("p"),{label}Top))'
    )


def test_a_slot_refuses_terms_it_cannot_tell_apart():
    """Equations make two spellings one term, so a slot whose constructor
    states no ``terms`` reading is refused."""
    logic = LOGIC + "    equations\n        swap : Conj(a, b) = Conj(b, a)\n"
    with pytest.raises(QiecDiagnosticError) as raised:
        _outcomes(SOURCE, logic)
    assert (
        "slot 1 of item constructor 'hyp' has type logic:Propositional.Formula, "
        "which a slot cannot hold as it stands: its terms contain terms of "
        "logic:Propositional.Formula, on which an equation of syntax "
        "'logic:Propositional' acts"
    ) in str(raised.value)


LAMBDA = """import std.semiring

syntax Lambda
    sorts
        Type : object
        Term : object
        Judgment : object
        Name : data
    constructors
        Base : Name -> Type
        Arrow : Type, Type -> Type
        Const : Name -> Term
        Lam : (x : Term).Term -> Term
        App : Term, Term -> Term
        Has : Term, Type -> Judgment
    equations
        beta : App(Lam(x. M[x]), N) ~> M[N]
        assume terminating

object Domain : FinSet 1

deduction G[W = std.semiring.Boolean] : Domain -> Domain [start=done]
    atoms done
    constructor slot : {sort} -> Item
    rule r : slot(X) |- done
"""


def test_only_sorts_an_equation_reaches_are_refused():
    """``beta`` acts on terms, so a slot of types holds types and a slot of
    terms, or of judgments that contain terms, is refused, naming the sort
    the equation acts on. Mutation caught: refusing every sort of a syntax
    with equations, or only the sorts an equation's sides have."""
    loads(LAMBDA.replace("{sort}", "Lambda.Type"))
    for sort in ("Lambda.Term", "Lambda.Judgment"):
        with pytest.raises(CompileError) as raised:
            loads(LAMBDA.replace("{sort}", sort))
        assert (
            f"has type {sort}, which a slot cannot hold as it stands: its terms "
            "contain terms of Lambda.Term, on which an equation of syntax "
            "'Lambda' acts"
        ) in str(raised.value)


def test_a_rule_names_only_what_the_import_exports():
    """A dotted label through an import is a reference, checked as one."""
    changed = SOURCE.replace(
        "need(P.Top) |- done(P.Top)", "need(P.Bottom) |- done(P.Top)"
    )
    assert changed != SOURCE
    with pytest.raises(ModuleError) as raised:
        _outcomes(changed)
    assert "module logic exports no 'Bottom'" in str(raised.value)
