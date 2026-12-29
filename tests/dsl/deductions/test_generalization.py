"""Premise abstractions at variables free in the item: the generalization rule.

A premise ``has(N + 1, P, M[Logic.Term.var(N)])`` matches a formula
checked with the eigenvariable ``var(N)`` and binds ``M`` to the formula
with every free occurrence of ``var(N)`` made its parameter, so the
conclusion ``All(x. M[x])`` generalizes exactly that variable. The body has
no free occurrence of it: the eigenvariable condition of the
generalization rule. A formula in which ``var(N)`` would also occur
outside the abstraction is therefore not derivable, though substitution
alone would admit it. These tests run the calculus through certificate
search and its checker, the elaborated closure, and the agenda engine,
which must agree; run it with a schematic rule through the schematic
search; and pin each refusal of a premise instantiation that does not
abstract.
"""

from __future__ import annotations

import pytest
import torch

from quivers.dsl import loads
from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import _schematic_search, rules
from quivers.qiec.rules import text_ground
from quivers.qiec.types import IndexInstantiation
from quivers.stochastic.agenda import DeductionSystem, Item
from quivers.testing.runner import check_module
from tests._qvr_outcomes import qvr_outcomes

HEADER = """import std.semiring

object Domain : FinSet 1

syntax Logic
    sorts
        Term : object
        Formula : object
        Proof : object
        Name : data
    constructors
        Con : Name -> Term
        Pred : Name, Term -> Formula
        Rel : Name, Term, Term -> Formula
        All : (x : Term).Formula -> Formula
        Ax : Formula -> Proof
        Gen : Proof -> Proof
        Inst : Proof, Term -> Proof

deduction Checks[W = std.semiring.Boolean] : Domain -> Domain
    constructor infer : Nat, Logic.Proof -> Item
    constructor has : Nat, Logic.Proof, Logic.Formula -> Item
"""

#: Natural-deduction checking with world-indexed eigenvariables: ``infer(N,
#: P)`` asks for the formula a proof proves once ``N`` eigenvariables are
#: introduced, and ``Gen`` checks its body at world ``N + 1`` with the
#: eigenvariable ``var(N)``.
RULES = """    rule axiom : infer(N, Ax(A)) |- has(N, Ax(A), A)
    rule gen_open : infer(N, Gen(P)) |- infer(N + 1, P)
    rule gen : infer(N, Gen(P)), has(N + 1, P, M[Logic.Term.var(N)]) |- has(N, Gen(P), All(x. M[x]))
    rule inst_open : infer(N, Inst(P, T)) |- infer(N, P)
    rule inst : infer(N, Inst(P, T)), has(N, P, All(x. M[x])) |- has(N, Inst(P, T), M[T])
"""

QUERIES = """
define proves(p : Logic.Proof, a : Logic.Formula) : Bool !{} =
    let facts = Checks.weighted_cons(Checks.infer(0, p), true, Checks.weighted_nil)
    let r <- Checks.Certificate.search(facts, Checks.has(0, p, a), 100, 10000, Checks.SearchOrder.Earliest)
    case r
        Checks.WitnessResult.Proved(c) =>
            let v <- Checks.Certificate.check(facts, Checks.has(0, p, a), c)
            case v
                Checks.WitnessResult.Valid =>
                    return true
                _ =>
                    return false
        _ =>
            return false

define refuted(p : Logic.Proof, a : Logic.Formula) : Bool !{} =
    let facts = Checks.weighted_cons(Checks.infer(0, p), true, Checks.weighted_nil)
    let r <- Checks.Certificate.search(facts, Checks.has(0, p, a), 100, 10000, Checks.SearchOrder.Earliest)
    case r
        Checks.WitnessResult.Refuted =>
            return true
        _ =>
            return false

define found(items : Checks.WeightedItems, goal : Checks.Item) : Bool !{} =
    case items
        Checks.weighted_cons(item, w, rest) =>
            let same = item == goal
            if same then
                return w
            else
                found(rest, goal)
        _ =>
            return false

define closed(p : Logic.Proof, a : Logic.Formula) : Bool !{} =
    let facts = Checks.weighted_cons(Checks.infer(0, p), true, Checks.weighted_nil)
    let all <- Checks.closure(facts)
    found(all, Checks.has(0, p, a))
"""

TESTS = """
test "generalizing an eigenvariable" =
    let p = Gen(Ax(Pred("p", Logic.Term.var(0))))
    let a = All(Pred("p", Logic.Term.var(0)))
    expect proves(p, a)
    expect closed(p, a)

test "a vacuous generalization" =
    let c = Con("c")
    let p = Gen(Ax(Pred("p", c)))
    expect proves(p, All(Pred("p", c)))
    expect closed(p, All(Pred("p", c)))
    expect refuted(p, All(Pred("p", Logic.Term.var(0))))
    expect not closed(p, All(Pred("p", Logic.Term.var(0))))

test "every occurrence of the eigenvariable is abstracted" =
    let x = Logic.Term.var(0)
    let p = Gen(Ax(Rel("q", x, x)))
    expect proves(p, All(Rel("q", Logic.Term.var(0), Logic.Term.var(0))))
    expect closed(p, All(Rel("q", Logic.Term.var(0), Logic.Term.var(0))))
    # All(x. q(x, var 0)): instantiated at var 0 it is q(var 0, var 0), but
    # its body mentions var 0 outside the abstraction.
    expect refuted(p, All(Rel("q", Logic.Term.var(0), Logic.Term.var(1))))
    expect not closed(p, All(Rel("q", Logic.Term.var(0), Logic.Term.var(1))))
    expect refuted(p, All(Rel("q", Logic.Term.var(1), Logic.Term.var(0))))

test "an instance of a generalization" =
    let c = Con("c")
    let p = Inst(Gen(Ax(Pred("p", Logic.Term.var(0)))), c)
    expect proves(p, Pred("p", c))
    expect closed(p, Pred("p", c))
"""

TITLES = (
    "generalizing an eigenvariable",
    "a vacuous generalization",
    "every occurrence of the eigenvariable is abstracted",
    "an instance of a generalization",
)

CALCULUS = HEADER + RULES + QUERIES + TESTS


def _outcomes(source: str) -> dict[str, str]:
    """Each test's outcome in a source, by title.

    Parameters
    ----------
    source : str
        The module.

    Returns
    -------
    dict[str, str]
        Each test's status.
    """
    flat = interpret_source(source, loader=MappingLoader({}))
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    checked = check_module(expansion.module, "main.qvr")
    return qvr_outcomes(checked, expansion.module.tests)


def test_search_its_checker_and_the_closure_agree():
    """Certificate search and its checker, and the elaborated closure,
    derive exactly the generalizations whose body has no free occurrence of
    the eigenvariable."""
    assert _outcomes(CALCULUS) == dict.fromkeys(TITLES, "passed")


PRED, REL, ALL = "Logic.Formula::Pred", "Logic.Formula::Rel", "Logic.Formula::All"
VAR, CON = "Logic.Term::Logic.Term.var", "Logic.Term::Con"
AX, GEN = "Logic.Proof::Ax", "Logic.Proof::Gen"


def _agenda(axioms: list[Item]) -> set[Item]:
    """The items the agenda engine derives from axioms of weight one.

    Parameters
    ----------
    axioms : list of Item
        The axioms, in the chart's representation.

    Returns
    -------
    set of Item
        The derived items.
    """
    system = loads(HEADER + RULES).deductions["Checks"]
    assert isinstance(system, DeductionSystem)
    result = system.run([], extra_axioms=[(a, torch.tensor(1.0)) for a in axioms])
    return {item for item, weight in result.chart.items() if float(weight) > 0}


def test_the_agenda_engine_agrees():
    """The agenda engine derives the same generalization, and not the one
    whose body mentions the eigenvariable."""
    q = text_ground("q")
    x = (VAR, 0)
    proof = (GEN, (AX, (REL, q, x, x)))
    items = _agenda([("infer", 0, proof)])
    concluded = {
        item[3] for item in items if item[0] == "has" and item[1:3] == (0, proof)
    }
    assert concluded == {(ALL, (REL, q, (VAR, 0), (VAR, 0)))}


#: An abstraction whose index only another premise binds: each engine
#: matches ``holds`` before or after ``at``, and abstracts once ``N`` is known.
ACROSS = (
    HEADER
    + """    constructor at : Nat -> Item
    constructor holds : Logic.Formula -> Item
    constructor general : Logic.Formula -> Item
    constructor expect : Logic.Formula -> Item
    constructor ok : Logic.Formula -> Item
    rule g : at(N), holds(M[Logic.Term.var(N)]) |- general(All(x. M[x]))
    rule check : expect(All(x. M[x])), holds(M[Logic.Term.var(0)]) |- ok(All(x. M[x]))

define facts() : Checks.WeightedItems !{} =
    let x = Logic.Term.var(0)
    let same = All(Rel("q", Logic.Term.var(0), Logic.Term.var(0)))
    let outside = All(Rel("q", Logic.Term.var(0), Logic.Term.var(1)))
    let expected = Checks.weighted_cons(Checks.expect(same), true, Checks.weighted_cons(Checks.expect(outside), true, Checks.weighted_nil))
    return Checks.weighted_cons(Checks.at(0), true, Checks.weighted_cons(Checks.at(1), true, Checks.weighted_cons(Checks.holds(Rel("q", x, x)), true, expected)))

define listed(items : Checks.WeightedItems, goal : Checks.Item) : Bool !{} =
    case items
        Checks.weighted_cons(item, w, rest) =>
            let same = item == goal
            if same then
                return w
            else
                listed(rest, goal)
        _ =>
            return false

define both(goal : Checks.Item) : Bool !{} =
    let start <- facts()
    let all <- Checks.closure(start)
    let closed <- listed(all, goal)
    let r <- Checks.Certificate.search(start, goal, 100, 10000, Checks.SearchOrder.Earliest)
    case r
        Checks.WitnessResult.Proved(_) =>
            return closed
        _ =>
            return false

define neither(goal : Checks.Item) : Bool !{} =
    let start <- facts()
    let all <- Checks.closure(start)
    let closed <- listed(all, goal)
    let r <- Checks.Certificate.search(start, goal, 100, 10000, Checks.SearchOrder.Earliest)
    case r
        Checks.WitnessResult.Refuted =>
            return not closed
        _ =>
            return false

test "the index another premise binds" =
    let v0 = Logic.Term.var(0)
    let v1 = Logic.Term.var(1)
    expect both(Checks.general(All(Rel("q", v0, v0))))
    expect both(Checks.general(All(Rel("q", v1, v1))))
    expect neither(Checks.general(All(Rel("q", v0, v1))))
    expect neither(Checks.general(All(Rel("q", v1, v0))))

test "a body an earlier premise binds is compared with the abstraction" =
    let v0 = Logic.Term.var(0)
    let v1 = Logic.Term.var(1)
    expect both(Checks.ok(All(Rel("q", v0, v0))))
    expect neither(Checks.ok(All(Rel("q", v0, v1))))
"""
)


def test_an_index_another_premise_binds_is_abstracted_after_it():
    """At world 0 the abstraction of ``q(var 0, var 0)`` is ``q(x, x)``; at
    world 1 the variable does not occur and the body is the formula moved
    under the binder. A body an earlier premise binds must be the
    abstraction: ``q(x, var 0)`` instantiates to the formula but mentions
    the variable, and ``check`` does not fire. The closure and certificate
    search agree, whichever premise each matches first."""
    assert _outcomes(ACROSS) == {
        "the index another premise binds": "passed",
        "a body an earlier premise binds is compared with the abstraction": "passed",
    }


def test_a_premise_matched_by_substitution_is_caught(
    monkeypatch: pytest.MonkeyPatch,
):
    """Mutation caught: certificate search matching a premise abstraction
    as a conclusion is matched, by substitution once its body is bound,
    derives ``ok`` of the body that mentions the variable."""
    conclusion = rules._abstraction_at

    def substitution(term: IndexInstantiation, premise: bool) -> bool:
        return conclusion(term, False)

    monkeypatch.setattr(rules, "_abstraction_at", substitution)
    outcomes = _outcomes(ACROSS)
    assert (
        outcomes["a body an earlier premise binds is compared with the abstraction"]
        != "passed"
    )


def test_the_agenda_engine_completes_an_abstraction_after_the_join():
    """The agenda engine matches each premise alone, so the abstraction,
    whose index only ``at`` binds, waits for the join and is solved by the
    rule's completion."""
    q = text_ground("q")
    system = loads(ACROSS).deductions["Checks"]
    assert isinstance(system, DeductionSystem)
    same = (ALL, (REL, q, (VAR, 0), (VAR, 0)))
    outside = (ALL, (REL, q, (VAR, 0), (VAR, 1)))
    axioms = [
        ("at", 0),
        ("at", 1),
        ("holds", (REL, q, (VAR, 0), (VAR, 0))),
        ("expect", same),
        ("expect", outside),
    ]
    result = system.run([], extra_axioms=[(a, torch.tensor(1.0)) for a in axioms])
    derived = {item for item, weight in result.chart.items() if float(weight) > 0}
    assert {item[1] for item in derived if item[0] == "general"} == {
        same,
        (ALL, (REL, q, (VAR, 1), (VAR, 1))),
    }
    assert {item[1] for item in derived if item[0] == "ok"} == {same}


#: A schematic axiom, so certificate search runs the schematic search: the
#: reflexivity of any term whose free variables lie below ``N``.
SCHEMATIC = (
    HEADER.replace(
        "        Inst : Proof, Term -> Proof\n",
        "        Inst : Proof, Term -> Proof\n        Refl : Proof\n",
    )
    + RULES
    + '    rule refl[T : Logic.Term[N]] : infer(N, Refl) |- has(N, Refl, Rel("eq", T, T))\n'
    + QUERIES.replace(
        "define closed(p : Logic.Proof, a : Logic.Formula) : Bool !{} =\n"
        "    let facts = Checks.weighted_cons(Checks.infer(0, p), true, Checks.weighted_nil)\n"
        "    let all <- Checks.closure(facts)\n"
        "    found(all, Checks.has(0, p, a))\n",
        "",
    )
    + """
define incomplete(p : Logic.Proof, a : Logic.Formula) : Bool !{} =
    let facts = Checks.weighted_cons(Checks.infer(0, p), true, Checks.weighted_nil)
    let r <- Checks.Certificate.search(facts, Checks.has(0, p, a), 100, 10000, Checks.SearchOrder.Earliest)
    case r
        Checks.WitnessResult.Incomplete(_) =>
            return true
        _ =>
            return false

test "a closed instance generalizes" =
    let c = Con("c")
    let p = Gen(Ax(Pred("p", c)))
    expect proves(p, All(Pred("p", c)))
    expect proves(Gen(Refl), All(Rel("eq", c, c)))

test "the schematic search does not refute what it cannot abstract" =
    let x = Logic.Term.var(0)
    expect incomplete(Gen(Refl), All(Rel("eq", x, x)))
    expect not refuted(Gen(Refl), All(Rel("eq", x, x)))
"""
)


def test_the_schematic_search_abstracts_only_what_its_scopes_keep_apart():
    """The schematic axiom concludes ``Rel("eq", T, T)`` at world 1 for a
    metavariable ``T`` whose scope admits the eigenvariable ``var(0)``.
    Generalizing it needs the body with no free ``var(0)``, which the
    metavariable hides: the search keeps the instances that avoid it,
    proves the closed generalization, and reports the closure incomplete
    rather than refuting the generalization of ``eq(x, x)``."""
    assert _outcomes(SCHEMATIC) == {
        "a closed instance generalizes": "passed",
        "the schematic search does not refute what it cannot abstract": "passed",
    }


def test_a_search_that_ignores_hidden_eigenvariables_is_caught(
    monkeypatch: pytest.MonkeyPatch,
):
    """Mutation caught: a search that abstracts a term whose metavariables
    may stand for the eigenvariable, as though none could, and then
    refutes what it never derived."""

    def exact(
        self: _schematic_search.SchematicSearch,
        term: _schematic_search.Ground,
        least: int,
        unifier: _schematic_search.Unifier,
    ) -> bool | None:
        return True

    monkeypatch.setattr(_schematic_search.SchematicSearch, "confine", exact)
    outcomes = _outcomes(SCHEMATIC)
    assert (
        outcomes["the schematic search does not refute what it cannot abstract"]
        != "passed"
    )


REFUSALS = HEADER + "    atoms done\n    constructor ready : Nat -> Item\n"


@pytest.mark.parametrize(
    ("rule", "message"),
    [
        (
            'rule r : has(0, P, M[Con("c")]) |- done',
            "premise 0 of 'r' instantiates M[Logic.Term::Con(c)] at "
            "Logic.Term::Con(c), which is not written as a variable term, so "
            "the matched term is an instance of many bodies or of none; in a "
            "premise an instantiation of a variable at distinct variables "
            "abstracts them, binding the variable to the matched term with no "
            "free occurrence of them, and any other instantiation is computed "
            "from variables bound before it",
        ),
        (
            "rule r : has(0, P, M[Logic.Term.var(K)]), ready(K) |- done",
            "premise 0 of 'r' instantiates M[Logic.Term::Logic.Term.var(K)] at a "
            "variable whose index K no earlier premise or position fixes, so the "
            "variable it abstracts is undetermined; in a premise an "
            "instantiation of a variable at distinct variables abstracts them",
        ),
        (
            "rule r : ready(N), has(N, P, M[Logic.Term.var(N), Logic.Term.var(N)]) |- done",
            "premise 1 of 'r' instantiates "
            "M[Logic.Term::Logic.Term.var(N), Logic.Term::Logic.Term.var(N)] at "
            "one variable twice, so the matched term is an instance of many "
            "bodies or of none",
        ),
    ],
)
def test_a_premise_instantiation_that_does_not_abstract_is_refused(
    rule: str, message: str
):
    """A premise abstracts its body only at distinct variables whose
    indices are fixed before it: at a constant, or at a variable whose
    index nothing fixes, the matched term is the instance of many bodies or
    of none, and the refusal says which."""
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(REFUSALS + f"    {rule}\n")
    assert message in str(raised.value)
