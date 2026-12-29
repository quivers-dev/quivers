"""The forward closure and goal-directed search derive the same items.

A deduction runs on two engines: ``closure``, elaborated into checked
computations over the generated term operations of a syntax, and
``Certificate.search``, which matches ground items on the host. Both must
substitute alike under binders, for every kind of field a syntax
constructor has: a string or integer `data` field, which substitution
leaves alone; an `index` field, a de Bruijn reference that a binder of its
own sort renumbers and a binder of another sort leaves alone; and a
binder-carrying field. Each case
below runs both engines on the same facts, under an eigenvariable premise
``P[FO.Term.var(N)]`` and under an instantiation ``P[T]`` at a term, with
and without structural laws, and pins the verdict they share.

Each sort of variables has its own indices. ``Generalize`` binds a term, so
``Generalize(Hypothesis(0))`` still refers to the innermost hypothesis around
it, while ``Discharge(Hypothesis(0))`` refers to the hypothesis it binds. The
rule for ``Discharge`` takes a body that does not use its hypothesis, so it
has no instance there in either engine.
"""

from __future__ import annotations

import pytest

from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.qiec import _ground_binding
from quivers.qiec.kinds import UserIndexSort
from quivers.testing.runner import check_module, run_test

_SYNTAX = """import std.semiring

object Domain : FinSet 1

syntax FO
    sorts
        Term : object
        Formula : object
        Derivation : object
        Name : data
        Label : data [vocab=[0, 1, 2]]
        Index : index
    constructors
        Con : Name -> Term
        Pred : Name, Term -> Formula
        Top : Formula
        Forall : (x : Term).Formula -> Formula
        Hypothesis : Index -> Derivation
        Named : Name -> Derivation
        Numbered : Label -> Derivation
        TruthIntro : Derivation
        Generalize : (x : Term).Derivation -> Derivation
        Specialize : (x : Term).Derivation, Term -> Derivation
        Discharge : (h : Index).Derivation -> Derivation
"""

_LAWS = """
theory Pairs
    sorts Side
    operations
        pair : Side, Side -> Side
    equations
        exchange : pair(x, y) = pair(y, x)
        associate : pair(pair(x, y), z) = pair(x, pair(y, z))

deduction signature Base
    atoms none
    constructor pair : Item, Item -> Item

view pairs : Pairs -> Base
    Side => Item
    pair(x, y) => pair(x, y)
"""

_DEDUCTION = """
deduction ND[W = std.semiring.Boolean] : Domain -> Domain
{extends}    constructor infer : Nat, FO.Derivation -> Item
    constructor has : Nat, FO.Derivation, FO.Formula -> Item
    constructor holds : FO.Derivation, FO.Formula -> Item
    rule named : infer(N, P), holds(P, A) |- has(N, P, A)
    rule truth : infer(N, TruthIntro) |- has(N, TruthIntro, Top)
    rule generalize_open : infer(N, Generalize(x. P[x])) |- infer(N + 1, P[FO.Term.var(N)])
    rule generalize : infer(N, Generalize(x. P[x])), has(N + 1, P[FO.Term.var(N)], M[FO.Term.var(N)]) |- has(N, Generalize(x. P[x]), Forall(x. M[x]))
    rule specialize_open : infer(N, Specialize(x. P[x], T)) |- infer(N, P[T])
    rule specialize : infer(N, Specialize(x. P[x], T)), has(N, P[T], A) |- has(N, Specialize(x. P[x], T), A)
    rule discharge_open : infer(N, Discharge(h. P)) |- infer(N, P)
    rule discharge : infer(N, Discharge(h. P)), has(N, P, A) |- has(N, Discharge(h. P), A)

define searched(p : FO.Derivation, h : FO.Derivation, a : FO.Formula) : Bool !{{}} =
    let q = Pred("q", Con("c"))
    let facts = ND.weighted_cons(ND.infer(0, p), true, ND.weighted_cons(ND.holds(h, q), true, ND.weighted_nil))
    let r <- ND.Certificate.search(facts, ND.has(0, p, a), 1000, 100000, ND.SearchOrder.Earliest)
    case r
        ND.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false

define closed(p : FO.Derivation, h : FO.Derivation, a : FO.Formula) : Bool !{{}} =
    let q = Pred("q", Con("c"))
    let facts = ND.weighted_cons(ND.infer(0, p), true, ND.weighted_cons(ND.holds(h, q), true, ND.weighted_nil))
    let rows <- ND.closure(facts)
    derived(rows, p, a)

define derived(rows : ND.WeightedItems, p : FO.Derivation, a : FO.Formula) : Bool !{{}} =
    case rows
        ND.weighted_nil =>
            return false
        ND.weighted_cons(ND.has(0, r, b), true, tail) =>
            if r == p && b == a then
                return true
            else
                derived(tail, p, a)
        ND.weighted_cons(_, _, tail) =>
            derived(tail, p, a)

define agree(p : FO.Derivation, h : FO.Derivation, a : FO.Formula) : Bool * Bool !{{}} =
    let c <- closed(p, h, a)
    let s <- searched(p, h, a)
    return (c, s)
"""

# Each case: its title, the derivation, the derivation the fact names, the
# formula asked for, and whether both engines derive it.
CASES = (
    ("string data", 'Generalize(Named("h"))', 'Named("h")', "Forall(q)", True),
    ("integer data", "Generalize(Numbered(2))", "Numbered(2)", "Forall(q)", True),
    ("a reference", "Discharge(Hypothesis(6))", "Hypothesis(5)", "q", True),
    ("an unshifted reference", "Discharge(Hypothesis(5))", "Hypothesis(5)", "q", False),
    (
        "a reference to the binder",
        "Discharge(Hypothesis(0))",
        "Hypothesis(0)",
        "q",
        False,
    ),
    (
        "a reference under two binders",
        "Discharge(Discharge(Hypothesis(7)))",
        "Hypothesis(5)",
        "q",
        True,
    ),
    (
        "a reference under a binder of terms",
        "Generalize(Hypothesis(5))",
        "Hypothesis(5)",
        "Forall(q)",
        True,
    ),
    (
        "the innermost reference under a binder of terms",
        "Generalize(Hypothesis(0))",
        "Hypothesis(0)",
        "Forall(q)",
        True,
    ),
    (
        "a reference a binder of terms does not shift",
        "Generalize(Hypothesis(6))",
        "Hypothesis(5)",
        "Forall(q)",
        False,
    ),
    (
        "a reference under a binder of each sort",
        "Discharge(Generalize(Hypothesis(6)))",
        "Hypothesis(5)",
        "Forall(q)",
        True,
    ),
    (
        "a reference beside a specialized binder",
        'Specialize(Hypothesis(5), Con("c"))',
        "Hypothesis(5)",
        "q",
        True,
    ),
    (
        "a reference a specialized binder does not shift",
        'Specialize(Hypothesis(6), Con("c"))',
        "Hypothesis(5)",
        "q",
        False,
    ),
    (
        "a specialized binder",
        'Specialize(TruthIntro, Con("c"))',
        "TruthIntro",
        "Top",
        True,
    ),
)


def _source(laws: bool) -> str:
    """The module, with every case as a test of both engines.

    Parameters
    ----------
    laws : bool
        Whether the deduction is taken modulo structural laws.

    Returns
    -------
    str
        The source.
    """
    tests = "".join(
        f'\ntest "{title}" =\n    let q = Pred("q", Con("c"))\n'
        f"    expect agree({derivation}, {fact}, {formula}) == "
        f"({str(expected).lower()}, {str(expected).lower()})\n"
        for title, derivation, fact, formula, expected in CASES
    )
    extends = "    extends Base, pairs\n" if laws else ""
    return (
        _SYNTAX + (_LAWS if laws else "") + _DEDUCTION.format(extends=extends) + tests
    )


def _results(laws: bool) -> dict[str, tuple[str, str]]:
    """Each case's status and message, by title.

    Parameters
    ----------
    laws : bool
        Whether the deduction is taken modulo structural laws.

    Returns
    -------
    dict of str to tuple of str and str
        The status and message of each test.
    """
    flat = interpret_source(_source(laws), loader=MappingLoader({}))
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    checked = check_module(expansion.module, "main.qvr")
    results = {}
    for test in expansion.module.tests:
        result = run_test(checked, test)
        results[test.name] = (result.status, result.message or "")
    return results


@pytest.mark.parametrize("laws", [False, True], ids=["plain", "laws"])
def test_closure_and_search_agree_on_every_field_kind(laws: bool):
    results = _results(laws)
    assert set(results) == {case[0] for case in CASES}
    failed = {
        title: result for title, result in results.items() if result[0] != "passed"
    }
    assert not failed


def test_search_that_reads_a_reference_as_a_number_disagrees(
    monkeypatch: pytest.MonkeyPatch,
):
    """Mutation: an engine over ground items that treats a reference field
    as a plain number shifts nothing there and parts from the closure."""

    def plain(self: UserIndexSort, name: str) -> tuple[bool, ...]:
        return (False,) * self.constructor_arity(name)

    monkeypatch.setattr(UserIndexSort, "references", plain)
    _ground_binding._layout.cache_clear()
    try:
        results = _results(False)
    finally:
        monkeypatch.undo()
        _ground_binding._layout.cache_clear()
    for title in (
        "a reference",
        "an unshifted reference",
        "a reference under two binders",
    ):
        status, message = results[title]
        assert status == "failed"
        assert "does not hold" in message
