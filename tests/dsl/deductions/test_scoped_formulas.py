"""Scopes on a sort whose variables are another sort's, and on abstractions.

The variables of every sort of a syntax share one index space, so a formula
has the free variables of the terms it holds, and ``A : FO.Formula[N]``
bounds them. These tests state natural deduction over first-order formulas
with derivations as a sort: the eigenvariable condition of existential
elimination is a scope on the conclusion's formula, and the rule that packs
a witness scopes the abstraction ``x. M[x]`` it packs, whose body's free
variables lie below ``N + 1``. Each scope is checked by certificate search
and by the elaborated closure, and dropping it changes what is derived.
"""

from __future__ import annotations

import pytest

from quivers.dsl import deduction_elaboration, loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.qiec import _schematic_search, rules
from quivers.qiec._schematic_search import Binders, Unifier, metavariable
from quivers.qiec.foreign import DeductionChart, DeductionWitness
from quivers.qiec.program_runtime import run_deduction
from quivers.qiec.rules import Ground, Rule, RulePresentation, RuleScope, text_ground
from quivers.testing.runner import check_module
from tests._qvr_outcomes import qvr_outcomes

SYNTAX = """import std.semiring

object Domain : FinSet 1

syntax FO
    sorts
        Term : object
        Formula : object
        Derivation : object
        Name : data
    constructors
        Con : Name -> Term
        Pred : Name, Term -> Formula
        Exists : (x : Term).Formula -> Formula
        Assumed : Formula -> Derivation
        Pack : (x : Term).Formula, Term, Derivation -> Derivation
        Unpack : Derivation, (x : Term, h : Derivation).Derivation -> Derivation
"""

#: Existential elimination: the body of ``Unpack(E, x h. P)`` is checked one
#: world up, and the formula it proves must not mention the eigenvariable.
UNPACK = (
    SYNTAX
    + """
deduction ND[W = std.semiring.Boolean] : Domain -> Domain
    constructor infer : Nat, FO.Derivation -> Item
    constructor has : Nat, FO.Derivation, FO.Formula -> Item
    constructor assumed : Nat, FO.Formula -> Item
    rule hypothesis : infer(N, FO.Derivation.var(I)), assumed(I, A) |- has(N, FO.Derivation.var(I), A)
    rule assumption : infer(N, Assumed(A)) |- has(N, Assumed(A), A)
    rule unpack_open : infer(N, Unpack(E, x h. P[x, h])) |- infer(N, E)
    rule unpack_body_open : infer(N, Unpack(E, x h. P[x, h])), has(N, E, Exists(x. M[x])) |- infer(N + 1, P[FO.Term.var(N), Assumed(M[FO.Term.var(N)])])
    rule unpack[C : FO.Formula[N]] : infer(N, Unpack(E, x h. P[x, h])), has(N, E, Exists(x. M[x])), has(N + 1, P[FO.Term.var(N), Assumed(M[FO.Term.var(N)])], C) |- has(N, Unpack(E, x h. P[x, h]), C)

define infers(p : FO.Derivation, a : FO.Formula) : Bool !{} =
    let facts = ND.weighted_cons(ND.infer(0, p), true, ND.weighted_cons(ND.assumed(0, Exists(Pred("p", FO.Term.var(0)))), true, ND.weighted_nil))
    let r <- ND.Certificate.search(facts, ND.has(0, p, a), 1000, 100000, ND.SearchOrder.Earliest)
    case r
        ND.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false

# The free hypothesis 0 is Exists x. p(x).
test "the eigenvariable stays inside" =
    expect not infers(Unpack(FO.Derivation.var(0), FO.Derivation.var(0)), Pred("p", FO.Term.var(0)))

test "a closed conclusion leaves" =
    let q = Pred("q", Con("c"))
    expect infers(Unpack(FO.Derivation.var(0), Assumed(q)), q)
"""
)

#: Existential introduction: the packed abstraction must be in scope.
PACK = (
    SYNTAX
    + """
deduction ND[W = std.semiring.Boolean] : Domain -> Domain
    constructor infer : Nat, FO.Derivation -> Item
    constructor has : Nat, FO.Derivation, FO.Formula -> Item
    rule assumption : infer(N, Assumed(A)) |- has(N, Assumed(A), A)
    rule pack_open : infer(N, Pack(x. M[x], T, P)) |- infer(N, P)
    rule pack[M : FO.Formula[N]] : infer(N, Pack(x. M[x], T, P)), has(N, P, M[T]) |- has(N, Pack(x. M[x], T, P), Exists(x. M[x]))

define searched(n : Int, p : FO.Derivation, a : FO.Formula) : Bool !{} =
    let facts = ND.weighted_cons(ND.infer(n, p), true, ND.weighted_nil)
    let r <- ND.Certificate.search(facts, ND.has(n, p, a), 1000, 100000, ND.SearchOrder.Earliest)
    case r
        ND.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false

define member(xs : ND.WeightedItems, goal : ND.Item) : Bool !{} =
    case xs
        ND.weighted_cons(i, w, rest) =>
            if i == goal then
                return w
            else
                member(rest, goal)
        _ =>
            return false

define closed(n : Int, p : FO.Derivation, a : FO.Formula) : Bool !{} =
    let facts = ND.weighted_cons(ND.infer(n, p), true, ND.weighted_nil)
    member(ND.closure(facts), ND.has(n, p, a))

# In the body q(var(1)), index 0 is the packed variable and index 1 the free
# variable 0 outside it.
test "a closed abstraction is in scope" =
    let c = Con("c")
    let p = Pack(Pred("p", FO.Term.var(0)), c, Assumed(Pred("p", c)))
    expect searched(0, p, Exists(Pred("p", FO.Term.var(0))))
    expect closed(0, p, Exists(Pred("p", FO.Term.var(0))))

test "an abstraction over a later variable is out of scope" =
    let outer = Pred("q", FO.Term.var(1))
    let p = Pack(outer, Con("c"), Assumed(Pred("q", FO.Term.var(0))))
    expect not searched(0, p, Exists(outer))
    expect not closed(0, p, Exists(outer))

test "the binder is counted" =
    let outer = Pred("q", FO.Term.var(1))
    let p = Pack(outer, Con("c"), Assumed(Pred("q", FO.Term.var(0))))
    expect searched(1, p, Exists(outer))
    expect closed(1, p, Exists(outer))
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
        Each test's status.
    """
    flat = interpret_source(source, loader=MappingLoader({}))
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    checked = check_module(expansion.module, "main.qvr")
    return qvr_outcomes(checked, expansion.module.tests)


def test_a_scope_on_a_formula_states_the_eigenvariable_condition():
    assert _outcomes(UNPACK) == {
        "the eigenvariable stays inside": "passed",
        "a closed conclusion leaves": "passed",
    }


def test_without_the_formula_scope_the_eigenvariable_escapes():
    unscoped = UNPACK.replace("rule unpack[C : FO.Formula[N]]", "rule unpack")
    assert _outcomes(unscoped)["the eigenvariable stays inside"] == "failed"


def test_a_scope_on_an_abstraction_counts_its_binder():
    assert _outcomes(PACK) == {
        "a closed abstraction is in scope": "passed",
        "an abstraction over a later variable is out of scope": "passed",
        "the binder is counted": "passed",
    }


def test_without_the_abstraction_scope_a_later_variable_is_packed():
    unscoped = PACK.replace("rule pack[M : FO.Formula[N]]", "rule pack")
    outcomes = _outcomes(unscoped)
    assert outcomes["an abstraction over a later variable is out of scope"] == "failed"
    assert outcomes["the binder is counted"] == "passed"


def _unwidened(rule: Rule, scope: RuleScope) -> int:
    """A scope width that never counts a binder."""
    return 0


@pytest.mark.parametrize("engine", ["closed", "searched"])
def test_an_engine_that_drops_the_binder_is_caught(
    engine: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation caught: the closure's chart, and certificate search, scoping
    the body as a term. Each is asked for the item alone."""
    other = "searched" if engine == "closed" else "closed"
    asked = PACK.replace(f"    expect {other}(1, p, Exists(outer))\n", "")
    assert asked != PACK
    assert _outcomes(asked)["the binder is counted"] == "passed"
    monkeypatch.setattr(rules, "scope_width", _unwidened)
    assert _outcomes(asked)["the binder is counted"] == "failed"


#: A deduction with a lexicon, whose derivations a search by span enumerates.
SPANS = (
    SYNTAX
    + """
deduction Spans[W = std.semiring.Boolean] : Domain -> Domain [start=done]
    atoms done, inside, outside
    constructor hold : Nat, FO.Formula -> Item
    rule one : span(I, J, inside) |- span(I, J, hold(1, Exists(x. Pred("q", FO.Term.var(1)))))
    rule zero : span(I, J, outside) |- span(I, J, hold(0, Exists(x. Pred("q", FO.Term.var(1)))))
    rule open[M : FO.Formula[N]] : span(I, J, hold(N, Exists(x. M[x]))) |- span(I, J, done)
    lexicon
        "in" : inside = done
        "out" : outside = done
"""
)


def test_a_search_by_span_that_drops_the_binder_is_caught(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mutation caught: the elaborated scope check scoping the body as a term."""

    def derives(word: str) -> bool:
        """Whether a sentence of one word has a derivation."""
        module = loads(SPANS).qiec
        assert module is not None
        assert not any(isinstance(h.foreign, DeductionChart) for h in module.handlers)
        return bool(run_deduction(module, "Spans", tokens=(word,)).weight)

    assert derives("in") and not derives("out")
    monkeypatch.setattr(deduction_elaboration, "scope_width", _unwidened)
    assert not derives("in")


PRED, VAR = "FO.Formula::Pred", "FO.Term::FO.Term.var"


def _presentation() -> RulePresentation:
    """The rule presentation of the packing calculus.

    Returns
    -------
    RulePresentation
        The presentation certificate search reads.
    """
    module = loads(PACK).qiec
    assert module is not None
    presentation = next(
        handler.foreign.presentation
        for handler in module.handlers
        if isinstance(handler.foreign, DeductionWitness)
    )
    assert isinstance(presentation, RulePresentation)
    return presentation


def _q(term: Ground) -> Ground:
    return (PRED, text_ground("q"), term)


def _unallocated(count: int) -> int:
    """Refuse a fresh metavariable: nothing here is pruned."""
    raise AssertionError(f"asked for {count} fresh metavariables")


def _unreported() -> None:
    """Refuse a binding given up: every unifier here is decided."""
    raise AssertionError("gave a binding up")


def test_a_body_metavariable_is_scoped_as_its_abstraction():
    """A scope below one on a metavariable of level one admits its body's
    variable one, the abstraction's free variable zero, and lowers the scope
    of a metavariable inside its value by that metavariable's own level."""
    binders = Binders(_schematic_search._binder_sort(_presentation()))
    unifier = Unifier(binders, {7: (1,), 9: (1,)}, _unallocated, _unreported)
    assert unifier.scope(7, 0, 1)
    assert unifier.scopes[7] == {0: 2}
    assert unifier.copy().unify(metavariable(7), _q((VAR, 1)), (1,))
    assert not unifier.copy().unify(metavariable(7), _q((VAR, 2)), (1,))
    inner = unifier.copy()
    assert inner.unify(metavariable(7), _q(metavariable(8)), (1,))
    assert inner.scopes[8] == {0: 1}
    deeper = unifier.copy()
    assert deeper.unify(metavariable(7), _q(metavariable(9)), (1,))
    assert deeper.scopes[9] == {0: 2}


def test_the_host_scope_check_counts_the_binder():
    """The host check of a ground binding scopes a body as the abstraction."""
    (pack,) = [rule for rule in _presentation().rules if rule.name.endswith("pack")]
    assert rules.scope_width(pack, pack.scopes[0]) == 1
    assert rules.scopes_hold(pack, {"M": _q((VAR, 1)), "N": 1})
    assert not rules.scopes_hold(pack, {"M": _q((VAR, 1)), "N": 0})
    assert rules.scopes_hold(pack, {"M": _q((VAR, 0)), "N": 0})


def test_a_premise_reads_a_free_variable_of_a_sort_that_has_variables():
    """The hypothesis rule matches ``FO.Derivation.var(I)``; a sort no
    constructor binds has no variables, and the refusal says why."""
    assert _outcomes(UNPACK)["a closed conclusion leaves"] == "passed"
    unbound = UNPACK.replace(
        "        Unpack : Derivation, (x : Term, h : Derivation).Derivation -> Derivation\n",
        "",
    ).split("    rule unpack_open")[0]
    with pytest.raises(QiecDiagnosticError) as raised:
        _outcomes(unbound)
    assert (
        "'FO.Derivation.var' is written where a FO.Derivation is expected, and "
        "FO.Derivation has no variables: a sort of a syntax has the variable "
        "constructor `FO.Derivation.var` when a constructor of the syntax binds a "
        "FO.Derivation, and none does"
    ) in " ".join(str(raised.value).split())
