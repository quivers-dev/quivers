"""A metavariable never stands for a variable its place cannot see.

Certificate search binds a metavariable that stands outside a binder to a
term found under it. The term may hold metavariables that can see the
binder's variable, and those must lose it, or a later premise solves one as
that variable and the first metavariable's value mentions a variable with
no binder. These tests state it for the unifier and for the verdict of a
search.
"""

from __future__ import annotations

from collections.abc import Iterator
from itertools import count

import pytest

from quivers.dsl import loads
from quivers.qiec._schematic_search import Binders, Unifier, metavariable
from quivers.qiec.entries import invoke_entry
from quivers.qiec.kinds import BinderDepths, UserIndexSort

SORT = UserIndexSort(
    name="Term",
    constructors=("All", "Neg", "Pair", "var"),
    arities=(1, 1, 2, 1),
    nat_fields=((3, 0),),
    variable_sorts=("Term",),
    variable_constructors=((3, 0),),
    binding_fields=((0, 0, 0, 1),),
)
X, Y = metavariable(0), metavariable(1)


def _unifier(levels: dict[int, BinderDepths], given_up: list[None]) -> Unifier:
    """An empty unifier over two metavariables.

    Parameters
    ----------
    levels : dict of int to BinderDepths
        Their levels.
    given_up : list of None
        Extended each time the unifier gives a binding up.

    Returns
    -------
    Unifier
        The unifier.
    """
    fresh: Iterator[int] = count(2)
    return Unifier(
        Binders(SORT),
        levels,
        lambda _count: next(fresh),
        lambda: given_up.append(None),
    )


def test_a_metavariable_in_a_bound_term_loses_the_variable_it_hides():
    """``X`` is outside ``All`` and ``Y`` inside: once ``X`` is ``Neg(Y)``,
    ``Y`` is not the bound variable, and each occurrence of it agrees."""
    unifier = _unifier({1: (1,)}, [])
    assert unifier.unify(("All", X), ("All", ("Pair", Y, ("Neg", Y))))
    assert not unifier.copy().unify(Y, ("var", 0), (1,))
    assert unifier.unify(Y, ("var", 3), (1,))
    assert unifier.resolve(X) == ("Pair", ("var", 2), ("Neg", ("var", 2)))


def test_a_pruned_metavariable_keeps_its_scope():
    """A scope on the metavariable bounds what stands in for it, counted
    without the variable it lost."""
    unifier = _unifier({1: (1,)}, [])
    assert unifier.scope(1, 0, 2)
    assert unifier.unify(("All", X), ("All", ("Neg", Y)))
    assert unifier.copy().unify(Y, ("var", 2), (1,))
    assert not unifier.copy().unify(Y, ("var", 3), (1,))


def test_the_scope_of_the_bound_metavariable_reaches_the_pruned_one():
    """A scope on ``X`` bounds the free variables of its whole value, those
    of the metavariable that stands in for ``Y`` included."""
    unifier = _unifier({1: (1,)}, [])
    assert unifier.scope(0, 0, 1)
    assert unifier.unify(("All", X), ("All", ("Neg", Y)))
    assert unifier.copy().unify(Y, ("var", 1), (1,))
    assert not unifier.copy().unify(Y, ("var", 2), (1,))


def test_a_metavariable_that_sees_a_kept_and_a_hidden_variable_is_reported():
    """``Y`` sees the outer binder, which ``X`` cannot, and the inner one,
    which stays bound in ``X``'s value: no level describes that, so the
    unifier gives the binding up and says so."""
    given_up: list[None] = []
    unifier = _unifier({1: (2,)}, given_up)
    assert not unifier.unify(("All", X), ("All", ("All", Y)))
    assert given_up


DEDUCTION = """import std.semiring

object Domain : FinSet 1

syntax L
    sorts
        Term : object
    constructors
        Zero : Term
        Neg : Term -> Term
        All : (x : Term).Term -> Term

deduction G[W = std.semiring.Boolean] : Domain -> Domain
    constructor start : Nat -> Item
    constructor vacuous : L.Term, L.Term -> Item
    constructor body : L.Term -> Item
    constructor found : L.Term -> Item
    rule drop : start(N) |- vacuous(All(x. A), A)
    rule bodies : start(N) |- body(All(x. BODY))
    rule use : vacuous(All(x. Neg(M[x])), B), body(All(x. M[x])) |- found(Zero)

define verdict(goal : G.Item) : String !{} =
    let facts = G.weighted_cons(G.start(0), true, G.weighted_nil)
    let r <- G.Certificate.search(facts, goal, 200, 20000, G.SearchOrder.Earliest)
    case r
        G.WitnessResult.Proved(proof) =>
            let checked <- G.Certificate.check(facts, goal, proof)
            case checked
                G.WitnessResult.Valid =>
                    return "proved"
                _ =>
                    return "proved without a valid certificate"
        G.WitnessResult.Refuted =>
            return "refuted"
        _ =>
            return "incomplete"

define run() : String !{} =
    verdict(G.found(Zero))
"""


@pytest.mark.parametrize(
    ("body", "verdict"),
    [("x", "refuted"), ("Zero", "proved")],
    ids=["the bound variable", "a closed term"],
)
def test_a_vacuous_binder_does_not_match_a_body_that_uses_it(body: str, verdict: str):
    """``All(x. A)`` with ``A`` outside the binder matches ``All(x. Neg(t))``
    when ``t`` does not use ``x``, and only then."""
    program = loads(DEDUCTION.replace("BODY", body))
    assert program.qiec is not None
    assert invoke_entry(program.qiec, "run", ()).value == verdict
