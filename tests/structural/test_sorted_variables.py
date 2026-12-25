"""The variables of each sort are numbered on their own.

A signature that binds variables of an object sort and of an index sort is
matched, rewritten, printed and saturated, with binders of one sort under
binders of the other.
"""

from __future__ import annotations

import pytest

from quivers.structural.binding import (
    BindingError,
    check_term,
    from_named,
    show,
    strengthen,
    to_named,
    weaken,
)
from quivers.structural.egraph import CostModel, EGraph, Saturation
from quivers.structural.patterns import instantiate_pattern, match, pattern
from quivers.structural.rewriting import RewriteSystem, make_equation
from quivers.structural.signature import (
    BoundVariable,
    Constructor,
    Signature,
    Sort,
    Term,
    bound_var,
)

PROOFS = Signature(
    name="Proofs",
    sorts_t=(
        Sort(name="Term", kind="object"),
        Sort(name="Proof", kind="object"),
        Sort(name="Hyp", kind="index"),
    ),
    constructors_t=(
        Constructor(name="Con", domain=(), codomain="Term"),
        Constructor(name="Use", domain=("Hyp",), codomain="Proof"),
        Constructor(name="Pick", domain=("Hyp", "Hyp"), codomain="Proof"),
        Constructor(name="At", domain=("Proof", "Term"), codomain="Proof"),
        Constructor(
            name="Gen",
            domain=("Proof",),
            codomain="Proof",
            scopes=((BoundVariable(name="x", sort="Term"),),),
        ),
        Constructor(
            name="Imp",
            domain=("Proof",),
            codomain="Proof",
            scopes=((BoundVariable(name="h", sort="Hyp"),),),
        ),
        Constructor(
            name="Open",
            domain=("Proof", "Proof"),
            codomain="Proof",
            scopes=(
                (),
                (
                    BoundVariable(name="x", sort="Term"),
                    BoundVariable(name="h", sort="Hyp"),
                ),
            ),
        ),
    ),
)
"""Proofs with term parameters and numbered hypotheses."""


def T(op: str, *args: Term | int) -> Term:
    """A term of the signature.

    Parameters
    ----------
    op : str
        The constructor.
    *args : Term or int
        Its arguments.

    Returns
    -------
    Term
        The term.
    """
    return Term(op=op, args=args)


X = bound_var("Term", 0)
"""The innermost term variable."""


def test_a_binder_of_another_sort_is_not_counted() -> None:
    """``∀x. h ⇒ h x`` and ``h ⇒ ∀x. h x`` number both variables zero."""
    body = T("At", T("Use", 0), X)
    for term in (T("Gen", T("Imp", body)), T("Imp", T("Gen", body))):
        check_term(term, PROOFS)
        assert from_named(to_named(term, PROOFS), PROOFS) == term
    assert show(T("Gen", T("Imp", body)), PROOFS) == "Gen(x. Imp(h. At(Use(h), x)))"
    check_term(body, PROOFS, ("Term", "Hyp"))
    with pytest.raises(BindingError, match="variable 0 of sort 'Hyp' is out of scope"):
        check_term(body, PROOFS, ("Term", "Term"))


def test_a_free_variable_prints_with_its_sort() -> None:
    """Without a name for it, a variable's number alone does not name it."""
    assert show(T("At", T("Use", 1), X), PROOFS) == "At(Use(Hyp#1), Term#0)"


def test_weakening_and_strengthening_move_one_sort() -> None:
    """A new hypothesis leaves the term variables where they are."""
    term = T("At", T("Use", 0), X)
    moved = weaken(term, ("Hyp",), PROOFS)
    assert moved == T("At", T("Use", 1), X)
    assert strengthen(moved, frozenset({("Hyp", 0)}), PROOFS) == term
    assert strengthen(moved, frozenset({("Term", 0)}), PROOFS) is None


def test_a_rule_rebuilds_an_index_as_an_index() -> None:
    """A rule that names a hypothesis on both sides gives its number, not a
    variable term, at the argument of the index sort."""
    rule = make_equation(
        "flip",
        pattern("Imp(h. Imp(k. Pick(h, k)))", PROOFS),
        pattern("Imp(h. Imp(k. Pick(k, h)))", PROOFS),
        PROOFS,
        oriented=True,
    )
    start = T("Imp", T("Imp", T("Pick", 1, 0)))
    found = match(rule.left, start, PROOFS)
    assert found is not None
    end = instantiate_pattern(rule.right, found, PROOFS)
    assert end == T("Imp", T("Imp", T("Pick", 0, 1)))
    check_term(end, PROOFS)
    solved = match(pattern("Imp(h. Use(h))", PROOFS), T("Imp", T("Use", 0)), PROOFS)
    assert solved is not None


def test_a_contraction_under_mixed_binders_keeps_the_other_sort() -> None:
    """``(∀x. M[x]) t`` contracts to ``M[t]`` under and over hypotheses."""
    rule = make_equation(
        "beta",
        pattern("At(Gen(x. M[x]), N)", PROOFS),
        pattern("M[N]", PROOFS),
        PROOFS,
        oriented=True,
    )
    system = RewriteSystem(PROOFS, (rule,))
    body = T("Imp", T("At", T("Pick", 0, 1), X))
    redex = T("Imp", T("At", T("Gen", body), T("Con")))
    contracted = T("Imp", T("Imp", T("At", T("Pick", 0, 1), T("Con"))))
    assert system.normalize(redex) == contracted
    opened = T("Open", T("Use", 0), T("At", T("Gen", T("At", T("Use", 1), X)), X))
    assert system.normalize(opened) == T("Open", T("Use", 0), T("At", T("Use", 1), X))


def test_an_e_class_is_shared_across_renamed_index_variables() -> None:
    """An argument of an index sort is a variable of its class, so two
    terms that differ in it are one class at two renamings."""
    graph = EGraph(PROOFS)
    one, two = graph.add(T("Use", 0)), graph.add(T("Use", 3))
    assert one.eclass == two.eclass
    assert one.slots == (("Hyp", 0),) and two.slots == (("Hyp", 3),)
    assert not graph.same(one, two)
    mixed = graph.add(T("At", T("Use", 0), X))
    assert set(mixed.slots) == {("Hyp", 0), ("Term", 0)}
    under = graph.add(T("Imp", T("At", T("Use", 0), X)))
    assert under.slots == (("Term", 0),)


def test_extraction_gives_back_an_index() -> None:
    """The term an e-class yields has a number at an index argument."""
    term = T("Gen", T("Imp", T("At", T("Pick", 0, 2), X)))
    assert Saturation(PROOFS, [], CostModel()).normalize(term)[0] == term
