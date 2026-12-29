"""An index that is negative names no variable: it is neither bound nor free.

The variable constructor of a sort takes an integer, so a term can hold a
negative index. Every operation leaves it in place, and every check of
scope refuses it, for variables of an object sort and of an index sort.
"""

from __future__ import annotations

import pytest

from quivers.structural.binding import (
    BindingError,
    check_term,
    free_variables,
    instantiate,
    show,
    weaken,
)
from quivers.structural.egraph import EGraph, SaturationError
from quivers.structural.patterns import instantiate_pattern, match, pattern
from quivers.structural.signature import (
    BoundVariable,
    Constructor,
    Signature,
    Sort,
    Term,
    bound_var,
    variable_of,
)

SIGNATURE = Signature(
    name="Calculus",
    sorts_t=(
        Sort(name="Term", kind="object"),
        Sort(name="Type", kind="object"),
        Sort(name="Label", kind="index"),
    ),
    constructors_t=(
        Constructor(name="Star", codomain="Term"),
        Constructor(name="Unit", codomain="Type"),
        Constructor(name="Jump", domain=("Label",), codomain="Term"),
        Constructor(
            name="Lam",
            domain=("Term",),
            codomain="Term",
            scopes=((BoundVariable(name="x", sort="Term"),),),
        ),
        Constructor(
            name="Gen",
            domain=("Type",),
            codomain="Type",
            scopes=((BoundVariable(name="a", sort="Type"),),),
        ),
        Constructor(
            name="Block",
            domain=("Term",),
            codomain="Term",
            scopes=((BoundVariable(name="l", sort="Label"),),),
        ),
    ),
)

OUT = {
    "Term": Term(op="Lam", args=(bound_var("Term", -1),)),
    "Type": Term(op="Gen", args=(bound_var("Type", -2),)),
    "Label": Term(op="Block", args=(Term(op="Jump", args=(-1,)),)),
}


@pytest.mark.parametrize("sort", OUT)
def test_an_operation_leaves_a_negative_index_in_place(sort: str) -> None:
    """Weakening and instantiation move variables, and this is none."""
    term = OUT[sort]
    (body,) = term.args
    assert isinstance(body, Term)
    assert free_variables(term, SIGNATURE) == frozenset()
    assert weaken(term, (sort,), SIGNATURE) == term
    value = {"Term": Term(op="Star"), "Type": Term(op="Unit")}.get(sort)
    if value is not None:
        assert instantiate(body, (value,), SIGNATURE) == body


@pytest.mark.parametrize("sort", OUT)
def test_a_negative_index_is_in_no_scope(sort: str) -> None:
    """A context of any length refuses it."""
    for context in ((), (sort,), (sort, sort, sort)):
        with pytest.raises(BindingError, match="is out of scope"):
            check_term(OUT[sort], SIGNATURE, context)
    with pytest.raises(SaturationError, match="names no variable"):
        EGraph(SIGNATURE).add(OUT[sort])


def test_a_binder_pattern_passes_a_negative_index_through() -> None:
    """`Lam(x. M[x])` matches, and `M[Star]` has nothing to replace."""
    found = match(pattern("Lam(x. M[x])", SIGNATURE), OUT["Term"], SIGNATURE)
    assert found is not None
    result = instantiate_pattern(pattern("M[Star]", SIGNATURE), found, SIGNATURE)
    assert result == bound_var("Term", -1)
    assert match(pattern("Lam(x. x)", SIGNATURE), OUT["Term"], SIGNATURE) is None


def test_a_negative_index_is_written_as_it_is() -> None:
    """A binder's name stands for its own variable only."""
    assert "#-1" in show(OUT["Term"], SIGNATURE)
    assert "#-1" in show(OUT["Label"], SIGNATURE)
    assert variable_of(bound_var("Type", -2)) == ("Type", -2)
